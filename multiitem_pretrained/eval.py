import yaml
import numpy as np
import torch
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from tqdm import tqdm

# Import from training script
from multiitem_pretrained.train_single import (
    OrientationMemoryDataset,
    generate_trial_prompt,
    string_to_orientation
)

# Load config
with open('multiitem_pretrained/config.yaml', 'r') as f:
    config = yaml.safe_load(f)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

def load_model(checkpoint_path, base_model_name):
    """Load the fine-tuned model from checkpoint."""
    print("Loading model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16 if config['use_bf16'] else torch.float32,
        device_map='auto'
    )
    model = base_model
    
    #model = PeftModel.from_pretrained(base_model, checkpoint_path)
    model.eval()
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    
    return model, tokenizer

def generate_response(model, tokenizer, prompt):
    """
    Generate a 3-digit response from the model.
    Returns the predicted orientation as an integer.
    """
    model.eval()
    
    # Tokenize prompt
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
    
    generated_digits = []
    current_ids = input_ids
    
    with torch.no_grad():
        # Generate 3 digits
        for i in range(3):
            outputs = model(current_ids)
            logits = outputs.logits[0, -1, :]
            
            # Get valid digit tokens
            n_digits = 4 if i == 0 else 10  # First digit 0-3, others 0-9
            digit_tokens = [tokenizer.encode(str(d), add_special_tokens=False)[0] 
                          for d in range(n_digits)]
            
            # Sample from distribution
            digit_logits = logits[digit_tokens]
            probs = torch.softmax(digit_logits, dim=0)
            sampled_digit = torch.multinomial(probs, 1).item()
            
            generated_digits.append(sampled_digit)
            
            # Append to sequence
            digit_token = digit_tokens[sampled_digit]
            current_ids = torch.cat([current_ids, torch.tensor([[digit_token]], device=device)], dim=1)
    
    # Convert to orientation
    response_str = ''.join(str(d) for d in generated_digits)
    predicted_orientation = string_to_orientation(response_str)
    
    return predicted_orientation

def compute_angular_error(true_ori, pred_ori, n_gradians=400):
    """
    Compute signed angular error between true and predicted orientation.
    Returns error in gradians (positive = overestimation, negative = underestimation),
    taking into account circular wrapping.
    """
    diff = pred_ori - true_ori
    # Account for circular nature - take shortest path
    if diff > n_gradians / 2:
        diff = diff - n_gradians
    elif diff < -n_gradians / 2:
        diff = diff + n_gradians
    return diff

def evaluate(model, tokenizer, test_dataset, n_trials=None):
    """
    Evaluate model on test dataset.
    Returns arrays of true orientations, predicted orientations, and errors.
    """
    if n_trials is None:
        n_trials = len(test_dataset)
    
    true_orientations = []
    predicted_orientations = []
    errors = []
    
    print(f"Evaluating on {n_trials} trials...")
    for i in tqdm(range(n_trials)):
        trial = test_dataset[i]
        true_ori = trial['true_orientation']
        
        # Generate response
        prompt = generate_trial_prompt(true_ori)
        pred_ori = generate_response(model, tokenizer, prompt)
        
        # Compute error
        error = compute_angular_error(true_ori, pred_ori)
        
        true_orientations.append(true_ori)
        predicted_orientations.append(pred_ori)
        errors.append(error)
    
    return np.array(true_orientations), np.array(predicted_orientations), np.array(errors)

def plot_results(true_orientations, predicted_orientations, errors, save_path='evaluation_results.png'):
    """
    Create visualization of evaluation results.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot 1: True vs Predicted
    ax = axes[0, 0]
    ax.scatter(true_orientations, predicted_orientations, alpha=0.5, s=10)
    ax.plot([0, 400], [0, 400], 'r--', label='Perfect prediction')
    ax.set_xlabel('True Orientation (gradians)')
    ax.set_ylabel('Predicted Orientation (gradians)')
    ax.set_title('True vs Predicted Orientations')
    ax.legend()
    ax.set_xlim(0, 400)
    ax.set_ylim(0, 400)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Error distribution
    ax = axes[0, 1]
    ax.hist(errors, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(0, color='k', linestyle='-', linewidth=0.8, alpha=0.5)
    ax.axvline(np.mean(errors), color='r', linestyle='--', 
               label=f'Mean = {np.mean(errors):.2f}')
    ax.axvline(np.median(errors), color='g', linestyle='--', 
               label=f'Median = {np.median(errors):.2f}')
    ax.set_xlabel('Signed Angular Error (gradians)')
    ax.set_ylabel('Count')
    ax.set_title('Distribution of Signed Angular Errors')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Error vs True Orientation
    ax = axes[1, 0]
    ax.scatter(true_orientations, errors, alpha=0.5, s=10)
    ax.axhline(0, color='k', linestyle='-', linewidth=0.8, alpha=0.5)
    ax.set_xlabel('True Orientation (gradians)')
    ax.set_ylabel('Signed Angular Error (gradians)')
    ax.set_title('Error vs True Orientation')
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Cumulative error distribution
    ax = axes[1, 1]
    sorted_errors = np.sort(np.abs(errors))
    cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
    ax.plot(sorted_errors, cumulative, linewidth=2)
    ax.set_xlabel('Absolute Angular Error (gradians)')
    ax.set_ylabel('Cumulative Probability')
    ax.set_title('Cumulative Absolute Error Distribution')
    ax.grid(True, alpha=0.3)
    
    # Add text box with statistics
    stats_text = (
        f"n = {len(errors)}\n"
        f"Mean error: {np.mean(errors):.2f}\n"
        f"Median error: {np.median(errors):.2f}\n"
        f"Std error: {np.std(errors):.2f}\n"
        f"Mean abs error: {np.mean(np.abs(errors)):.2f}"
    )
    ax.text(0.98, 0.02, stats_text, transform=ax.transAxes,
            verticalalignment='bottom', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Results saved to {save_path}")
    plt.close()
    
    return fig

if __name__ == "__main__":
    # Configuration
    checkpoint_path = "checkpoints/final"  # or specify epoch checkpoint
    n_eval_trials = 100
    
    # Load model
    model, tokenizer = load_model(checkpoint_path, config['model_name'])
    
    # Create test dataset
    print("Creating test dataset...")
    test_dataset = OrientationMemoryDataset(
        n_trials=n_eval_trials,
        kappa=config['vonmises_kappa'],
        seed=config['seed'] + 1000  # Different seed from training
    )
    
    # Evaluate
    true_oris, pred_oris, errors = evaluate(model, tokenizer, test_dataset, n_eval_trials)
    
    # Print summary statistics
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"Number of trials: {len(errors)}")
    print(f"Mean signed error: {np.mean(errors):.2f} gradians")
    print(f"Median signed error: {np.median(errors):.2f} gradians")
    print(f"Std of signed error: {np.std(errors):.2f} gradians")
    print(f"Mean absolute error: {np.mean(np.abs(errors)):.2f} gradians")
    print(f"Max absolute error: {np.max(np.abs(errors)):.2f} gradians")
    print("="*50)
    
    # Plot and save results
    plot_results(true_oris, pred_oris, errors)
    
    # Save raw data
    np.savez('evaluation_data.npz',
             true_orientations=true_oris,
             predicted_orientations=pred_oris,
             errors=errors)
    print("Raw data saved to evaluation_data.npz")

