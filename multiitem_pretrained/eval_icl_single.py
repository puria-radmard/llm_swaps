import yaml
import numpy as np
import torch
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from tqdm import tqdm
import argparse
import pickle
import scipy.stats
import os

# Import functions from training script
from multiitem_pretrained.train_single import (
    sample_response_from_vonmises,
    generate_full_prompt,
    generate_context_examples,
    compute_vonmises_pmf
)


def load_model(save_dir, config):
    """Load model from save directory containing config.yaml and final_model/."""
    print("Loading model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        config['model_name'],
        torch_dtype=torch.bfloat16 if config['use_bf16'] else torch.float32,
        device_map='auto'
    )
    
    # Try to load LoRA weights if they exist
    lora_dir = os.path.join(save_dir, 'lora')
    adapter_config_path = os.path.join(save_dir, 'adapter_config.json')
    print(f"Loading LoRA weights from {save_dir}")
    model = PeftModel.from_pretrained(base_model, lora_dir)
    
    model.eval()
    
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
    tokenizer.pad_token = tokenizer.eos_token
    
    return model, tokenizer


def generate_response_with_temp(model, tokenizer, prompt, device, temperature=1.0):
    """Generate a 3-digit response from the model using temperature=1."""
    model.eval()
    
    # Tokenize prompt
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
    
    generated_digits = []
    current_ids = input_ids
    
    with torch.no_grad():
        # Generate 3 digits
        for i in range(3):
            outputs = model(current_ids, use_cache=True)
            logits = outputs.logits[0, -1, :] / temperature
            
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
    predicted_orientation = int(response_str)
    
    return predicted_orientation


def compute_angular_error(true_ori, pred_ori, n_gradians=400):
    """Compute signed angular error between true and predicted orientation."""
    diff = pred_ori - true_ori
    # Account for circular nature - take shortest path
    if diff > n_gradians / 2:
        diff = diff - n_gradians
    elif diff < -n_gradians / 2:
        diff = diff + n_gradians
    return diff


def fit_vonmises_to_errors(errors_gradians):
    """Fit von Mises to angular errors and return estimated kappa."""
    # Convert to radians
    errors_rad = errors_gradians * 2 * np.pi / 400
    
    # Fit von Mises (force loc=0 since errors should be centered at 0)
    kappa_est, _, _ = scipy.stats.vonmises.fit(errors_rad, floc=0)
    return kappa_est


def generate_baseline_kappa_estimates(true_kappa, n_populations=16, n_samples=50):
    """Generate baseline kappa estimates from true von Mises populations."""
    baseline_kappas = []
    
    for _ in range(n_populations):
        # Generate population of responses from true von Mises
        errors = []
        for _ in range(n_samples):
            stimulus = np.random.randint(0, 400)
            response = sample_response_from_vonmises(stimulus, true_kappa)
            errors.append(compute_angular_error(stimulus, response))
        
        # Fit kappa
        estimated_kappa = fit_vonmises_to_errors(np.array(errors))
        baseline_kappas.append(estimated_kappa)
    
    return np.array(baseline_kappas)


def evaluate_grid_point(model, tokenizer, true_kappa, context_length, config, device, n_trials=50):
    """Evaluate model at a single grid point (true_kappa, context_length)."""
    errors = []
    
    print(f"Evaluating kappa={true_kappa:.2f}, context_length={context_length}")
    
    for trial in tqdm(range(n_trials), desc=f"κ={true_kappa:.1f}, C={context_length}"):
        # Generate context examples
        examples = generate_context_examples(
            context_length, true_kappa, config['delay_durations']
        )
        
        # Generate test trial
        test_stimulus = np.random.randint(0, 400)
        test_delay = np.random.choice(config['delay_durations'])
        
        # Generate full prompt
        prompt = generate_full_prompt(examples, test_stimulus, test_delay)
        
        # Get model response
        pred_ori = generate_response_with_temp(model, tokenizer, prompt, device)
        
        # Compute error
        error = compute_angular_error(test_stimulus, pred_ori)
        errors.append(error)
    
    # Fit von Mises to errors
    estimated_kappa = fit_vonmises_to_errors(np.array(errors))
    
    return np.array(errors), estimated_kappa


def update_visualizations(results, config, save_dir):
    """Update and save visualizations after each grid point."""
    kappa_grid = results['kappa_grid']
    context_grid = results['context_grid']
    estimated_kappas = results['estimated_kappas']
    baseline_kappas = results['baseline_kappas']
    all_errors = results['all_errors']
    
    # Create line plot: estimated vs true kappa
    plt.figure(figsize=(12, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(context_grid)))
    
    # Plot baseline range (ground truth from true von Mises)
    baseline_means = []
    baseline_stds = []
    for true_kappa in kappa_grid:
        if true_kappa in baseline_kappas:
            kappas = baseline_kappas[true_kappa]
            baseline_means.append(np.mean(kappas))
            baseline_stds.append(np.std(kappas))
        else:
            baseline_means.append(np.nan)
            baseline_stds.append(np.nan)
    
    baseline_means = np.array(baseline_means)
    baseline_stds = np.array(baseline_stds)
    
    # Plot baseline range
    plt.fill_between(
        kappa_grid, 
        baseline_means - baseline_stds,
        baseline_means + baseline_stds,
        alpha=0.2, color='gray', label='True von Mises baseline (±1σ)'
    )
    plt.plot(kappa_grid, baseline_means, 
            'k-', alpha=0.5, label='True von Mises mean')

    # Plot model estimates for each context length
    for i, context_length in enumerate(context_grid):
        est_kappas_for_context = [estimated_kappas.get((k, context_length), np.nan) 
                                 for k in kappa_grid]
        
        # Only plot if we have data
        mask = ~np.isnan(est_kappas_for_context)
        if np.any(mask):
            plt.plot(np.array(kappa_grid)[mask], np.array(est_kappas_for_context)[mask], 
                    'x-', color=colors[i], label=f'Model C={context_length}', 
                    markersize=8, linewidth=2)
    
    # Perfect prediction line
    plt.plot(kappa_grid, kappa_grid, 'k--', alpha=0.5, label='Perfect inference')
    
    plt.xlabel('True Kappa')
    plt.ylabel('Estimated Kappa')
    plt.title('In-Context Kappa Inference Performance')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'kappa_inference.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create error histograms
    n_kappas = len(kappa_grid)
    fig, axes = plt.subplots(1, n_kappas, figsize=(4*n_kappas, 4))
    if n_kappas == 1:
        axes = [axes]
    
    for i, true_kappa in enumerate(kappa_grid):
        ax = axes[i]
        
        # Plot histograms for each context length
        for j, context_length in enumerate(context_grid):
            errors = all_errors.get((true_kappa, context_length), np.array([]))
            if len(errors) > 0:
                ax.hist(errors, bins=20, alpha=0.6, color=colors[j], 
                       label=f'C={context_length}', density=True)
        
        # Plot true von Mises distribution
        error_range = np.linspace(-200, 200, 1000)
        true_pmf = compute_vonmises_pmf(0, kappa=true_kappa, n_gradians=400)
        # Convert to error distribution (centered at 0)
        error_probs = np.interp(error_range % 400, np.arange(400), true_pmf)
        ax.plot(error_range, error_probs / np.sum(error_probs) * 400, 'k--', 
               linewidth=2, label='True distribution')
        
        ax.set_xlabel('Angular Error (gradians)')
        ax.set_ylabel('Density')
        ax.set_title(f'κ = {true_kappa:.1f}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'error_distributions.png'), dpi=300, bbox_inches='tight')
    plt.close()


def load_or_create_results(save_dir, kappa_grid, context_grid, resume=False):
    """Load existing results or create new ones."""
    results_path = os.path.join(save_dir, 'eval_results.pkl')
    
    if resume and os.path.exists(results_path):
        print(f"Loading existing results from {results_path}")
        with open(results_path, 'rb') as f:
            results = pickle.load(f)
        
        # Verify grids match
        if not (np.allclose(results['kappa_grid'], kappa_grid) and 
                np.allclose(results['context_grid'], context_grid)):
            print("Warning: Grid mismatch! Creating new results.")
            results = create_new_results(kappa_grid, context_grid)
    else:
        if resume and not os.path.exists(results_path):
            print(f"Resume requested but no results found at {results_path}")
        print("Creating new results")
        results = create_new_results(kappa_grid, context_grid)
    
    return results


def create_new_results(kappa_grid, context_grid):
    """Create new results structure."""
    return {
        'kappa_grid': kappa_grid,
        'context_grid': context_grid,
        'estimated_kappas': {},  # (true_kappa, context_length) -> estimated_kappa
        'all_errors': {},  # (true_kappa, context_length) -> errors array
        'baseline_kappas': {}  # true_kappa -> array of baseline estimates
    }


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', type=str, required=True, 
                       help='Directory containing config.yaml and final_model/')
    parser.add_argument('--resume', action='store_true', 
                       help='Resume from existing evaluation in model_dir')
    args = parser.parse_args()
    
    # Load config from model directory
    config_path = os.path.join(args.model_dir, 'config.yaml')
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"No config.yaml found in {args.model_dir}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Set seed
    np.random.seed(config['seed'] + 9999)  # Different from training
    torch.manual_seed(config['seed'] + 9999)
    
    # Load model
    model, tokenizer = load_model(args.model_dir, config)
    
    # Create evaluation grids
    kappa_grid = np.linspace(config['kappa_min'], config['kappa_max'], 5)
    context_grid = np.linspace(config['C_min'], config['C_max'], 5, dtype=int)
    
    print(f"Kappa grid: {kappa_grid}")
    print(f"Context length grid: {context_grid}")
    
    # Load or create results
    results = load_or_create_results(args.model_dir, kappa_grid, context_grid)
    
    # Generate baseline kappa estimates if not already done
    print("Generating baseline kappa estimates from true von Mises...")
    for true_kappa in tqdm(kappa_grid, desc="Baseline kappas"):
        if true_kappa not in results['baseline_kappas']:
            baseline_kappas = generate_baseline_kappa_estimates(true_kappa)
            results['baseline_kappas'][true_kappa] = baseline_kappas
            print(f"Kappa {true_kappa:.2f}: baseline estimates = {baseline_kappas}")
    
    # Evaluate each grid point
    total_points = len(kappa_grid) * len(context_grid)
    completed_points = len(results['estimated_kappas'])
    
    print(f"Total grid points: {total_points}")
    print(f"Completed points: {completed_points}")
    
    for context_length in context_grid:
        print(f"\n{'='*50}")
        print(f"EVALUATING CONTEXT LENGTH: {context_length}")
        print(f"{'='*50}")
        
        for true_kappa in kappa_grid:
            # Skip if already completed
            if (true_kappa, context_length) in results['estimated_kappas']:
                print(f"Skipping κ={true_kappa:.2f}, C={context_length} (already done)")
                continue
            
            completed_points += 1
            print(f"\n=== Grid point {completed_points}/{total_points} ===")
            
            # Evaluate this grid point
            errors, estimated_kappa = evaluate_grid_point(
                model, tokenizer, true_kappa, context_length, config, device
            )
            
            # Store results
            results['estimated_kappas'][(true_kappa, context_length)] = estimated_kappa
            results['all_errors'][(true_kappa, context_length)] = errors
            
            print(f"True kappa: {true_kappa:.2f}, Estimated kappa: {estimated_kappa:.2f}")
            print(f"Mean absolute error: {np.mean(np.abs(errors)):.2f}")
            
            # Update visualizations and save results
            update_visualizations(results, config, args.model_dir)
            
            # Save results pickle
            with open(os.path.join(args.model_dir, 'eval_results.pkl'), 'wb') as f:
                pickle.dump(results, f)
    
    print(f"\nEvaluation complete! Results saved to {args.model_dir}")
    
    # Print summary
    print("\n" + "="*60)
    print("FINAL RESULTS SUMMARY")
    print("="*60)
    for context_length in context_grid:
        print(f"\nContext length = {context_length}:")
        for true_kappa in kappa_grid:
            est_kappa = results['estimated_kappas'][(true_kappa, context_length)]
            errors = results['all_errors'][(true_kappa, context_length)]
            mae = np.mean(np.abs(errors))
            baseline = results['baseline_kappas'][true_kappa]
            baseline_mean = np.mean(baseline)
            print(f"  κ={true_kappa:.2f}: est={est_kappa:6.2f}, baseline={baseline_mean:6.2f}, MAE={mae:6.2f}")

