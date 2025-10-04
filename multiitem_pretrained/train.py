import yaml
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import os
from datetime import datetime
import matplotlib.pyplot as plt



def orientation_to_string(orientation):
    """Convert orientation (0-399) to 3-digit string."""
    return f"{orientation:03d}"

def string_to_orientation(s):
    """Convert 3-digit string to orientation."""
    return int(s)

def compute_vonmises_pmf(true_orientation, kappa=4.0, n_gradians=400):
    """Compute von Mises PMF over all orientations."""
    # Convert gradians to radians (400 gradians = 2π radians)

    true_orientation = (true_orientation + 50) % 400
    true_angle = true_orientation * 2 * np.pi / n_gradians
    
    # Compute probabilities for all orientations
    orientations = np.arange(n_gradians)
    angles = orientations * 2 * np.pi / n_gradians
    
    # Von Mises PDF
    probs = np.exp(kappa * np.cos(angles - true_angle))
    probs = probs / probs.sum()  # Normalize

    return probs

def compute_conditional_distributions(vonmises_pmf):
    """
    Compute conditional distributions for autoregressive generation.
    Returns:
        p_first: [4] - P(first digit)
        p_second_given_first: [4, 10] - P(second | first)
        p_third_given_first_second: [4, 10, 10] - P(third | first, second)
    """
    # Reshape to [4, 10, 10] grid (first digit, second digit, third digit)
    grid = vonmises_pmf.reshape(4, 10, 10)
    
    # P(first digit)
    p_first = grid.sum(axis=(1, 2))
    
    # P(second | first) = P(first, second) / P(first)
    p_second_given_first = grid.sum(axis=2) / p_first[:, None]
    
    # P(third | first, second) = P(third, second, first) / P(first, second)
    p_third_given_first_second = grid / grid.sum(axis=2, keepdims=True)
    
    return p_first, p_second_given_first, p_third_given_first_second

def generate_trial_prompt(true_orientation, delay_ms=1000):
    """Generate a trial prompt matching Centaur format."""
    ori_str = f"{true_orientation:03d}"
    prompt = (
        f"You are performing a working memory task. "
        f"Your task is to observe oriented bars, which have orientations from 0 to 399 gradians around the circle. "
        f"After a pause, you must respond with the orientation you observed as a three-digit number.\n\n"
        f"You observe a bar oriented at {ori_str} gradians. "
        f"You observe no stimuli for a delay of duration {delay_ms}ms. "
        f"You respond with <<"
    )
    return prompt

class OrientationMemoryDataset(Dataset):
    def __init__(self, n_trials, kappa, seed=42):
        self.n_trials = n_trials
        self.kappa = kappa
        np.random.seed(seed)
        
        # Generate random true orientations
        self.true_orientations = np.random.randint(0, 400, size=n_trials)
        
        # Precompute all conditional distributions
        self.conditional_dists = []
        for true_ori in self.true_orientations:
            pmf = compute_vonmises_pmf(true_ori, kappa=kappa)
            p_first, p_second, p_third = compute_conditional_distributions(pmf)
            self.conditional_dists.append((p_first, p_second, p_third))
    
    def __len__(self):
        return self.n_trials
    
    def __getitem__(self, idx):
        return {
            'true_orientation': self.true_orientations[idx],
            'p_first': self.conditional_dists[idx][0],
            'p_second_given_first': self.conditional_dists[idx][1],
            'p_third_given_first_second': self.conditional_dists[idx][2]
        }

def train_step(model, batch, tokenizer, K_samples):
    """
    Perform one training step with K samples per trial.
    """
    model.train()
    total_loss = 0.0

    detailed_loss = {
        1: 0.0,
        2: 0.0,
        3: 0.0,
    }
    
    for trial_idx in range(len(batch['true_orientation'])):
        true_ori = batch['true_orientation'][trial_idx].item()
        p_first = batch['p_first'][trial_idx].cpu().numpy()
        p_second = batch['p_second_given_first'][trial_idx].cpu().numpy()
        p_third = batch['p_third_given_first_second'][trial_idx].cpu().numpy()
        
        # Generate prompt
        prompt = generate_trial_prompt(true_ori)
        
        # Tokenize prompt
        prompt_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
        
        # Sample K paths
        for k in range(K_samples):
            # Get model's distribution over first digit (WITH gradients)
            outputs = model(prompt_ids)
            logits = outputs.logits[0, -1, :]  # Last token
            
            # Get token IDs for digits 0-3
            digit_tokens = [tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(4)]
            first_digit_logits = logits[digit_tokens]
            first_digit_log_probs = F.log_softmax(first_digit_logits, dim=0)
            
            # Compute cross-entropy for first digit
            target_first = torch.tensor(p_first, dtype=torch.float32, device=device)
            loss_first = -torch.sum(target_first * first_digit_log_probs)
            
            # Sample first digit (detach for sampling, but loss has gradients)
            with torch.no_grad():
                first_digit_probs = F.softmax(first_digit_logits, dim=0)
                float_first_digit_probs = first_digit_probs.cpu().float().numpy()
                float_first_digit_probs = float_first_digit_probs / float_first_digit_probs.sum()
                sampled_first = np.random.choice(4, p=float_first_digit_probs)
            
            # Append first digit to prompt
            first_token = tokenizer.encode(str(sampled_first), add_special_tokens=False)[0]
            current_ids = torch.cat([prompt_ids, torch.tensor([[first_token]], device=device)], dim=1)
            
            # Get model's distribution over second digit (WITH gradients)
            outputs = model(current_ids)
            logits = outputs.logits[0, -1, :]
            
            digit_tokens_10 = [tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
            second_digit_logits = logits[digit_tokens_10]
            second_digit_log_probs = F.log_softmax(second_digit_logits, dim=0)
            
            # Compute cross-entropy for second digit
            target_second = torch.tensor(p_second[sampled_first], dtype=torch.float32, device=device)
            loss_second = -torch.sum(target_second * second_digit_log_probs)
            
            # Sample second digit
            with torch.no_grad():
                second_digit_probs = F.softmax(second_digit_logits, dim=0)
                float_second_digit_probs = second_digit_probs.cpu().float().numpy()
                float_second_digit_probs = float_second_digit_probs / float_second_digit_probs.sum()
                sampled_second = np.random.choice(10, p=float_second_digit_probs)
            
            # Append second digit
            second_token = tokenizer.encode(str(sampled_second), add_special_tokens=False)[0]
            current_ids = torch.cat([current_ids, torch.tensor([[second_token]], device=device)], dim=1)
            
            # Get model's distribution over third digit (WITH gradients)
            outputs = model(current_ids)
            logits = outputs.logits[0, -1, :]
            
            third_digit_logits = logits[digit_tokens_10]
            third_digit_log_probs = F.log_softmax(third_digit_logits, dim=0)
            
            # Compute cross-entropy for third digit
            target_third = torch.tensor(p_third[sampled_first, sampled_second], dtype=torch.float32, device=device)
            loss_third = -torch.sum(target_third * third_digit_log_probs)
            
            # Total loss for this sample
            all_losses = (loss_first, loss_second, loss_third)
            sample_loss = sum(all_losses) / 3.0
            total_loss += sample_loss

            for d, dl in enumerate(all_losses, 1):
                detailed_loss[d] += dl.item()
    
    # Average over all trials and samples
    avg_loss = total_loss / (len(batch['true_orientation']) * K_samples)
    avg_detailed_loss = {k: v / (len(batch['true_orientation']) * K_samples) for k, v in detailed_loss.items()}
    
    return avg_loss, avg_detailed_loss



if __name__ == '__main__':

    # Load config
    with open('multiitem_pretrained/config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model and tokenizer
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
    model = AutoModelForCausalLM.from_pretrained(
        config['model_name'],
        torch_dtype=torch.bfloat16 if config['use_bf16'] else torch.float32,
        device_map='auto'
    )

    # Add LoRA
    lora_config = LoraConfig(
        r=config['lora_rank'],
        lora_alpha=config['lora_alpha'],
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=config['lora_dropout'],
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Create dataset
    print("Creating dataset...")
    train_dataset = OrientationMemoryDataset(
        n_trials=config['n_train_trials'],
        kappa=config['vonmises_kappa'],
        seed=config['seed']
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True
    )
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )

    all_losses = []
    all_detailed_losses = {1: [], 2: [], 3: []}

    datetimestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"runs_pretrained/save_{datetimestamp}"
    os.makedirs(save_dir, exist_ok=True)
    
    # Training loop
    print("Starting training...")
    for epoch in range(config['n_epochs']):
        epoch_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['n_epochs']}")

        it = 0
        
        for batch in progress_bar:
            optimizer.zero_grad()
            
            loss, detailed_loss = train_step(model, batch, tokenizer, config['K_samples'])
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})

            all_losses.append(loss.item())
            for k in detailed_loss.keys():
                all_detailed_losses[k].append(detailed_loss[k])
            
            if it % 10 == 0:
                # Plot losses every n epochs
                plt.figure(figsize=(10, 6))
                plt.plot(all_losses, label='Total Loss')
                for k in all_detailed_losses:
                    plt.plot(all_detailed_losses[k], label=f'Digit {k} Loss')
                plt.xlabel('Step')
                plt.ylabel('Loss')
                plt.legend()
                plt.title('Training Losses')
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir, 'loss.png'))
                plt.close()

            it += 1

        avg_epoch_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1} - Average Loss: {avg_epoch_loss:.4f}")
        
        # Save checkpoint
        # model.save_pretrained(f"checkpoints/epoch_{epoch+1}")
        # print(f"Saved checkpoint at epoch {epoch+1}")
        pass

    
    print("Training complete!")
    model.save_pretrained("checkpoints/final")


