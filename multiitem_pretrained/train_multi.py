import yaml
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
import os
from datetime import datetime
import matplotlib.pyplot as plt
import argparse


def angular_distance(a, b, n_gradians=400):
    """Compute angular distance between two orientations."""
    diff = abs(a - b)
    return min(diff, n_gradians - diff)


def sample_with_min_distance(N, n_gradians, min_dist):
    """Sample N orientations with minimum angular distance between them."""
    # Check if configuration is feasible
    if N * min_dist > n_gradians:
        raise ValueError(
            f"Cannot place {N} items with min_dist={min_dist} in {n_gradians} gradians. "
            f"Need at least {N * min_dist} gradians."
        )
    
    orientations = []
    max_attempts = 10000
    
    for i in range(N):
        for attempt in range(max_attempts):
            candidate = np.random.randint(0, n_gradians)
            
            # Check distance to all existing orientations
            if all(angular_distance(candidate, existing, n_gradians) >= min_dist 
                   for existing in orientations):
                orientations.append(candidate)
                break
        else:
            raise RuntimeError(
                f"Failed to place {N} items with min_dist={min_dist} after {max_attempts} attempts"
            )
    
    return orientations


def compute_vonmises_pmf(true_orientation, kappa=4.0, n_gradians=400):
    """Compute von Mises PMF over all orientations."""
    true_angle = true_orientation * 2 * np.pi / n_gradians
    orientations = np.arange(n_gradians)
    angles = orientations * 2 * np.pi / n_gradians
    probs = np.exp(kappa * np.cos(angles - true_angle))
    probs = probs / probs.sum()
    return probs


def compute_vonmises_mixture_pmf(items, cued_idx, kappa, p_correct, n_gradians=400):
    """
    Compute mixture of von Mises distributions.
    
    Args:
        items: List of (location, direction) tuples
        cued_idx: Index of cued item
        kappa: Precision parameter
        p_correct: Probability of reporting correct item
        
    Returns:
        pmf: Mixture distribution over responses [n_gradians]
    """
    N = len(items)
    directions = [direction for _, direction in items]
    cued_direction = directions[cued_idx]
    
    # Compute mixture
    mixture_pmf = np.zeros(n_gradians)
    
    # Add correct von Mises with weight p_correct
    mixture_pmf += p_correct * compute_vonmises_pmf(cued_direction, kappa, n_gradians)
    
    # Add other von Mises distributions with weight (1 - p_correct) / (N - 1)
    swap_weight = (1 - p_correct) / (N - 1)
    for i, direction in enumerate(directions):
        if i != cued_idx:
            mixture_pmf += swap_weight * compute_vonmises_pmf(direction, kappa, n_gradians)
    
    return mixture_pmf


def compute_conditional_distributions(mixture_pmf):
    """Compute conditional distributions for autoregressive generation."""
    grid = mixture_pmf.reshape(4, 10, 10)
    p_first = grid.sum(axis=(1, 2))
    p_second_given_first = grid.sum(axis=2) / p_first[:, None]
    p_third_given_first_second = grid / grid.sum(axis=2, keepdims=True)
    return p_first, p_second_given_first, p_third_given_first_second


def sample_response_from_mixture(items, cued_idx, kappa, p_correct):
    """Sample a response from mixture distribution."""
    pmf = compute_vonmises_mixture_pmf(items, cued_idx, kappa, p_correct)
    response = np.random.choice(400, p=pmf)
    return response


def generate_context_examples(n_examples, N, kappa, p_correct, delay_durations,
                              min_location_distance, min_direction_distance):
    """Generate in-context examples for one batch item."""
    examples = []
    for _ in range(n_examples):
        # Sample N items with minimum distance constraints
        locations = sample_with_min_distance(N, 400, min_location_distance)
        directions = sample_with_min_distance(N, 400, min_direction_distance)
        items = list(zip(locations, directions))
        
        # Randomly select which item to cue
        cued_idx = np.random.randint(0, N)
        cued_location = locations[cued_idx]
        
        # Sample response from mixture distribution
        response = sample_response_from_mixture(items, cued_idx, kappa, p_correct)
        
        # Sample delay
        delay = np.random.choice(delay_durations)
        
        examples.append((items, delay, cued_location, response))
    
    return examples


def generate_full_prompt(examples, test_items, test_delay, test_cued_location):
    """Generate full prompt: instructions + context examples + test trial (no response)."""
    N = len(test_items)
    
    prompt = (
        f"You are performing a working memory task. "
        f"Your task is to observe {N} arrows simultaneously, which have locations and directions "
        f"from 000 to 399 gradians around the circle. "
        f"After a pause, you will be cued with a location and must recall the direction at that location.\n\n"
    )
    
    # Add context examples
    for items, delay, cued_location, response in examples:
        prompt += f"You observe {N} arrows simultaneously:\n"
        for location, direction in items:
            prompt += f"  - Arrow at location {location:03d} pointing direction {direction:03d}\n"
        prompt += f"You observe no stimuli for a delay of duration {delay}ms.\n"
        prompt += f"Recall the arrow at location {cued_location:03d}.\n"
        prompt += f"You respond with direction {response:03d}.\n\n"
    
    # Add test trial (no response yet)
    prompt += f"You observe {N} arrows simultaneously:\n"
    for location, direction in test_items:
        prompt += f"  - Arrow at location {location:03d} pointing direction {direction:03d}\n"
    prompt += f"You observe no stimuli for a delay of duration {test_delay}ms.\n"
    prompt += f"Recall the arrow at location {test_cued_location:03d}.\n"
    prompt += f"You respond with direction "
    
    return prompt


def generate_batch_data(batch_size, n_examples, N, kappa_min, kappa_max,
                       p_correct_min, p_correct_max, delay_durations,
                       min_location_distance, min_direction_distance):
    """
    Generate full prompts and metadata for a batch.
    Returns:
        full_prompts: List[str] - full prompts including context and test
        kappas: List[float] - kappa value for each batch item
        p_corrects: List[float] - p_correct value for each batch item
        test_items: List[List[Tuple]] - test items for each batch item
        test_cued_indices: List[int] - cued index for each batch item
    """
    full_prompts = []
    kappas = []
    p_corrects = []
    test_items_list = []
    test_cued_indices = []
    
    for _ in range(batch_size):
        # Sample kappa and p_correct for this batch item
        kappa = np.random.uniform(kappa_min, kappa_max)
        p_correct = np.random.uniform(p_correct_min, p_correct_max)
        
        # Generate context examples
        examples = generate_context_examples(
            n_examples, N, kappa, p_correct, delay_durations,
            min_location_distance, min_direction_distance
        )
        
        # Generate test trial
        test_locations = sample_with_min_distance(N, 400, min_location_distance)
        test_directions = sample_with_min_distance(N, 400, min_direction_distance)
        test_items = list(zip(test_locations, test_directions))
        test_cued_idx = np.random.randint(0, N)
        test_cued_location = test_locations[test_cued_idx]
        test_delay = np.random.choice(delay_durations)
        
        # Generate full prompt
        prompt = generate_full_prompt(examples, test_items, test_delay, test_cued_location)
        
        full_prompts.append(prompt)
        kappas.append(kappa)
        p_corrects.append(p_correct)
        test_items_list.append(test_items)
        test_cued_indices.append(test_cued_idx)
    
    return full_prompts, kappas, p_corrects, test_items_list, test_cued_indices


def train_step(model, tokenizer, full_prompts, kappas, p_corrects, 
               test_items_list, test_cued_indices, K, device):
    """
    Perform one training step with batched autoregressive sampling.
    
    Args:
        model: The language model
        tokenizer: Tokenizer
        full_prompts: List[str] - full prompts (context + test) for batch
        kappas: List[float] - kappa values for each batch item
        p_corrects: List[float] - p_correct values for each batch item
        test_items_list: List[List[Tuple]] - test items for each batch item
        test_cued_indices: List[int] - cued indices for each batch item
        K: Number of autoregressive samples
        device: Device to run on
    """
    model.train()
    batch_size = len(full_prompts)
    
    # Tokenize all prompts (without padding, assert same length)
    tokenized = [tokenizer(prompt, return_tensors='pt', padding=False) for prompt in full_prompts]
    assert len(set(len(tk['input_ids'][0]) for tk in tokenized)) == 1, "All prompts must be same length"
    input_ids = torch.cat([tk['input_ids'] for tk in tokenized], dim=0).to(device)
    
    # Compute all target distributions (mixture distributions)
    all_p_first = []
    all_p_second = []
    all_p_third = []
    for i in range(batch_size):
        mixture_pmf = compute_vonmises_mixture_pmf(
            test_items_list[i], 
            test_cued_indices[i],
            kappas[i],
            p_corrects[i]
        )
        p_first, p_second, p_third = compute_conditional_distributions(mixture_pmf)
        all_p_first.append(p_first)
        all_p_second.append(p_second)
        all_p_third.append(p_third)
    
    # Stack into tensors [batch_size, ...]
    target_first = torch.tensor(np.stack(all_p_first), dtype=torch.float32, device=device)  # [B, 4]
    target_second = torch.tensor(np.stack(all_p_second), dtype=torch.float32, device=device)  # [B, 4, 10]
    target_third = torch.tensor(np.stack(all_p_third), dtype=torch.float32, device=device)  # [B, 4, 10, 10]
    
    # Get digit token IDs
    digit_tokens_4 = [tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(4)]
    digit_tokens_10 = [tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    
    total_loss = 0.0
    detailed_loss = {1: 0.0, 2: 0.0, 3: 0.0}
    
    # Forward through full prompts to get base KV cache
    with torch.no_grad():
        outputs = model(input_ids=input_ids, use_cache=True)
        base_kv = outputs.past_key_values
    
    # For each sample
    for k in range(K):
        # Clone KV cache for this sample
        current_kv = tuple(
            tuple(layer_kv.clone() for layer_kv in layer_tuple)
            for layer_tuple in base_kv
        )
        
        # FIRST DIGIT
        # Sample first digit from TARGET distribution for all batch items
        target_first_np = target_first.cpu().numpy()  # [B, 4]
        sampled_first = np.array([np.random.choice(4, p=target_first_np[i]) for i in range(batch_size)])
        
        # Get logits for all batch items [B, vocab_size]
        outputs = model(input_ids[:, -1:], past_key_values=current_kv, use_cache=True)
        logits = outputs.logits[:, -1, :]  # [B, vocab_size]
        current_kv = outputs.past_key_values
        
        # Extract first digit logits [B, 4]
        first_digit_logits = logits[:, digit_tokens_4]
        first_digit_log_probs = F.log_softmax(first_digit_logits, dim=1)
        
        # Compute loss for first digit [B]
        eps = 1e-10
        log_target_first = torch.log(target_first + eps)
        loss_first_batch = torch.sum(target_first * (log_target_first - first_digit_log_probs), dim=1)
        loss_first = loss_first_batch.sum()
        
        # SECOND DIGIT
        # Get target distribution for second digit conditioned on sampled first
        target_second_selected = target_second[torch.arange(batch_size), sampled_first]  # [B, 10]
        
        # Sample second digit from TARGET distribution
        target_second_np = target_second_selected.cpu().numpy()
        sampled_second = np.array([np.random.choice(10, p=target_second_np[i]) 
                                  for i in range(batch_size)])
        
        # Create token tensor [B, 1]
        first_tokens = torch.tensor([[tokenizer.encode(str(d), add_special_tokens=False)[0]] 
                                    for d in sampled_first], device=device)
        
        outputs = model(first_tokens, past_key_values=current_kv, use_cache=True)
        logits = outputs.logits[:, -1, :]  # [B, vocab_size]
        current_kv = outputs.past_key_values
        
        # Extract second digit logits [B, 10]
        second_digit_logits = logits[:, digit_tokens_10]
        second_digit_log_probs = F.log_softmax(second_digit_logits, dim=1)
        
        # Compute loss for second digit
        log_target_second = torch.log(target_second_selected + eps)
        loss_second_batch = torch.sum(target_second_selected * (log_target_second - second_digit_log_probs), dim=1)
        loss_second = loss_second_batch.sum()
        
        # THIRD DIGIT
        # Get target distribution for third digit conditioned on sampled first and second
        target_third_selected = target_third[torch.arange(batch_size), sampled_first, sampled_second]  # [B, 10]
        
        # Sample third digit from TARGET distribution
        target_third_np = target_third_selected.cpu().numpy()
        sampled_third = np.array([np.random.choice(10, p=target_third_np[i]) 
                                 for i in range(batch_size)])
        
        second_tokens = torch.tensor([[tokenizer.encode(str(d), add_special_tokens=False)[0]] 
                                     for d in sampled_second], device=device)
        
        outputs = model(second_tokens, past_key_values=current_kv, use_cache=True)
        logits = outputs.logits[:, -1, :]  # [B, vocab_size]
        
        # Extract third digit logits [B, 10]
        third_digit_logits = logits[:, digit_tokens_10]
        third_digit_log_probs = F.log_softmax(third_digit_logits, dim=1)
        
        # Compute loss for third digit
        log_target_third = torch.log(target_third_selected + eps)
        loss_third_batch = torch.sum(target_third_selected * (log_target_third - third_digit_log_probs), dim=1)
        loss_third = loss_third_batch.sum()
        
        # Accumulate losses
        total_loss += (loss_first + loss_second + loss_third) / 3.0
        detailed_loss[1] += loss_first.item()
        detailed_loss[2] += loss_second.item()
        detailed_loss[3] += loss_third.item()
    
    # Average over batch and K
    avg_loss = total_loss / (batch_size * K)
    avg_detailed_loss = {k: v / (batch_size * K) for k, v in detailed_loss.items()}
    
    return avg_loss, avg_detailed_loss


if __name__ == '__main__':
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML file')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Set seed
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    
    # Load model and tokenizer
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
    tokenizer.pad_token = tokenizer.eos_token
    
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
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # Tracking
    all_losses = []
    all_detailed_losses = {1: [], 2: [], 3: []}
    
    datetimestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"runs_incontext_multiitem/save_{datetimestamp}"
    os.makedirs(save_dir, exist_ok=True)
    
    # Save config
    with open(os.path.join(save_dir, 'config.yaml'), 'w') as f:
        yaml.dump(config, f)
    
    # Training loop
    print("Starting training...")
    progress_bar = tqdm(range(config['n_steps']), desc="Training")
    
    for step in progress_bar:
        # Sample number of in-context examples (shared across batch)
        n_examples = np.random.randint(config['C_min'], config['C_max'] + 1)
        
        # Generate batch data (prompts, kappas, p_corrects, test_items, test_cued_indices)
        full_prompts, kappas, p_corrects, test_items_list, test_cued_indices = generate_batch_data(
            config['batch_size'],
            n_examples,
            config['N'],
            config['kappa_min'],
            config['kappa_max'],
            config['p_correct_min'],
            config['p_correct_max'],
            config['delay_durations'],
            config['min_location_distance'],
            config['min_direction_distance']
        )
        
        # Training step
        optimizer.zero_grad()
        loss, detailed_loss = train_step(
            model, tokenizer, full_prompts, kappas, p_corrects,
            test_items_list, test_cued_indices,
            config['K'], device
        )
        loss.backward()
        optimizer.step()
        
        # Track losses
        all_losses.append(loss.item())
        for k in detailed_loss.keys():
            all_detailed_losses[k].append(detailed_loss[k])
        
        progress_bar.set_postfix({'loss': loss.item(), 'n_examples': n_examples})
        
        # Plot every 10 steps
        if step % 10 == 0:
            plt.figure(figsize=(10, 6))
            plt.plot(all_losses, label='Total Loss', alpha=0.7)
            for k in all_detailed_losses:
                plt.plot(all_detailed_losses[k], label=f'Digit {k} Loss', alpha=0.7)
            plt.xlabel('Step')
            plt.ylabel('Loss')
            plt.legend()
            plt.title('Training Losses')
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, 'loss.png'))
            plt.close()
    
        # Save every 100 steps
        if step % 100 == 0:
            model.save_pretrained(os.path.join(save_dir, "lora"))

    print("Training complete!")
    print(f"Model saved to {save_dir}")