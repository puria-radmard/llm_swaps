import yaml
import numpy as np
import torch
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from tqdm import tqdm
import argparse
import pickle
import scipy.optimize
import os
from datetime import datetime

# Import functions from training script
from multiitem_pretrained.train_multi import (
    sample_response_from_mixture,
    generate_full_prompt,
    generate_context_examples,
    compute_vonmises_mixture_pmf,
    sample_with_min_distance
)


def load_model(save_dir, config):
    """Load model from save directory containing config.yaml and lora/."""
    print("Loading model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        config['model_name'],
        torch_dtype=torch.bfloat16 if config['use_bf16'] else torch.float32,
        device_map='auto'
    )
    
    # Load LoRA weights
    lora_dir = os.path.join(save_dir, 'lora')
    print(f"Loading LoRA weights from {lora_dir}")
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


def negative_log_likelihood(params, responses, items_list, cued_indices_list):
    """
    Compute negative log likelihood for mixture model.
    
    Args:
        params: [log_kappa, logit_p_correct]
        responses: Array of observed responses [n_trials]
        items_list: List of item lists for each trial
        cued_indices_list: List of cued indices for each trial
    """
    log_kappa, logit_p_correct = params
    
    # Transform back to original space
    kappa = np.exp(log_kappa)
    p_correct = 1.0 / (1.0 + np.exp(-logit_p_correct))
    
    # Compute log likelihood
    total_log_lik = 0.0
    for response, items, cued_idx in zip(responses, items_list, cued_indices_list):
        # Compute mixture PMF for this trial
        mixture_pmf = compute_vonmises_mixture_pmf(items, cued_idx, kappa, p_correct)
        
        # Add log probability of observed response
        prob = mixture_pmf[response]
        if prob <= 0:
            prob = 1e-10  # Avoid log(0)
        total_log_lik += np.log(prob)
    
    return -total_log_lik


def fit_mixture_model(responses, items_list, cued_indices_list, n_inits=10):
    """
    Fit mixture model via MLE with multiple random initializations.
    
    Returns:
        kappa_est, p_correct_est: Estimated parameters
    """
    best_params = None
    best_nll = np.inf
    
    for _ in range(n_inits):
        # Random initialization
        init_log_kappa = np.log(np.random.uniform(1.0, 15.0))
        init_logit_p = np.random.randn()  # Random logit
        init_params = [init_log_kappa, init_logit_p]
        
        result = scipy.optimize.minimize(
            negative_log_likelihood,
            init_params,
            args=(responses, items_list, cued_indices_list),
            method='L-BFGS-B',
            options={'maxiter': 1000}
        )
        
        if result.fun < best_nll:
            best_nll = result.fun
            best_params = result.x

    
    # Transform back
    log_kappa, logit_p = best_params
    kappa_est = np.exp(log_kappa)
    p_correct_est = 1.0 / (1.0 + np.exp(-logit_p))
    
    return kappa_est, p_correct_est


def generate_baseline_estimates(true_kappa, true_p_correct, N, min_location_distance,
                                min_direction_distance, n_populations=16, n_samples=50):
    """Generate baseline parameter estimates from true mixture populations."""
    baseline_estimates = []
    
    for _ in range(n_populations):
        # Generate population of responses from true mixture
        responses = []
        items_list = []
        cued_indices_list = []
        
        for _ in range(n_samples):
            # Sample items
            locations = sample_with_min_distance(N, 400, min_location_distance)
            directions = sample_with_min_distance(N, 400, min_direction_distance)
            items = list(zip(locations, directions))
            
            # Random cue
            cued_idx = np.random.randint(0, N)
            
            # Sample response from true mixture
            response = sample_response_from_mixture(items, cued_idx, true_kappa, true_p_correct)
            
            responses.append(response)
            items_list.append(items)
            cued_indices_list.append(cued_idx)
        
        # Fit mixture model
        kappa_est, p_correct_est = fit_mixture_model(
            np.array(responses), items_list, cued_indices_list
        )
        baseline_estimates.append((kappa_est, p_correct_est))
    
    return baseline_estimates


def evaluate_grid_point(model, tokenizer, true_kappa, true_p_correct, context_length,
                       config, device, n_trials=50):
    """Evaluate model at a single grid point (true_kappa, true_p_correct, context_length)."""
    responses = []
    items_list = []
    cued_indices_list = []
    
    print(f"Evaluating κ={true_kappa:.2f}, p={true_p_correct:.2f}, C={context_length}")
    
    for trial in tqdm(range(n_trials), desc=f"κ={true_kappa:.1f}, p={true_p_correct:.2f}, C={context_length}"):
        # Generate context examples
        examples = generate_context_examples(
            context_length, config['N'], true_kappa, true_p_correct,
            config['delay_durations'], config['min_location_distance'],
            config['min_direction_distance']
        )
        
        # Generate test trial
        test_locations = sample_with_min_distance(config['N'], 400, config['min_location_distance'])
        test_directions = sample_with_min_distance(config['N'], 400, config['min_direction_distance'])
        test_items = list(zip(test_locations, test_directions))
        test_cued_idx = np.random.randint(0, config['N'])
        test_cued_location = test_locations[test_cued_idx]
        test_delay = np.random.choice(config['delay_durations'])
        
        # Generate full prompt
        prompt = generate_full_prompt(examples, test_items, test_delay, test_cued_location)
        
        # Get model response
        pred_ori = generate_response_with_temp(model, tokenizer, prompt, device)
        
        responses.append(pred_ori)
        items_list.append(test_items)
        cued_indices_list.append(test_cued_idx)
    
    # Fit mixture model to model responses
    kappa_est, p_correct_est = fit_mixture_model(
        np.array(responses), items_list, cued_indices_list
    )
    
    return kappa_est, p_correct_est


def update_visualizations(results, config, save_dir):
    """Update and save visualizations after each grid point."""
    kappa_grid = results['kappa_grid']
    p_correct_grid = results['p_correct_grid']
    context_grid = results['context_grid']
    estimated_params = results['estimated_params']
    baseline_params = results['baseline_params']
    
    n_contexts = len(context_grid)
    
    # Create figure with 2 rows × n_contexts columns
    fig, axes = plt.subplots(2, n_contexts, figsize=(5*n_contexts, 10))
    if n_contexts == 1:
        axes = axes.reshape(2, 1)
    
    # Color maps
    p_correct_colors = plt.cm.viridis(np.linspace(0, 1, len(p_correct_grid)))
    kappa_colors = plt.cm.plasma(np.linspace(0, 1, len(kappa_grid)))
    
    # Row 0: Estimated kappa vs true kappa (lines colored by p_correct)
    for c_idx, context_length in enumerate(context_grid):
        ax = axes[0, c_idx]
        
        # Plot baseline range for kappa (aggregate across all p_correct values)
        all_baseline_kappas = []
        for true_kappa in kappa_grid:
            for true_p_correct in p_correct_grid:
                key = (true_kappa, true_p_correct)
                if key in baseline_params:
                    baseline_list = baseline_params[key]
                    all_baseline_kappas.extend([k for k, p in baseline_list])
        
        if all_baseline_kappas:
            # Plot overall baseline uncertainty as shaded region
            baseline_mean = np.mean(all_baseline_kappas)
            baseline_std = np.std(all_baseline_kappas)

            print('REMOVING BASELINE FOR NOW')
            # ax.axhspan(baseline_mean - baseline_std, baseline_mean + baseline_std,
            #           alpha=0.1, color='gray', label='Baseline ±1σ')
        
        # Plot model estimates for each p_correct
        for p_idx, true_p_correct in enumerate(p_correct_grid):
            est_kappas = []
            true_kappas = []
            
            for true_kappa in kappa_grid:
                key = (true_kappa, true_p_correct, context_length)
                if key in estimated_params:
                    kappa_est, _ = estimated_params[key]
                    est_kappas.append(kappa_est)
                    true_kappas.append(true_kappa)
            
            if est_kappas:
                ax.plot(true_kappas, est_kappas, 'x-', color=p_correct_colors[p_idx],
                       label=f'p={true_p_correct:.2f}', markersize=8, linewidth=2)
        
        # Perfect inference line
        ax.plot(kappa_grid, kappa_grid, 'k--', alpha=0.5, label='Perfect')
        
        ax.set_xlabel('True κ')
        ax.set_ylabel('Estimated κ')
        ax.set_title(f'C={context_length}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # Row 1: Estimated p_correct vs true p_correct (lines colored by kappa)
    for c_idx, context_length in enumerate(context_grid):
        ax = axes[1, c_idx]
        
        # Plot baseline range for p_correct (aggregate across all kappa values)
        all_baseline_ps = []
        for true_kappa in kappa_grid:
            for true_p_correct in p_correct_grid:
                key = (true_kappa, true_p_correct)
                if key in baseline_params:
                    baseline_list = baseline_params[key]
                    all_baseline_ps.extend([p for k, p in baseline_list])
        
        if all_baseline_ps:
            baseline_mean = np.mean(all_baseline_ps)
            baseline_std = np.std(all_baseline_ps)
            print('REMOVING BASELINE FOR NOW')
            # ax.axhspan(baseline_mean - baseline_std, baseline_mean + baseline_std,
            #           alpha=0.1, color='gray', label='Baseline ±1σ')
        
        # Plot model estimates for each kappa
        for k_idx, true_kappa in enumerate(kappa_grid):
            est_ps = []
            true_ps = []
            
            for true_p_correct in p_correct_grid:
                key = (true_kappa, true_p_correct, context_length)
                if key in estimated_params:
                    _, p_est = estimated_params[key]
                    est_ps.append(p_est)
                    true_ps.append(true_p_correct)
            
            if est_ps:
                ax.plot(true_ps, est_ps, 'x-', color=kappa_colors[k_idx],
                       label=f'κ={true_kappa:.1f}', markersize=8, linewidth=2)
        
        # Perfect inference line
        ax.plot(p_correct_grid, p_correct_grid, 'k--', alpha=0.5, label='Perfect')
        
        ax.set_xlabel('True p_correct')
        ax.set_ylabel('Estimated p_correct')
        ax.set_title(f'C={context_length}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'parameter_inference.png'), dpi=300, bbox_inches='tight')
    plt.close()


def load_or_create_results(save_dir, kappa_grid, p_correct_grid, context_grid, resume=False):
    """Load existing results or create new ones."""
    results_path = os.path.join(save_dir, 'eval_results.pkl')
    
    if resume and os.path.exists(results_path):
        print(f"Loading existing results from {results_path}")
        with open(results_path, 'rb') as f:
            results = pickle.load(f)
        
        # Verify grids match
        if not (np.allclose(results['kappa_grid'], kappa_grid) and 
                np.allclose(results['p_correct_grid'], p_correct_grid) and
                np.allclose(results['context_grid'], context_grid)):
            print("Warning: Grid mismatch! Creating new results.")
            results = create_new_results(kappa_grid, p_correct_grid, context_grid)
    else:
        if resume and not os.path.exists(results_path):
            print(f"Resume requested but no results found at {results_path}")
        print("Creating new results")
        results = create_new_results(kappa_grid, p_correct_grid, context_grid)
    
    return results


def create_new_results(kappa_grid, p_correct_grid, context_grid):
    """Create new results structure."""
    return {
        'kappa_grid': kappa_grid,
        'p_correct_grid': p_correct_grid,
        'context_grid': context_grid,
        'estimated_params': {},  # (true_kappa, true_p_correct, context_length) -> (kappa_est, p_correct_est)
        'baseline_params': {}  # (true_kappa, true_p_correct) -> [(kappa_est, p_correct_est), ...]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', type=str, required=True, 
                       help='Directory containing config.yaml and lora/')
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
    kappa_grid = np.linspace(config['kappa_min'], config['kappa_max'], 4)
    p_correct_grid = np.linspace(config['p_correct_min'], config['p_correct_max'], 4)
    context_grid = np.linspace(config['C_min'], config['C_max'], 4, dtype=int)
    
    print(f"Kappa grid: {kappa_grid}")
    print(f"P_correct grid: {p_correct_grid}")
    print(f"Context length grid: {context_grid}")
    
    # Load or create results
    results = load_or_create_results(args.model_dir, kappa_grid, p_correct_grid, 
                                     context_grid, args.resume)
    
    print('REMOVING BASELINE FOR NOW')
    # # # Generate baseline parameter estimates if not already done
    # # print("Generating baseline parameter estimates from true mixture...")
    # # for true_kappa in tqdm(kappa_grid, desc="Baseline kappas"):
    # #     for true_p_correct in tqdm(p_correct_grid, desc=f"κ={true_kappa:.1f} p_correct", leave=False):
    # #         key = (true_kappa, true_p_correct)
    # #         if key not in results['baseline_params']:
    # #             baseline_estimates = generate_baseline_estimates(
    # #                 true_kappa, true_p_correct, config['N'],
    # #                 config['min_location_distance'], config['min_direction_distance']
    # #             )
    # #             results['baseline_params'][key] = baseline_estimates
    # #             print(f"κ={true_kappa:.2f}, p={true_p_correct:.2f}: baseline estimates = {baseline_estimates[:3]}...")
    
    # Evaluate each grid point
    total_points = len(kappa_grid) * len(p_correct_grid) * len(context_grid)
    completed_points = len(results['estimated_params'])
    
    print(f"Total grid points: {total_points}")
    print(f"Completed points: {completed_points}")
    
    for context_length in context_grid:
        print(f"\n{'='*50}")
        print(f"EVALUATING CONTEXT LENGTH: {context_length}")
        print(f"{'='*50}")
        
        for true_kappa in kappa_grid:
            for true_p_correct in p_correct_grid:
                # Skip if already completed
                key = (true_kappa, true_p_correct, context_length)
                if key in results['estimated_params']:
                    print(f"Skipping κ={true_kappa:.2f}, p={true_p_correct:.2f}, C={context_length} (already done)")
                    continue
                
                completed_points += 1
                print(f"\n=== Grid point {completed_points}/{total_points} ===")
                
                # Evaluate this grid point
                kappa_est, p_correct_est = evaluate_grid_point(
                    model, tokenizer, true_kappa, true_p_correct, context_length,
                    config, device
                )
                
                # Store results
                results['estimated_params'][key] = (kappa_est, p_correct_est)
                
                print(f"True: κ={true_kappa:.2f}, p={true_p_correct:.2f}")
                print(f"Est:  κ={kappa_est:.2f}, p={p_correct_est:.2f}")
                
                # Update visualizations and save results
                update_visualizations(results, config, args.model_dir)
                
                # Save results pickle (efficient protocol)
                with open(os.path.join(args.model_dir, 'eval_results.pkl'), 'wb') as f:
                    pickle.dump(results, f, protocol=4)
    
    update_visualizations(results, config, args.model_dir)
    print(f"\nEvaluation complete! Results saved to {args.model_dir}")
    
    # Print summary
    print("\n" + "="*60)
    print("FINAL RESULTS SUMMARY")
    print("="*60)
    for context_length in context_grid:
        print(f"\nContext length = {context_length}:")
        for true_kappa in kappa_grid:
            for true_p_correct in p_correct_grid:
                key = (true_kappa, true_p_correct, context_length)
                kappa_est, p_correct_est = results['estimated_params'][key]
                baseline = results['baseline_params'][(true_kappa, true_p_correct)]
                baseline_kappas = [k for k, p in baseline]
                baseline_ps = [p for k, p in baseline]
                print(f"  κ={true_kappa:.2f}, p={true_p_correct:.2f}: "
                      f"est_κ={kappa_est:5.2f} (bl={np.mean(baseline_kappas):5.2f}), "
                      f"est_p={p_correct_est:.2f} (bl={np.mean(baseline_ps):.2f})")


if __name__ == "__main__":
    main()