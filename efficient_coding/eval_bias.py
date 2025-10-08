import os, sys
import yaml
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm

from efficient_coding.data import HierarchicalVonMisesDataset
from efficient_coding.model import ContinuousTransformer


def estimate_context_mean(stimuli, is_break):
    """
    Estimate the context mean from stimuli.
    Uses circular mean of all non-break stimuli.
    
    Args:
        stimuli: [seq_len, 2]
        is_break: [seq_len]
    
    Returns:
        mean_angle: scalar angle in radians
    """
    non_break_stimuli = stimuli[~is_break]
    
    # Compute circular mean
    mean_x = non_break_stimuli[:, 0].mean()
    mean_y = non_break_stimuli[:, 1].mean()
    mean_angle = torch.atan2(mean_y, mean_x)
    
    return mean_angle


def generate_test_block(true_angle, n_stimuli, kappa_stim, radial_noise_sigma=0.1):
    """
    Generate a test block with stimuli centered on true_angle.
    
    Args:
        true_angle: angle in radians
        n_stimuli: number of stimuli in block
        kappa_stim: concentration parameter
        radial_noise_sigma: std of radial Gaussian noise
    
    Returns:
        stimuli: [n_stimuli, 2] tensor
    """
    # Sample from von Mises
    angles = np.random.vonmises(true_angle, kappa_stim, size=n_stimuli)
    x = np.cos(angles)
    y = np.sin(angles)
    stimuli = np.stack([x, y], axis=-1)
    
    # Add radial noise
    noise = np.random.normal(0, radial_noise_sigma, size=stimuli.shape)
    stimuli = stimuli + noise
    
    return torch.tensor(stimuli, dtype=torch.float32)


def get_prediction_error(model, context_stimuli, test_block, device):
    """
    Get signed prediction error for a test block appended to context.
    
    Args:
        model: trained model
        context_stimuli: [seq_len, 2] context
        test_block: [n_test, 2] test stimuli
        device: torch device
    
    Returns:
        error: signed angular error in radians (predicted - true), averaged over test block
    """
    # Append break signal and test block
    break_signal = torch.zeros(1, 2, device=device)
    full_seq = torch.cat([context_stimuli, break_signal, test_block], dim=0).unsqueeze(0)  # [1, total_len, 2]
    
    # Run through model
    with torch.no_grad():
        output = model(full_seq, return_intermediates=False)
    
    # Get predictions for test block positions
    # Predictions start after context + break
    test_start_idx = context_stimuli.shape[0] + 1
    predictions = output.output[0, test_start_idx:test_start_idx + len(test_block)]  # [n_test, 2]
    
    # Compute signed angular error (predicted - true)
    pred_angles = torch.atan2(predictions[:, 1], predictions[:, 0])
    true_angles = torch.atan2(test_block[:, 1], test_block[:, 0])
    
    # Signed difference, wrapped to [-pi, pi]
    angular_diff = pred_angles - true_angles
    angular_diff = torch.atan2(torch.sin(angular_diff), torch.cos(angular_diff))
    
    return angular_diff.mean().item()


if __name__ == '__main__':
    
    if len(sys.argv) < 2:
        print("Usage: python test_sensitivity.py <path_to_checkpoint_dir>")
        sys.exit(1)
    
    checkpoint_dir = sys.argv[1]
    
    # Load config from save path
    with open(os.path.join(checkpoint_dir, 'config.yaml'), 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup device
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataset (for generating test blocks)
    dataset = HierarchicalVonMisesDataset(
        kappa_prior=config['kappa_prior'],
        kappa_stim=config['kappa_stim'],
        n_min=config['n_min'],
        n_max=config['n_max'],
        n_blocks_per_context=config['n_blocks_per_context'] - 1,  # One less to leave room for test block
        prior_type=config['prior_type'],
        device=device
    )
    
    # Create and load model
    model = ContinuousTransformer(
        input_dim=2,
        embed_dim=config['embed_dim'],
        num_layers=config['num_layers'],
        num_heads=config['num_heads'],
        max_seq_len=config['max_seq_len'],
        mlp_ratio=config['mlp_ratio'],
        dropout=0.0  # No dropout at test time
    ).to(device)
    
    model.load_state_dict(torch.load(os.path.join(checkpoint_dir, 'model.pt'), map_location=device))
    model.eval()
    
    print("Model loaded successfully")
    
    # Parameters for test
    num_eval_contexts = 100
    num_test_angles = 72  # Every 5 degrees
    test_block_size = 5
    
    test_angles = np.linspace(0, 2*np.pi, num_test_angles, endpoint=False)
    
    # Storage for results
    # We'll store error as a function of (test_angle - context_mean)
    all_angle_diffs = []
    all_errors = []
    
    print(f"Evaluating on {num_eval_contexts} contexts...")
    
    # Generate contexts and evaluate
    for ctx_idx in tqdm(range(num_eval_contexts)):
        # Generate a single context
        batch_data = dataset.generate_batch(batch_size=1)
        context_stimuli = batch_data['stimuli'][0].to(device)  # [seq_len, 2]
        is_break = batch_data['is_break'][0]
        
        # Estimate context mean
        # context_mean = batch_data['prior_means'].item()
        context_mean = estimate_context_mean(context_stimuli, is_break).item()
        
        # Test at different angles
        for test_angle in test_angles:
            # Generate test block
            test_block = generate_test_block(
                test_angle,
                test_block_size,
                config['kappa_stim']
            ).to(device)
            
            # Get prediction error
            error = get_prediction_error(model, context_stimuli, test_block, device)
            
            # Compute angular difference from context mean
            angle_diff = test_angle - context_mean
            # Wrap to [-pi, pi]
            angle_diff = np.arctan2(np.sin(angle_diff), np.cos(angle_diff))
            
            all_angle_diffs.append(angle_diff)
            all_errors.append(error)
    
    # Convert to arrays
    all_angle_diffs = np.array(all_angle_diffs)
    all_errors = np.array(all_errors)
    
    # Bin by angle difference for plotting
    n_bins = 36  # 10 degree bins
    bins = np.linspace(-np.pi, np.pi, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    
    binned_errors_mean = []
    binned_errors_sem = []
    
    for i in range(n_bins):
        mask = (all_angle_diffs >= bins[i]) & (all_angle_diffs < bins[i+1])
        if mask.sum() > 0:
            binned_errors_mean.append(all_errors[mask].mean())
            binned_errors_sem.append(all_errors[mask].std() / np.sqrt(mask.sum()))
        else:
            binned_errors_mean.append(np.nan)
            binned_errors_sem.append(np.nan)
    
    binned_errors_mean = np.array(binned_errors_mean)
    binned_errors_sem = np.array(binned_errors_sem)
    
    # Plot results
    plt.figure(figsize=(10, 6))
    plt.errorbar(
        bin_centers, 
        binned_errors_mean,
        yerr=binned_errors_sem,
        fmt='o-',
        capsize=5,
        label='Signed prediction error'
    )
    plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    plt.axhline(y=binned_errors_mean[~np.isnan(binned_errors_mean)].mean(), 
                color='r', linestyle='--', alpha=0.5, label='Overall mean')
    plt.xlabel('Test angle - Context mean (radians)')
    plt.ylabel('Signed angular prediction error (radians)\n(predicted - true)')
    plt.title('Prediction error as function of distance from context mean')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    save_path = Path(checkpoint_dir) / 'sensitivity_analysis.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to {save_path}")
    plt.close()
    
    # Print summary statistics
    print(f"\nSummary statistics:")
    print(f"Mean signed error: {all_errors.mean():.4f} rad")
    print(f"Std signed error: {all_errors.std():.4f} rad")