import os, sys
import yaml
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm

from efficient_coding.data import HierarchicalVonMisesDataset
from efficient_coding.model import ContinuousTransformer
from efficient_coding.eval_bias import (
    estimate_context_mean,
    generate_test_block,
    get_prediction_error
)


def create_2d_error_heatmap(
    model, 
    dataset, 
    device, 
    num_eval_contexts=100,
    num_test_angles=72,
    test_block_size=5,
    blocks_in_context=None
):
    """
    Create 2D heatmap of prediction error as a function of:
    - x-axis: test_angle - context_mean (local/relative effect)
    - y-axis: context_mean (global/prior effect)
    
    Args:
        model: The trained transformer model
        dataset: Dataset for generating contexts
        device: Torch device
        num_eval_contexts: Number of contexts to evaluate
        num_test_angles: Number of test angles per context
        test_block_size: Number of stimuli in test block
        blocks_in_context: Number of blocks to use (None = use dataset default)
    
    Returns:
        Dictionary containing data for visualization
    """
    test_angles = np.linspace(0, 2*np.pi, num_test_angles, endpoint=False)
    
    print(f"Evaluating prediction error on {num_eval_contexts} contexts...")
    print(f"Testing {num_test_angles} angles per context...")
    print(f"Total evaluations: {num_eval_contexts * num_test_angles}")
    
    # Storage for results
    all_angle_diffs = []
    all_context_means = []
    all_errors = []
    
    # Generate contexts and evaluate
    for ctx_idx in tqdm(range(num_eval_contexts), desc="Contexts"):
        # Generate a single context
        batch_data = dataset.generate_batch(
            batch_size=1,
            num_blocks=blocks_in_context if blocks_in_context != 0 else 1,
        )
        context_stimuli = batch_data['stimuli'][0].to(device)  # [seq_len, 2]
        is_break = batch_data['is_break'][0]
        
        # Estimate context mean
        context_mean = estimate_context_mean(context_stimuli, is_break).item()
        
        # Wrap context_mean to [0, 2π] for proper visualization
        context_mean = (context_mean + 2*np.pi) % (2*np.pi)
        
        # Test at different angles
        for test_angle in tqdm(test_angles, desc='Test angles', leave=False):
            # Generate test block
            test_block = generate_test_block(
                test_angle,
                test_block_size,
                dataset.kappa_stim
            ).to(device)
            
            # Get prediction error
            error = get_prediction_error(model, context_stimuli, test_block, device)
            
            # Compute angular difference from context mean
            angle_diff = test_angle - context_mean
            # Wrap to [-pi, pi]
            angle_diff = np.arctan2(np.sin(angle_diff), np.cos(angle_diff))
            
            all_angle_diffs.append(angle_diff)
            all_context_means.append(context_mean)
            all_errors.append(error)
    
    # Convert to arrays
    all_angle_diffs = np.array(all_angle_diffs)
    all_context_means = np.array(all_context_means)
    all_errors = np.array(all_errors)
    
    return {
        'angle_diffs': all_angle_diffs,
        'context_means': all_context_means,
        'errors': all_errors
    }


def plot_2d_error_heatmap(results_dict, save_path, n_bins_x=36, n_bins_y=36):
    """
    Create 2D heatmap plot for prediction error.
    
    Args:
        results_dict: Dictionary from create_2d_error_heatmap
        save_path: Path to save the figure
        n_bins_x: Number of bins for test_angle - context_mean axis
        n_bins_y: Number of bins for context_mean axis
    """
    all_angle_diffs = results_dict['angle_diffs']
    all_context_means = results_dict['context_means']
    all_errors = results_dict['errors']
    
    # Create bins
    bins_x = np.linspace(-np.pi, np.pi, n_bins_x + 1)
    bins_y = np.linspace(0, 2*np.pi, n_bins_y + 1)
    
    print("\nCreating 2D error heatmap...")

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create 2D histogram
    H, xedges, yedges = np.histogram2d(
        all_angle_diffs,
        all_context_means,
        bins=[bins_x, bins_y],
        weights=all_errors
    )
    
    # Count samples per bin
    counts, _, _ = np.histogram2d(
        all_angle_diffs,
        all_context_means,
        bins=[bins_x, bins_y]
    )
    
    # Average error per bin
    H_mean = np.divide(H, counts, where=counts > 0, out=np.full_like(H, np.nan))

    # Plot heatmap with diverging colormap centered at 0
    vmax = np.nanmax(np.abs(H_mean))
    im = ax.imshow(
        H_mean.T, 
        origin='lower', 
        aspect='auto',
        extent=[-np.pi, np.pi, 0, 2*np.pi],
        cmap='RdBu_r',  # Diverging colormap: red=positive, blue=negative
        interpolation='nearest',
        vmin=-vmax,
        vmax=vmax
    )
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, label='Signed prediction error (rad)')
    
    # Labels and title
    ax.set_xlabel('Test angle - Context mean (rad)', fontsize=12)
    ax.set_ylabel('Context mean (rad)', fontsize=12)
    ax.set_title('Prediction Error: (Predicted - True)\nRed = overestimate, Blue = underestimate', 
                 fontsize=13)
    
    # Add lines at cardinal directions on y-axis
    for cardinal in [0, np.pi/2, np.pi, 3*np.pi/2]:
        ax.axhline(cardinal, color='black', linestyle='--', alpha=0.3, linewidth=0.8)
    
    # Add zero line on x-axis
    ax.axvline(0, color='black', linestyle='--', alpha=0.3, linewidth=0.8)
    
    # Set y-axis ticks at cardinal directions
    ax.set_yticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi])
    ax.set_yticklabels(['0', 'π/2', 'π', '3π/2', '2π'])
    
    # Set x-axis ticks
    ax.set_xticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
    ax.set_xticklabels(['-π', '-π/2', '0', 'π/2', 'π'])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"2D error heatmap saved to {save_path}")
    
    # Print summary statistics
    print(f"\nSummary statistics:")
    print(f"Mean signed error: {all_errors.mean():.4f} rad")
    print(f"Std signed error: {all_errors.std():.4f} rad")
    print(f"Mean absolute error: {np.abs(all_errors).mean():.4f} rad")
    
    return fig


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python script.py <path_to_checkpoint_dir>")
        sys.exit(1)
    
    checkpoint_dir = sys.argv[1]
    if len(sys.argv) == 3:
        num_blocks = int(sys.argv[2])
        save_path = Path(checkpoint_dir) / f'prediction_error_{num_blocks}blocks_2d_heatmap.png'
    else:
        num_blocks = None
        save_path = Path(checkpoint_dir) / 'prediction_error_2d_heatmap.png'
    
    
    # Load config from save path
    with open(os.path.join(checkpoint_dir, 'config.yaml'), 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup device
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataset (for generating contexts)
    dataset = HierarchicalVonMisesDataset(
        kappa_prior=config['kappa_prior'],
        kappa_stim=config['kappa_stim'],
        n_min=config['n_min'] if num_blocks != 0 else 1,
        n_max=config['n_max'] if num_blocks != 0 else 1,
        n_blocks_per_context=config['n_blocks_per_context'] - 1,  # Leave room for test block
        prior_type=config['prior_type'],
        device=device
    )
    
    print(f"Dataset prior type: {config['prior_type']}")
    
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
    
    model.load_state_dict(
        torch.load(os.path.join(checkpoint_dir, 'model.pt'), map_location=device)
    )
    model.eval()
    
    print("Model loaded successfully")
    
    # Run analysis
    results = create_2d_error_heatmap(
        model=model,
        dataset=dataset,
        device=device,
        num_eval_contexts=200,
        num_test_angles=72,  # Every 5 degrees
        test_block_size=5,
        blocks_in_context=num_blocks  # Use dataset default
    )
    
    # Create and save plot
    fig = plot_2d_error_heatmap(
        results_dict=results,
        save_path=save_path,
        n_bins_x=36,  # 10 degree bins
        n_bins_y=36   # 10 degree bins
    )
    
    print("\nAnalysis complete!")
