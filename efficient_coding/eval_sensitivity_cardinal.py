import os, sys
import yaml
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm

from efficient_coding.data import HierarchicalVonMisesDataset
from efficient_coding.model import ContinuousTransformer
from efficient_coding.eval_sensitivity import (
    estimate_context_mean,
    compute_embedding_sensitivity_at_angle,
    compute_attention_sensitivity_at_angle,
    compute_mlp_hidden_sensitivity_at_angle
)


def create_2d_sensitivity_heatmap(
    model, 
    dataset, 
    device, 
    mode,
    num_eval_contexts=20,
    num_test_angles=90,
    blocks_in_context=None
):
    """
    Create 2D heatmap of sensitivity as a function of:
    - x-axis: test_angle - context_mean (local/relative effect)
    - y-axis: context_mean (global/prior effect)
    
    Args:
        model: The trained transformer model
        dataset: Dataset for generating contexts
        device: Torch device
        mode: 'EMBEDDING', 'ATTENTION', or 'MLP'
        num_eval_contexts: Number of contexts to evaluate
        num_test_angles: Number of test angles per context
        blocks_in_context: Number of blocks to use (None = use dataset default)
    
    Returns:
        Dictionary containing binned data for each layer
    """
    test_angles = np.linspace(0, 2*np.pi, num_test_angles, endpoint=False)
    
    if mode == 'EMBEDDING':
        num_layers = len(model.blocks) + 1  # +1 for input embeddings
        sens_func = compute_embedding_sensitivity_at_angle
    elif mode == 'ATTENTION':
        num_layers = len(model.blocks)
        sens_func = compute_attention_sensitivity_at_angle
    elif mode == 'MLP':
        num_layers = len(model.blocks)
        sens_func = compute_mlp_hidden_sensitivity_at_angle
    else:
        raise ValueError(f"Unknown mode: {mode}")
    
    print(f"Evaluating gradient sensitivity on {num_eval_contexts} contexts...")
    print(f"Computing gradients for {num_test_angles} angles per context...")
    print(f"Total forward passes: {num_eval_contexts * num_test_angles}")
    
    # Storage for results - now including context means
    all_angle_diffs = [[] for _ in range(num_layers)]
    all_context_means = [[] for _ in range(num_layers)]
    all_sensitivities = [[] for _ in range(num_layers)]
    
    # Generate contexts and evaluate
    for ctx_idx in tqdm(range(num_eval_contexts), desc="Contexts"):
        # Generate a single context
        batch_data = dataset.generate_batch(
            batch_size=1, 
            num_blocks=blocks_in_context
        )
        context_stimuli = batch_data['stimuli'][0].to(device)  # [seq_len, 2]
        is_break = batch_data['is_break'][0]
        
        # Estimate context mean
        context_mean = estimate_context_mean(context_stimuli, is_break).item()

        context_mean = (context_mean + 2*np.pi) % (2*np.pi)
        
        # Test at different angles
        for test_angle in tqdm(test_angles, desc='Test angles', leave=False):
            # Compute sensitivity at each layer
            sensitivities = sens_func(
                model,
                context_stimuli,
                test_angle,
                device,
            )
            
            # Compute angular difference from context mean
            angle_diff = test_angle - context_mean
            
            # Wrap to [-pi, pi]
            angle_diff = np.arctan2(np.sin(angle_diff), np.cos(angle_diff))
            
            # Store results for each layer
            for layer_idx in range(num_layers):
                all_angle_diffs[layer_idx].append(angle_diff)
                all_context_means[layer_idx].append(context_mean)
                all_sensitivities[layer_idx].append(sensitivities[layer_idx])
    
    # Convert to arrays
    for layer_idx in range(num_layers):
        all_angle_diffs[layer_idx] = np.array(all_angle_diffs[layer_idx])
        all_context_means[layer_idx] = np.array(all_context_means[layer_idx])
        all_sensitivities[layer_idx] = np.array(all_sensitivities[layer_idx])
    
    return {
        'angle_diffs': all_angle_diffs,
        'context_means': all_context_means,
        'sensitivities': all_sensitivities,
        'num_layers': num_layers
    }


def plot_2d_heatmaps(results_dict, mode, save_path, n_bins_x=36, n_bins_y=36):
    """
    Create 2D heatmap plots for each layer.
    
    Args:
        results_dict: Dictionary from create_2d_sensitivity_heatmap
        mode: 'EMBEDDING', 'ATTENTION', or 'MLP'
        save_path: Path to save the figure
        n_bins_x: Number of bins for test_angle - context_mean axis
        n_bins_y: Number of bins for context_mean axis
    """
    num_layers = results_dict['num_layers']
    all_angle_diffs = results_dict['angle_diffs']
    all_context_means = results_dict['context_means']
    all_sensitivities = results_dict['sensitivities']
    
    # Create bins
    bins_x = np.linspace(-np.pi, np.pi, n_bins_x + 1)
    bins_y = np.linspace(0, 2*np.pi, n_bins_y + 1)
    bin_centers_x = (bins_x[:-1] + bins_x[1:]) / 2
    bin_centers_y = (bins_y[:-1] + bins_y[1:]) / 2
    
    print("\nCreating 2D heatmap visualizations...")
    
    # Create subplots
    ncols = min(4, num_layers)
    nrows = (num_layers + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 4*nrows))
    axes = np.array(axes).flatten() if num_layers > 1 else [axes]
    
    for layer_idx in range(num_layers):
        ax = axes[layer_idx]
        
        # Create 2D histogram
        H, xedges, yedges = np.histogram2d(
            all_angle_diffs[layer_idx],
            all_context_means[layer_idx],
            bins=[bins_x, bins_y],
            weights=all_sensitivities[layer_idx]
        )
        
        # Count samples per bin
        counts, _, _ = np.histogram2d(
            all_angle_diffs[layer_idx],
            all_context_means[layer_idx],
            bins=[bins_x, bins_y]
        )
        
        # Average sensitivity per bin
        H_mean = np.divide(H, counts, where=counts > 0, out=np.full_like(H, np.nan))
        
        # Plot heatmap
        im = ax.imshow(
            H_mean.T, 
            origin='lower', 
            aspect='auto',
            extent=[-np.pi, np.pi, 0, 2*np.pi],
            cmap='viridis',
            interpolation='nearest'
        )
        
        # Add colorbar
        plt.colorbar(im, ax=ax, label='Sensitivity')
        
        # Labels and title
        ax.set_xlabel('Test angle - Context mean (rad)')
        ax.set_ylabel('Context mean (rad)')
        
        if mode == 'EMBEDDING':
            if layer_idx == 0:
                ax.set_title(f'Layer {layer_idx} (Input)')
            else:
                ax.set_title(f'Layer {layer_idx}')
        elif mode in ['ATTENTION', 'MLP']:
            ax.set_title(f'Layer {layer_idx + 1}')
        
        # Add lines at cardinal directions on y-axis
        for cardinal in [0, np.pi/2, np.pi, 3*np.pi/2]:
            ax.axhline(cardinal, color='white', linestyle='--', alpha=0.3, linewidth=0.5)
        
        # Add zero line on x-axis
        ax.axvline(0, color='white', linestyle='--', alpha=0.3, linewidth=0.5)
        
        # Set y-axis ticks at cardinal directions
        ax.set_yticks([0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi])
        ax.set_yticklabels(['0', 'π/2', 'π', '3π/2', '2π'])
        
        # Set x-axis ticks
        ax.set_xticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
        ax.set_xticklabels(['-π', '-π/2', '0', 'π/2', 'π'])
    
    # Hide extra subplots
    for idx in range(num_layers, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"2D heatmap saved to {save_path}")
    
    return fig


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python script.py <path_to_checkpoint_dir> <mode>")
        print("Mode: EMBEDDING, ATTENTION, or MLP")
        sys.exit(1)
    
    checkpoint_dir = sys.argv[1]
    mode = sys.argv[2].upper()
    
    if mode not in ['EMBEDDING', 'ATTENTION', 'MLP']:
        print(f"Invalid mode: {mode}. Must be EMBEDDING, ATTENTION, or MLP")
        sys.exit(1)
    
    save_path = Path(checkpoint_dir) / f'gradient_{mode.lower()}_sensitivity_2d_heatmap.png'
    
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
        n_min=config['n_min'],
        n_max=config['n_max'],
        n_blocks_per_context=config['n_blocks_per_context'],
        prior_type='uniform',   # For testing!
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
    
    # Run analysis - focus on one context length (use default or full context)
    results = create_2d_sensitivity_heatmap(
        model=model,
        dataset=dataset,
        device=device,
        mode=mode,
        num_eval_contexts=200,  # Increase for smoother heatmaps
        num_test_angles=90,
        blocks_in_context=None  # Use dataset default
    )
    
    # Create and save plots
    fig = plot_2d_heatmaps(
        results_dict=results,
        mode=mode,
        save_path=save_path,
        n_bins_x=36,  # 10 degree bins on x-axis
        n_bins_y=36   # 10 degree bins on y-axis
    )
    
    print("\nAnalysis complete!")