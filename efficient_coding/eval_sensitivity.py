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


def compute_embedding_sensitivity_at_angle(model, context_stimuli, test_angle, device, embed_dim):
    
    theta = torch.tensor([test_angle], requires_grad=True, device=device, dtype=torch.float32)
    x, y = torch.cos(theta), torch.sin(theta)
    test_stimulus = torch.stack([x, y], dim=-1).squeeze(0)

    break_signal = torch.zeros(1, 2, device=device)
    full_seq = torch.cat([context_stimuli, break_signal, test_stimulus.unsqueeze(0)], dim=0).unsqueeze(0)

    output = model(full_seq, return_intermediates=True, retain_gradients=True)
    test_pos = -1
    sensitivities = []
    num_layers = len(output.embeddings)

    for layer_idx, embedding in enumerate(output.embeddings):
        h_test = embedding[0, test_pos, :]  # [embed_dim]

        grads = []
        for i in range(embed_dim):
            retain = layer_idx < num_layers - 1 or i < embed_dim - 1
            grad_i = torch.autograd.grad(
                outputs=h_test[i],
                inputs=theta,
                retain_graph=retain,
                create_graph=False
            )[0]
            grads.append(grad_i.item())

        grads = torch.tensor(grads)
        sensitivity = (grads ** 2).sum().item()
        sensitivities.append(sensitivity)

    return sensitivities


def compute_attention_sensitivity_at_angle(model, context_stimuli, test_angle, device, embed_dim):
    
    theta = torch.tensor([test_angle], requires_grad=True, device=device, dtype=torch.float32)
    x, y = torch.cos(theta), torch.sin(theta)
    test_stimulus = torch.stack([x, y], dim=-1).squeeze(0)

    break_signal = torch.zeros(1, 2, device=device)
    full_seq = torch.cat([context_stimuli, break_signal, test_stimulus.unsqueeze(0)], dim=0).unsqueeze(0)

    output = model(full_seq, return_intermediates=True, retain_gradients=True)
    test_pos = -1
    sensitivities = []
    num_layers = len(output.attn_weights)

    for layer_idx, attn_weights in enumerate(output.attn_weights):
        
        assert attn_weights.shape[1] == 1, "compute_attention_sensitivity_at_angle only works for one head right now!"
        a_test = attn_weights[0, 0, test_pos, :]  # [sequence length]
        sequence_length = attn_weights.shape[2]

        grads = []
        for i in range(sequence_length):
            retain = layer_idx < num_layers or i < sequence_length - 1
            grad_i = torch.autograd.grad(
                outputs=a_test[i],
                inputs=theta,
                retain_graph=retain,
                create_graph=False
            )[0]
            grads.append(grad_i.item())
        

        grads = torch.tensor(grads)
        sensitivity = (grads ** 2).sum().item()
        sensitivities.append(sensitivity)

    return sensitivities



if __name__ == '__main__':
    
    if len(sys.argv) < 2:
        print("Usage: python test_gradient_sensitivity.py <path_to_checkpoint_dir>")
        sys.exit(1)
    
    checkpoint_dir = sys.argv[1]
    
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
    num_eval_contexts = 10 # 100
    num_test_angles = 10 # 90 # 360  # One per degree
    
    test_angles = np.linspace(0, 2*np.pi, num_test_angles, endpoint=False)
    # EMBEDDINGS num_layers = len(model.blocks) + 1  # +1 for input embeddings
    num_layers = len(model.blocks)  # +1 for input embeddings
    
    # Storage for results
    # We'll store sensitivity as a function of (test_angle - context_mean) for each layer
    all_angle_diffs = [[] for _ in range(num_layers)]
    all_sensitivities = [[] for _ in range(num_layers)]
    
    print(f"Evaluating gradient sensitivity on {num_eval_contexts} contexts...")
    print(f"Computing gradients for {num_test_angles} angles per context...")
    print(f"Total forward passes: {num_eval_contexts * num_test_angles}")
    
    # Generate contexts and evaluate
    for ctx_idx in tqdm(range(num_eval_contexts), desc="Contexts"):
        # Generate a single context
        batch_data = dataset.generate_batch(batch_size=1)
        context_stimuli = batch_data['stimuli'][0].to(device)  # [seq_len, 2]
        is_break = batch_data['is_break'][0]
        
        # Estimate context mean
        context_mean = estimate_context_mean(context_stimuli, is_break).item()
        
        # Test at different angles
        for test_angle in tqdm(test_angles, desc = 'test angles'):

            # Compute sensitivity at each layer
            # EMBEDDINGS sensitivities = compute_embedding_sensitivity_at_angle(
            sensitivities = compute_attention_sensitivity_at_angle(
                model,
                context_stimuli,
                test_angle,
                device,
                config['embed_dim']
            )
            
            # Compute angular difference from context mean
            angle_diff = test_angle - context_mean
            
            # Wrap to [-pi, pi]
            angle_diff = np.arctan2(np.sin(angle_diff), np.cos(angle_diff))
            
            # Store results for each layer
            for layer_idx in range(num_layers):
                all_angle_diffs[layer_idx].append(angle_diff)
                all_sensitivities[layer_idx].append(sensitivities[layer_idx])
                    
    # Convert to arrays
    for layer_idx in range(num_layers):
        all_angle_diffs[layer_idx] = np.array(all_angle_diffs[layer_idx])
        all_sensitivities[layer_idx] = np.array(all_sensitivities[layer_idx])
    
    print("\nProcessing results and creating plots...")
    
    # Bin by angle difference for plotting
    n_bins = 72  # 5 degree bins
    bins = np.linspace(-np.pi, np.pi, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    
    # Create subplots for each layer
    n_cols = 3
    n_rows = int(np.ceil(num_layers / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    axes = axes.flatten() if num_layers > 1 else [axes]
    
    for layer_idx in range(num_layers):
        ax = axes[layer_idx]
        
        # Bin sensitivities
        binned_sens_mean = []
        binned_sens_sem = []
        
        for i in range(n_bins):
            mask = (all_angle_diffs[layer_idx] >= bins[i]) & (all_angle_diffs[layer_idx] < bins[i+1])
            if mask.sum() > 0:
                binned_sens_mean.append(all_sensitivities[layer_idx][mask].mean())
                binned_sens_sem.append(all_sensitivities[layer_idx][mask].std() / np.sqrt(mask.sum()))
            else:
                binned_sens_mean.append(np.nan)
                binned_sens_sem.append(np.nan)
        
        binned_sens_mean = np.array(binned_sens_mean)
        binned_sens_sem = np.array(binned_sens_sem)
        
        # Plot
        ax.errorbar(
            bin_centers,
            binned_sens_mean,
            yerr=binned_sens_sem,
            fmt='o-',
            capsize=3,
            markersize=3
        )
        ax.axvline(x=0, color='k', linestyle='--', alpha=0.3, label='Context mean')
        ax.set_xlabel('Test angle - Context mean (radians)')
        ax.set_ylabel('Sensitivity ||∂h/∂θ||²')
        
        # EMBEDDINGS if layer_idx == 0:
        # EMBEDDINGS     ax.set_title(f'Layer {layer_idx} (Input embeddings)')
        # EMBEDDINGS else:
        # EMBEDDINGS     ax.set_title(f'Layer {layer_idx}')
        ax.set_title(f'Layer {layer_idx + 1}')
        
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    
    # Hide extra subplots
    for idx in range(num_layers, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    # EMBEDDINGS save_path = Path(checkpoint_dir) / 'gradient_embedding_sensitivity_analysis.png'
    save_path = Path(checkpoint_dir) / 'gradient_attention_sensitivity_analysis.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to {save_path}")
    plt.close()
    
    # Print summary statistics
    print(f"\nSummary statistics by layer:")
    for layer_idx in range(num_layers):
        mean_sens = all_sensitivities[layer_idx].mean()
        std_sens = all_sensitivities[layer_idx].std()
        
        # Compare sensitivity near vs. far from context mean
        near_mask = np.abs(all_angle_diffs[layer_idx]) < np.pi/4  # Within 45 degrees
        far_mask = np.abs(all_angle_diffs[layer_idx]) > 3*np.pi/4  # More than 135 degrees
        
        if near_mask.sum() > 0 and far_mask.sum() > 0:
            near_sens = all_sensitivities[layer_idx][near_mask].mean()
            far_sens = all_sensitivities[layer_idx][far_mask].mean()
            ratio = near_sens / far_sens if far_sens > 0 else np.nan
            
            layer_name = "Input" if layer_idx == 0 else f"Block {layer_idx}"
            print(f"\nLayer {layer_idx} ({layer_name}):")
            print(f"  Mean sensitivity: {mean_sens:.6f} ± {std_sens:.6f}")
            print(f"  Near context mean (<45°): {near_sens:.6f}")
            print(f"  Far from context mean (>135°): {far_sens:.6f}")
            print(f"  Ratio (near/far): {ratio:.3f}")