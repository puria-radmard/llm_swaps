import os, sys
import yaml
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm

from efficient_coding.data import HierarchicalVonMisesDataset
from efficient_coding.model import ContinuousTransformer
from torch.func import jacfwd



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


def compute_embedding_sensitivity_at_angle(model, context_stimuli, test_angle, device):
    
    def get_embedding_at_layer(theta_val, layer_idx):
        """Helper function that returns embedding for a given theta and layer."""
        x, y = torch.cos(theta_val), torch.sin(theta_val)
        test_stimulus = torch.stack([x, y], dim=-1).squeeze(0)
        
        break_signal = torch.zeros(1, 2, device=device)
        full_seq = torch.cat([context_stimuli, break_signal, test_stimulus.unsqueeze(0)], dim=0).unsqueeze(0)
        
        output = model(full_seq, return_intermediates=True, retain_gradients=True)
        test_pos = -1
        x_test = output.embeddings[layer_idx][0, test_pos, :]  # [embed_dim]
        return x_test
    
    theta = torch.tensor([test_angle], device=device, dtype=torch.float32)
    sensitivities = []
    num_layers = len(model.blocks) + 1  # +1 for input embeddings
    
    for layer_idx in range(num_layers):
        # Create a partial function for this specific layer
        layer_func = lambda t: get_embedding_at_layer(t, layer_idx)
        
        # Compute Jacobian: shape will be [embed_dim, 1] since theta is 1D
        jacobian = jacfwd(layer_func)(theta)  # [embed_dim, 1]
        
        # Compute sensitivity as sum of squared gradients
        sensitivity = (jacobian ** 2).sum().item()
        sensitivities.append(sensitivity)
    
    return sensitivities


def compute_attention_sensitivity_at_angle(model, context_stimuli, test_angle, device):
    
    def get_attention_at_layer(theta_val, layer_idx):
        """Helper function that returns attention weights for a given theta and layer."""
        x, y = torch.cos(theta_val), torch.sin(theta_val)
        test_stimulus = torch.stack([x, y], dim=-1).squeeze(0)
        
        break_signal = torch.zeros(1, 2, device=device)
        full_seq = torch.cat([context_stimuli, break_signal, test_stimulus.unsqueeze(0)], dim=0).unsqueeze(0)
        
        output = model(full_seq, return_intermediates=True, retain_gradients=True)
        test_pos = -1
        attn_weights = output.attn_weights[layer_idx]
        assert attn_weights.shape[1] == 1, "Only one head allowed for now!"
        a_test = attn_weights[0, 0, test_pos, :]  # [sequence_length]
        return a_test
    
    theta = torch.tensor([test_angle], device=device, dtype=torch.float32)
    sensitivities = []
    num_layers = len(model.blocks)  # +1 for input embeddings
    
    for layer_idx in range(num_layers):
        # Create a partial function for this specific layer
        layer_func = lambda t: get_attention_at_layer(t, layer_idx)
        
        # Compute Jacobian: shape will be [sequence_length, 1]
        jacobian = jacfwd(layer_func)(theta)  # [seq_len, 1]
        
        # Compute sensitivity as sum of squared gradients
        sensitivity = (jacobian ** 2).sum().item()
        sensitivities.append(sensitivity)
    
    return sensitivities


def compute_mlp_hidden_sensitivity_at_angle(model, context_stimuli, test_angle, device):
    
    def get_mlp_hidden_at_layer(theta_val, layer_idx):
        """Helper function that returns mlp hidden activations for a given theta and layer."""
        x, y = torch.cos(theta_val), torch.sin(theta_val)
        test_stimulus = torch.stack([x, y], dim=-1).squeeze(0)
        
        break_signal = torch.zeros(1, 2, device=device)
        full_seq = torch.cat([context_stimuli, break_signal, test_stimulus.unsqueeze(0)], dim=0).unsqueeze(0)
        
        output = model(full_seq, return_intermediates=True, retain_gradients=True)
        test_pos = -1
        mlp_hidden = output.mlp_hiddens[layer_idx]
        h_test = mlp_hidden[0, test_pos, :]  # [mlp_dim]
        return h_test
    
    theta = torch.tensor([test_angle], device=device, dtype=torch.float32)
    sensitivities = []
    num_layers = len(model.blocks)  # +1 for input embeddings
    
    for layer_idx in range(num_layers):
        # Create a partial function for this specific layer
        layer_func = lambda t: get_mlp_hidden_at_layer(t, layer_idx)
        
        # Compute Jacobian: shape will be [sequence_length, 1]
        jacobian = jacfwd(layer_func)(theta)  # [seq_len, 1]
        
        # Compute sensitivity as sum of squared gradients
        sensitivity = (jacobian ** 2).sum().item()
        sensitivities.append(sensitivity)
    
    return sensitivities


if __name__ == '__main__':
    
    if len(sys.argv) < 2:
        print("Usage: python test_gradient_sensitivity.py <path_to_checkpoint_dir>")
        sys.exit(1)
    
    checkpoint_dir = sys.argv[1]
    mode = sys.argv[2]

    save_path = Path(checkpoint_dir) / f'gradient_{mode.lower()}_sensitivity_analysis.png'
    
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
        prior_type=config['prior_type'],
        device=device
    )

    assert config['prior_type'] == 'uniform', "Use efficient_coding/eval_sensitivity_cardinal.py instead!"
    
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
    num_test_angles = 90 # 360  # One per degree
    
    test_angles = np.linspace(0, 2*np.pi, num_test_angles, endpoint=False)
    
    if mode == 'EMBEDDING':
        num_layers = len(model.blocks) + 1  # +1 for input embeddings
    elif mode in ['ATTENTION', 'MLP']:
        num_layers = len(model.blocks)
    
    
    print(f"Evaluating gradient sensitivity on {num_eval_contexts} contexts...")
    print(f"Computing gradients for {num_test_angles} angles per context...")
    print(f"Total forward passes: {num_eval_contexts * num_test_angles}")


    # Create subplots for each layer
    fig, axes = plt.subplots(1, num_layers, figsize=(15, 5))
    axes = axes.flatten() if num_layers > 1 else [axes]
    

    for num_blocks_removed in range(dataset.n_blocks_per_context):

        # Storage for results
        # We'll store sensitivity as a function of (test_angle - context_mean) for each layer
        all_angle_diffs = [[] for _ in range(num_layers)]
        all_sensitivities = [[] for _ in range(num_layers)]

        blocks_in_context = dataset.n_blocks_per_context - num_blocks_removed

        # Generate contexts and evaluate
        for ctx_idx in tqdm(range(num_eval_contexts), desc="Contexts"):
            # Generate a single context
            batch_data = dataset.generate_batch(batch_size=1, num_blocks=blocks_in_context)
            context_stimuli = batch_data['stimuli'][0].to(device)  # [seq_len, 2]
            is_break = batch_data['is_break'][0]
            
            # Estimate context mean
            context_mean = estimate_context_mean(context_stimuli, is_break).item()
            
            # Test at different angles
            for test_angle in tqdm(test_angles, desc = 'test angles'):

                # Compute sensitivity at each layer
                SENS_FUNC = compute_embedding_sensitivity_at_angle if mode == 'EMBEDDING' else compute_attention_sensitivity_at_angle if mode == 'ATTENTION' else compute_mlp_hidden_sensitivity_at_angle if mode == 'MLP' else None
                sensitivities = SENS_FUNC(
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
                    all_sensitivities[layer_idx].append(sensitivities[layer_idx])
                        
        # Convert to arrays
        for layer_idx in range(num_layers):
            all_angle_diffs[layer_idx] = np.array(all_angle_diffs[layer_idx])
            all_sensitivities[layer_idx] = np.array(all_sensitivities[layer_idx])
        
        print("\nProcessing results and creating plots...")
        
        # Bin by angle difference for plotting
        n_bins = 88  # 5 degree bins
        bins = np.linspace(-np.pi, np.pi, n_bins + 1)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        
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
            
            # Get color from magma colormap based on num_blocks_removed
            cmap = plt.get_cmap('magma')
            color = cmap(num_blocks_removed / (dataset.n_blocks_per_context - 1) if dataset.n_blocks_per_context > 1 else 0)

            # Plot
            ax.errorbar(
                bin_centers,
                binned_sens_mean,
                yerr=binned_sens_sem,
                fmt='o-',
                capsize=3,
                markersize=3,
                label=blocks_in_context,
                color=color
            )
            ax.set_xlabel('Test angle - Context mean (radians)')
            if num_blocks_removed == 0:
                ax.set_ylabel('Sensitivity ||∂h/∂θ||²')
            
            if mode == 'EMBEDDING':
                if layer_idx == 0:
                    ax.set_title(f'Layer {layer_idx} (Input embeddings)')
                else:
                    ax.set_title(f'Layer {layer_idx}')
            elif mode == 'ATTENTION':
                ax.set_title(f'Layer {layer_idx + 1}')
            
            ax.grid(True, alpha=0.3)
        
        # Hide extra subplots
        for idx in range(num_layers, len(axes)):
            axes[idx].axis('off')
        
        axes[-1].legend(title = 'number of blocks in context', loc='center left', bbox_to_anchor=(1, 0.5))
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nPlot saved to {save_path}")
