# scripts/path_patch_analysis.py

import sys
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

from multiitem.model import WorkingMemoryModel
from multiitem.task import generate_wm_batch, vocab, colour_values

# Load model
save_dir = Path(sys.argv[1])
with open(save_dir / 'config.yaml', 'r') as f:
    config = yaml.safe_load(f)

device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')

# Sanity check
if config['num_heads'] > 1:
    raise ValueError(f"This script requires num_heads=1, but got {config['num_heads']}")

model = WorkingMemoryModel(
    vocab_size=len(vocab),
    output_size=len(colour_values),
    embed_dim=config['embed_dim'],
    num_heads=config['num_heads'],
    num_layers=config['num_layers'],
    max_seq_len=config['max_seq_len']
).to(device)

model.load_state_dict(torch.load(save_dir / 'model.pt', map_location=device))
model.eval()


def generate_paired_trials(set_size, batch_size=1):
    """
    Generate paired trials where only the cued location differs.
    
    Returns:
        x_orig: batch with cue at position i
        x_new: same items, but cue at position j (j != i)
        target_color_orig: correct color index for orig
        target_color_new: correct color index for new
    """
    batch_data = generate_wm_batch(set_size=set_size, batch_size=batch_size)
    
    # Generate new cue position (different from original)
    orig_cued_idx = batch_data["cued_indexes"][0]
    new_cued_idx = (orig_cued_idx + 1) % set_size  # Simple: just shift by 1
    
    # Build new sequence with different cue
    tokens_orig = batch_data["batch"][0]
    tokens_new = tokens_orig.copy()
    
    # Replace the cue token (at position -1)
    new_cue_location = batch_data["all_locations"][0][new_cued_idx]
    tokens_new[-1] = vocab.index(new_cue_location)
    
    # Get target colors
    target_color_orig = batch_data["all_colours"][0][orig_cued_idx]
    target_color_new = batch_data["all_colours"][0][new_cued_idx]
    
    return {
        'x_orig': torch.tensor([tokens_orig]).to(device),
        'x_new': torch.tensor([tokens_new]).to(device),
        'target_color_orig': colour_values.index(target_color_orig),
        'target_color_new': colour_values.index(target_color_new),
        'orig_cued_idx': orig_cued_idx,
        'new_cued_idx': new_cued_idx,
        'batch_str_orig': batch_data["batch_strs"][0],
        'batch_str_new': ''.join([vocab[t] for t in tokens_new]),
    }


def path_patch_dimension(model, x_orig, x_new, layer_idx, head_idx, dim_idx):
    """
    Patch a single dimension at a specific layer and measure effect.
    
    Returns:
        Logits after patching that dimension
    """
    # Extract activations from both inputs
    with torch.no_grad():
        output_orig = model(x_orig)
        output_new = model(x_new)
        
        activations_orig = output_orig.head_outputs
        activations_new = output_new.head_outputs
    
    # Build intervention: patch only dim_idx
    b, n_h, s, h_d = activations_orig[layer_idx].shape
    replacement = torch.full((b, s, h_d), torch.nan, device=device)
    replacement[:, :, dim_idx] = activations_new[layer_idx][:, head_idx, :, dim_idx]
    
    interventions = {
        layer_idx: {head_idx: replacement}
    }
    
    # Run patched forward pass
    with torch.no_grad():
        output_patched = model(x_orig, layer_interventions=interventions)
    
    return output_patched.logits


def compute_effect(logits_orig, logits_patched, target_color_new):
    """
    Measure change in probability for the NEW target color.
    
    Positive values mean patching increased P(new_target), suggesting
    this dimension carries information about the cue position.
    """
    probs_orig = torch.softmax(logits_orig[:, -1, :], dim=-1)
    probs_patched = torch.softmax(logits_patched[:, -1, :], dim=-1)
    
    delta_prob = (probs_patched[:, target_color_new] - 
                  probs_orig[:, target_color_new])
    
    return delta_prob.item()


# Run path patching analysis
set_size = 3
num_trials = 1
num_layers = config['num_layers']
head_dim = config['embed_dim'] // config['num_heads']

print(f"Running path patching analysis:")
print(f"  Set size: {set_size}")
print(f"  Trials: {num_trials}")
print(f"  Layers: {num_layers}")
print(f"  Head dim: {head_dim}")
print()

# Results: [layer, dimension]
results = np.zeros((num_layers, head_dim))

for trial_idx in tqdm(range(num_trials), desc="Trials"):
    trial_data = generate_paired_trials(set_size=set_size)
    
    x_orig = trial_data['x_orig']
    x_new = trial_data['x_new']
    target_new = trial_data['target_color_new']
    
    # Get baseline
    with torch.no_grad():
        output_orig = model(x_orig)
        logits_orig = output_orig.logits
    
    # Test each dimension at each layer
    for layer_idx in range(num_layers):
        for dim_idx in range(head_dim):
            logits_patched = path_patch_dimension(
                model, x_orig, x_new, 
                layer_idx, head_idx=0, dim_idx=dim_idx
            )
            
            effect = compute_effect(logits_orig, logits_patched, target_new)
            results[layer_idx, dim_idx] += effect

# Average across trials
results /= num_trials

# Save results
np.save(save_dir / 'path_patch_results.npy', results)

# Visualize
fig, axes = plt.subplots(1, num_layers, figsize=(6 * num_layers, 8))
if num_layers == 1:
    axes = [axes]

vmax = np.abs(results).max()

for layer_idx in range(num_layers):
    ax = axes[layer_idx]
    
    # Plot as vertical bar (each dimension is a row)
    im = ax.imshow(
        results[layer_idx:layer_idx+1, :].T,  # Transpose to make vertical
        cmap='RdBu_r',
        aspect='auto',
        vmin=-vmax,
        vmax=vmax
    )
    
    ax.set_xlabel('Layer', fontsize=12)
    ax.set_ylabel('Dimension', fontsize=12)
    ax.set_title(f'Layer {layer_idx}\nPath Patching Effects', fontsize=14)
    ax.set_xticks([0])
    ax.set_xticklabels([layer_idx])
    
    # Add colorbar
    plt.colorbar(im, ax=ax, label='ΔP(new target color)')

plt.suptitle(
    f'Path Patching: Cue Position Change\n'
    f'(n={num_trials} trials, set_size={set_size})',
    fontsize=16
)
plt.tight_layout()
plt.savefig(save_dir / 'path_patch_dimensions.png', dpi=150, bbox_inches='tight')
print(f"\nSaved results to {save_dir / 'path_patch_dimensions.png'}")

# Print top dimensions per layer
print("\nTop 5 dimensions per layer:")
for layer_idx in range(num_layers):
    top_dims = np.argsort(np.abs(results[layer_idx]))[-5:][::-1]
    print(f"\nLayer {layer_idx}:")
    for dim in top_dims:
        print(f"  Dim {dim:3d}: {results[layer_idx, dim]:+.4f}")