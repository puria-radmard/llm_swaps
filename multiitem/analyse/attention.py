import sys
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

from multiitem.model import WorkingMemoryModel, ModelOutput
from multiitem.task import generate_wm_batch, vocab, colour_values

# Load model
save_dir = Path(sys.argv[1])
with open(save_dir / 'config.yaml', 'r') as f:
    config = yaml.safe_load(f)

device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')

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

# Get attention weights from each layer
def get_attention_weights(model, inputs):
    x = model.tok_embeddings(inputs)
    all_attn_weights = []
    
    with torch.no_grad():
        for layer in model.layers:
            attn_out = layer(x, x, return_attention_weights=True)
            x = attn_out.output
            all_attn_weights.append(attn_out.attn_weights)
    
    return all_attn_weights

# Collect trials stratified by cued index
set_size = 8
num_trials = 200
num_layers = config['num_layers']
num_heads = config['num_heads']

# Store attention patterns grouped by cued_index
attn_by_cued_idx = defaultdict(lambda: defaultdict(list))
example_strs = {}

print(f"Collecting {num_trials} trials with set_size={set_size}...")

for trial_idx in range(num_trials):
    batch_data = generate_wm_batch(set_size=set_size, batch_size=1)
    inputs = torch.tensor(batch_data["batch"]).to(device)
    
    cued_idx = batch_data["cued_indexes"][0]
    
    # Store an example string for each cued_index
    if cued_idx not in example_strs:
        example_strs[cued_idx] = batch_data["batch_strs"][0]
    
    with torch.no_grad():
        output: ModelOutput = model(inputs)
    attn_weights = output.attn_weights
    
    for layer_idx, attn in enumerate(attn_weights):
        # attn shape: [1, heads, seq_len, seq_len]
        attn_by_cued_idx[cued_idx][layer_idx].append(attn[0].cpu().numpy())

# Average attention patterns within each group
averaged_attn = {}
for cued_idx in range(set_size):
    averaged_attn[cued_idx] = {}
    for layer_idx in range(num_layers):
        # Stack and average: [num_samples, heads, seq_len, seq_len]
        stacked = np.stack(attn_by_cued_idx[cued_idx][layer_idx], axis=0)
        averaged_attn[cued_idx][layer_idx] = stacked.mean(axis=0)
        print(f"Cued idx {cued_idx}, Layer {layer_idx}: averaged {len(attn_by_cued_idx[cued_idx][layer_idx])} trials")

# Create generic structural token labels
token_labels = []
for i in range(set_size):
    token_labels.extend([f'L{i}', f'C{i}', ','])
token_labels = token_labels[:-1]  # Remove last comma
token_labels.extend([',', '-', 'Cue'])

# Plot: [cued_index × heads] rows × [layers] columns
fig, axes = plt.subplots(set_size * num_heads, num_layers,
                          figsize=(4 * num_layers, 4 * set_size * num_heads))

if num_layers == 1:
    axes = axes.reshape(-1, 1)
if set_size * num_heads == 1:
    axes = axes.reshape(1, -1)

for cued_idx in range(set_size):
    for head_idx in range(num_heads):
        for layer_idx in range(num_layers):
            row_idx = cued_idx * num_heads + head_idx
            ax = axes[row_idx, layer_idx]
            
            attn = averaged_attn[cued_idx][layer_idx][head_idx]  # [seq_len, seq_len]
            
            # Transpose and plot
            im = ax.imshow(attn.T, cmap='viridis', aspect='equal', vmin=0, vmax=1)
            
            # Labels
            ax.set_xticks(range(len(token_labels)))
            ax.set_yticks(range(len(token_labels)))
            ax.set_xticklabels(token_labels, fontsize=7, rotation=90)
            ax.set_yticklabels(token_labels, fontsize=7)
            
            ax.set_xlabel('Query (from)', fontsize=8)
            ax.set_ylabel('Key (to)', fontsize=8)
            
            # Title
            title = f'Cued idx {cued_idx}, Layer {layer_idx}, Head {head_idx}'
            if layer_idx == 0:
                title += f'\nEx: {example_strs[cued_idx]}'
            ax.set_title(title, fontsize=9)
            
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.suptitle(f'Averaged Attention Patterns (set_size={set_size}, n={num_trials})', 
             fontsize=14)
plt.tight_layout()
plt.savefig(save_dir / 'attention_patterns_averaged.png', dpi=150, bbox_inches='tight')
print(f"Saved attention_patterns_averaged.png")