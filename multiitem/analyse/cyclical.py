import sys
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA

from multiitem.model import WorkingMemoryModel, ModelOutput
from multiitem.task import generate_wm_batch, vocab, colour_values, location_slots


save_dir = Path(sys.argv[1])
plot_dim = int(sys.argv[2]) if len(sys.argv) > 2 else 2  # Default to 2D

if plot_dim not in [2, 3]:
    raise ValueError("plot_dim must be 2 or 3")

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

num_layers = config['num_layers'] + 1
set_sizes = config['set_sizes']

fig = plt.figure(figsize=(4 * len(set_sizes) * 2 + 1, 4 * num_layers))
gs = fig.add_gridspec(num_layers, len(set_sizes) * 2 + 1, 
                        width_ratios=[1] * len(set_sizes) + [0.2] + [1] * len(set_sizes))

with torch.no_grad():
    for set_idx, set_size in enumerate(set_sizes):
        
        all_embeddings = [[] for _ in range(num_layers)]
        all_targets = []
        all_locations = []
        
        for _ in range(128):
            batch_data = generate_wm_batch(set_size, config['batch_size'])
            inputs = torch.tensor(batch_data["batch"]).to(device)
            
            output: ModelOutput = model(inputs)
            
            for layer_idx in range(num_layers):
                last_token_emb = output.embeddings[layer_idx][:, -1, :].cpu().numpy()
                all_embeddings[layer_idx].append(last_token_emb)
            
            for b in range(config['batch_size']):
                target_colour = batch_data["all_colours"][b][batch_data["cued_indexes"][b]]
                target_idx = colour_values.index(target_colour)
                all_targets.append(target_idx)
                
                cued_location = batch_data["all_locations"][b][batch_data["cued_indexes"][b]]
                location_idx = location_slots.index(cued_location)
                all_locations.append(location_idx)
        
        all_targets = np.array(all_targets)
        all_locations = np.array(all_locations)
        
        for layer_idx in range(num_layers):
            embeddings_array = np.concatenate(all_embeddings[layer_idx], axis=0)
            
            pca = PCA(n_components=plot_dim)
            embeddings_pca = pca.fit_transform(embeddings_array)
            
            # By color
            avg_embeddings_color = []
            for colour_idx in range(len(colour_values)):
                mask = all_targets == colour_idx
                if mask.sum() > 0:
                    avg_emb = embeddings_pca[mask].mean(axis=0)
                    avg_embeddings_color.append(avg_emb)
                else:
                    avg_embeddings_color.append(np.full(plot_dim, np.nan))
            
            avg_embeddings_color = np.array(avg_embeddings_color)
            
            # Plot colors
            if plot_dim == 2:
                ax = fig.add_subplot(gs[layer_idx, set_idx])
            else:
                ax = fig.add_subplot(gs[layer_idx, set_idx], projection='3d')
            
            cmap_color = plt.cm.hsv
            colors = [cmap_color(i / len(colour_values)) for i in range(len(colour_values))]
            
            if plot_dim == 2:
                ax.scatter(avg_embeddings_color[:, 0], avg_embeddings_color[:, 1], 
                            c=colors, s=100, alpha=0.7)
                
                # Draw lines through colors (looping back)
                valid_mask = ~np.isnan(avg_embeddings_color[:, 0])
                if valid_mask.sum() > 1:
                    valid_points = avg_embeddings_color[valid_mask]
                    # Close the loop
                    loop_points = np.vstack([valid_points, valid_points[0:1]])
                    ax.plot(loop_points[:, 0], loop_points[:, 1], 
                            'k-', alpha=0.3, linewidth=1.5)
                
                for i, colour in enumerate(colour_values):
                    if not np.isnan(avg_embeddings_color[i, 0]):
                        ax.annotate(colour, (avg_embeddings_color[i, 0], avg_embeddings_color[i, 1]), 
                                    fontsize=8, ha='center', va='center')
                
                ax.set_xlabel('PC1')
                ax.set_ylabel('PC2')
            else:
                ax.scatter(avg_embeddings_color[:, 0], avg_embeddings_color[:, 1], 
                            avg_embeddings_color[:, 2], c=colors, s=100, alpha=0.7)
                
                # Draw lines through colors (looping back)
                valid_mask = ~np.isnan(avg_embeddings_color[:, 0])
                if valid_mask.sum() > 1:
                    valid_points = avg_embeddings_color[valid_mask]
                    # Close the loop
                    loop_points = np.vstack([valid_points, valid_points[0:1]])
                    ax.plot(loop_points[:, 0], loop_points[:, 1], loop_points[:, 2],
                            'k-', alpha=0.3, linewidth=1.5)
                
                for i, colour in enumerate(colour_values):
                    if not np.isnan(avg_embeddings_color[i, 0]):
                        ax.text(avg_embeddings_color[i, 0], avg_embeddings_color[i, 1],
                                avg_embeddings_color[i, 2], colour, fontsize=8, 
                                ha='center', va='center')
                
                ax.set_xlabel('PC1')
                ax.set_ylabel('PC2')
                ax.set_zlabel('PC3')
            
            ax.set_title(f'Layer {layer_idx}, Set size {set_size} (Color)')
            ax.grid(True, alpha=0.3)
            
            # By location
            avg_embeddings_location = []
            for location_idx in range(len(location_slots)):
                mask = all_locations == location_idx
                if mask.sum() > 0:
                    avg_emb = embeddings_pca[mask].mean(axis=0)
                    avg_embeddings_location.append(avg_emb)
                else:
                    avg_embeddings_location.append(np.full(plot_dim, np.nan))
            
            avg_embeddings_location = np.array(avg_embeddings_location)
            
            # Plot locations
            if plot_dim == 2:
                ax = fig.add_subplot(gs[layer_idx, set_idx + len(set_sizes) + 1])
            else:
                ax = fig.add_subplot(gs[layer_idx, set_idx + len(set_sizes) + 1], projection='3d')
            
            cmap_location = plt.cm.twilight
            colors_loc = [cmap_location(i / len(location_slots)) for i in range(len(location_slots))]
            
            if plot_dim == 2:
                ax.scatter(avg_embeddings_location[:, 0], avg_embeddings_location[:, 1], 
                            c=colors_loc, s=100, alpha=0.7)
                
                # Draw lines through locations (looping back)
                valid_mask = ~np.isnan(avg_embeddings_location[:, 0])
                if valid_mask.sum() > 1:
                    valid_points = avg_embeddings_location[valid_mask]
                    # Close the loop
                    loop_points = np.vstack([valid_points, valid_points[0:1]])
                    ax.plot(loop_points[:, 0], loop_points[:, 1], 
                            'k-', alpha=0.3, linewidth=1.5)
                
                for i, location in enumerate(location_slots):
                    if not np.isnan(avg_embeddings_location[i, 0]):
                        ax.annotate(location, (avg_embeddings_location[i, 0], avg_embeddings_location[i, 1]), 
                                    fontsize=8, ha='center', va='center')
                
                ax.set_xlabel('PC1')
                ax.set_ylabel('PC2')
            else:
                ax.scatter(avg_embeddings_location[:, 0], avg_embeddings_location[:, 1],
                            avg_embeddings_location[:, 2], c=colors_loc, s=100, alpha=0.7)
                
                # Draw lines through locations (looping back)
                valid_mask = ~np.isnan(avg_embeddings_location[:, 0])
                if valid_mask.sum() > 1:
                    valid_points = avg_embeddings_location[valid_mask]
                    # Close the loop
                    loop_points = np.vstack([valid_points, valid_points[0:1]])
                    ax.plot(loop_points[:, 0], loop_points[:, 1], loop_points[:, 2],
                            'k-', alpha=0.3, linewidth=1.5)
                
                for i, location in enumerate(location_slots):
                    if not np.isnan(avg_embeddings_location[i, 0]):
                        ax.text(avg_embeddings_location[i, 0], avg_embeddings_location[i, 1],
                                avg_embeddings_location[i, 2], location, fontsize=8,
                                ha='center', va='center')
                
                ax.set_xlabel('PC1')
                ax.set_ylabel('PC2')
                ax.set_zlabel('PC3')
            
            ax.set_title(f'Layer {layer_idx}, Set size {set_size} (Location)')
            ax.grid(True, alpha=0.3)

plt.tight_layout()
output_name = f'embedding_analysis_{plot_dim}d.png'
plt.savefig(save_dir / output_name, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved {output_name}")

