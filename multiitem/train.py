import os
import random
from tqdm import tqdm
import yaml
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
from collections import defaultdict

from multiitem.model import WorkingMemoryModel
from multiitem.task import generate_wm_batch, vocab, colour_values
from multiitem import target


if __name__ == '__main__':

    with open('multiitem/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    save_base = Path(config['save_base_dir'])
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_dir = save_base / f'save_{timestamp}'
    save_dir.mkdir(parents=True, exist_ok=True)

    with open(save_dir / 'config.yaml', 'w') as f_out:
        yaml.safe_dump(config, f_out)
    
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    
    model = WorkingMemoryModel(
        vocab_size=len(vocab),
        output_size=len(colour_values),
        embed_dim=config['embed_dim'],
        num_heads=config['num_heads'],
        num_layers=config['num_layers'],
        max_seq_len=config['max_seq_len']
    ).to(device)

    optimizer = Adam(model.parameters(), lr=config['learning_rate'])

    if config.get('resume_path'):
        model.load_state_dict(torch.load(os.path.join(config.get('resume_path'), 'model.pt')))
        try:
            optimizer.load_state_dict(torch.load(os.path.join(config.get('resume_path'), 'optim.pt')))
        except FileNotFoundError:
            pass
    
    target_dist_fn = getattr(target, config['target_name'])()
    
    losses_by_set_size = defaultdict(list)
    steps_by_set_size = defaultdict(list)
    metrics_by_metric_and_set_size = defaultdict(lambda: defaultdict(list))
    metric_steps_by_set_size = defaultdict(list)
    
    for step in tqdm(range(config['num_steps'])):
        
        set_size = random.choice(config['set_sizes'])

        batch_data = generate_wm_batch(
            set_size=set_size,
            batch_size=config['batch_size']
        )
        
        inputs = torch.tensor(batch_data["batch"]).to(device)
        
        target_dist = target_dist_fn.get_distribution(
            all_locations=batch_data["all_locations"],
            all_colours=batch_data["all_colours"],
            cued_indexes=batch_data["cued_indexes"],
            batch_size=config['batch_size']
        ).to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        predictions = outputs[:, -1, :]
        
        log_probs = F.log_softmax(predictions, dim=-1)
        losses = -(target_dist * log_probs).sum(dim=-1)
        loss = losses.mean()
        
        loss.backward()
        optimizer.step()
        
        losses_by_set_size[set_size].append(loss.item())
        steps_by_set_size[set_size].append(step)
        
        if step % config['logging_freq'] == 0:
            plt.figure(figsize=(10, 6))
            for set_size in sorted(losses_by_set_size.keys()):
                plt.plot(
                    steps_by_set_size[set_size],
                    losses_by_set_size[set_size],
                    label=f'Set size {set_size}',
                    alpha=0.7
                )
            plt.xlabel('Step')
            plt.ylabel('Loss')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig(save_dir / f'loss.png', dpi=100, bbox_inches='tight')
            plt.close()
            
            metrics = target_dist_fn.compute_metrics(
                model, 
                device, 
                config['set_sizes'], 
                config['batch_size'], 
                config['num_test_batches']
            )
            
            for set_size, metric_dict in metrics.items():
                for metric_name, metric_value in metric_dict.items():
                    metrics_by_metric_and_set_size[metric_name][set_size].append(metric_value)
                
                if set_size not in metric_steps_by_set_size or len(metric_steps_by_set_size[set_size]) < len(metrics_by_metric_and_set_size['accuracy'][set_size]):
                    metric_steps_by_set_size[set_size].append(step)
            
            all_metric_names = sorted(set(k for m in metrics.values() for k in m.keys()))
            num_metrics = len(all_metric_names)
            
            fig, axes = plt.subplots(1, num_metrics, figsize=(6 * num_metrics, 5))
            if num_metrics == 1:
                axes = [axes]
            
            for ax, metric_name in zip(axes, all_metric_names):
                for set_size in sorted(config['set_sizes']):
                    if set_size in metrics_by_metric_and_set_size[metric_name]:
                        ax.plot(
                            metric_steps_by_set_size[set_size],
                            metrics_by_metric_and_set_size[metric_name][set_size],
                            label=f'Set size {set_size}',
                            alpha=0.7,
                            marker='o'
                        )
                ax.set_xlabel('Step')
                ax.set_ylabel(metric_name.replace('_', ' ').title())
                ax.set_ylim(0, 1)
                ax.legend()
                ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(save_dir / f'metrics.png', dpi=100, bbox_inches='tight')
            plt.close()
        
        if step % config['logging_freq'] == 0:
            torch.save(model.state_dict(), save_dir / f'model.pt')
            torch.save(optimizer.state_dict(), save_dir / f'optim.pt')