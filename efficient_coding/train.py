import os, sys
import yaml
import torch
from torch.optim import Adam
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
from collections import defaultdict
from tqdm import tqdm

from efficient_coding.data import HierarchicalVonMisesDataset
from efficient_coding.model import ContinuousTransformer
from efficient_coding.target import get_objective


def plot_losses(losses_dict, steps_dict, save_path):
    """Plot training losses."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot loss
    axes[0].plot(steps_dict, losses_dict, alpha=0.7)
    axes[0].set_xlabel('Step')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss')
    axes[0].grid(True, alpha=0.3)

    # Plot log loss
    axes[1].plot(steps_dict, torch.log(torch.tensor(losses_dict)), alpha=0.7)
    axes[1].set_xlabel('Step')
    axes[1].set_ylabel('Log Loss')
    axes[1].set_title('Log Loss')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()


def plot_metrics(metrics_dict, steps, save_path):
    """Plot evaluation metrics."""
    metric_names = sorted(metrics_dict.keys())
    num_metrics = len(metric_names)
    
    fig, axes = plt.subplots(1, num_metrics, figsize=(6 * num_metrics, 5))
    if num_metrics == 1:
        axes = [axes]
    
    for ax, metric_name in zip(axes, metric_names):
        ax.plot(steps, metrics_dict[metric_name], alpha=0.7, marker='o')
        ax.set_xlabel('Step')
        ax.set_ylabel(metric_name.replace('_', ' ').title())
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    # Load config
    with open(sys.argv[1], 'r') as f:
        config = yaml.safe_load(f)
    
    # Create save directory
    save_base = Path(config['save_base_dir'])
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_dir = save_base / f'run_{timestamp}'
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config
    with open(save_dir / 'config.yaml', 'w') as f_out:
        yaml.safe_dump(config, f_out)
    
    # Setup device
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create dataset
    dataset = HierarchicalVonMisesDataset(
        kappa_prior=config['kappa_prior'],
        kappa_stim=config['kappa_stim'],
        n_min=config['n_min'],
        n_max=config['n_max'],
        n_blocks_per_context=config['n_blocks_per_context'],
        prior_type=config['prior_type'],
        device=device
    )
    
    # Create model
    model = ContinuousTransformer(
        input_dim=2,
        embed_dim=config['embed_dim'],
        num_layers=config['num_layers'],
        num_heads=config['num_heads'],
        max_seq_len=config['max_seq_len'],
        mlp_ratio=config['mlp_ratio'],
        dropout=config['dropout']
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Create optimizer
    optimizer = Adam(model.parameters(), lr=config['learning_rate'])
    
    # Get training objective
    objective = get_objective(config['objective'])
    print(f"Training with objective: {config['objective']}")
    
    # Resume if specified
    if config.get('resume_path'):
        print(f"Resuming from {config['resume_path']}")
        model.load_state_dict(torch.load(os.path.join(config['resume_path'], 'model.pt')))
        try:
            optimizer.load_state_dict(torch.load(os.path.join(config['resume_path'], 'optim.pt')))
        except FileNotFoundError:
            print("Optimizer state not found, starting fresh")
    
    # Training tracking
    losses = []
    steps_recorded = []
    metrics_by_name = defaultdict(list)
    metric_steps = []
    
    # Training loop
    model.train()
    
    for step in tqdm(range(config['num_steps'])):
        # Generate batch
        batch_data = dataset.generate_batch(batch_size=config['batch_size'])
        
        # Forward pass
        stimuli = batch_data['stimuli']
        model_output = model(stimuli, return_intermediates=True)
        
        # Compute loss
        loss, train_metrics = objective.compute_loss(model_output, batch_data)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        if config.get('grad_clip'):
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
        
        optimizer.step()
        
        # Record metrics
        losses.append(loss.item())
        steps_recorded.append(step)
        
        # Logging and evaluation
        if step % config['logging_freq'] == 0:
            # Plot training loss
            plot_losses(losses, steps_recorded, save_dir / 'loss.png')
            
            # Evaluate on test set
            print(f"\nStep {step}: Evaluating...")
            test_metrics = objective.compute_metrics(
                model, 
                dataset, 
                device, 
                num_batches=config['num_test_batches']
            )
            
            print(f"Step {step}, Loss: {loss.item():.4f}")
            for metric_name, metric_value in test_metrics.items():
                print(f"  {metric_name}: {metric_value:.4f}")
                metrics_by_name[metric_name].append(metric_value)
            
            metric_steps.append(step)
            
            # Plot test metrics
            if len(metric_steps) > 0:
                plot_metrics(metrics_by_name, metric_steps, save_dir / 'metrics.png')
            
            # Save checkpoint
            torch.save(model.state_dict(), save_dir / 'model.pt')
            torch.save(optimizer.state_dict(), save_dir / 'optim.pt')
            
            print(f"Checkpoint saved to {save_dir}")
    
    print("\nTraining complete!")
    print(f"Results saved to {save_dir}")