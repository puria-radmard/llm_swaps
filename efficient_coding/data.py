from typing import Optional
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import IterableDataset


class HierarchicalVonMisesDataset(IterableDataset):
    """
    Generates hierarchical von Mises data on the fly.
    
    Structure:
    - Context: mean sampled uniformly on unit circle
    - Blocks: true values sampled from vM(context_mean, kappa_prior)
    - Stimuli: samples from vM(block_value, kappa_stim)
    - Break signal: [0, 0] between blocks
    """
    
    def __init__(
        self,
        kappa_prior=3.0,
        kappa_stim=5.0,
        n_min=3,
        n_max=10,
        n_blocks_per_context=5,
        prior_type='uniform',
        device='cpu',
    ):
        self.kappa_prior = kappa_prior
        self.kappa_stim = kappa_stim
        self.n_min = n_min
        self.n_max = n_max
        self.n_blocks_per_context = n_blocks_per_context
        self.prior_type = prior_type
        self.device = device
        
    def sample_von_mises(self, mu, kappa, size, radial_noise_sigma=0.1):
        """Sample from von Mises distribution on the circle with additive Gaussian noise."""
        # von Mises samples angles, convert to 2D unit vectors
        angles = np.random.vonmises(mu, kappa, size=size)
        # Convert to (x, y) coordinates on unit circle
        x = np.cos(angles)
        y = np.sin(angles)
        points = np.stack([x, y], axis=-1)
        
        # Add Gaussian radial noise
        noise = np.random.normal(0, radial_noise_sigma, size=points.shape)
        points = points + noise
        
        return points
    
    def angle_to_vec(self, angle):
        """Convert angle to unit vector."""
        return np.array([np.cos(angle), np.sin(angle)])
    
    def sample_context_angle(self):
        if self.prior_type == 'uniform':
            context_angle = np.random.uniform(0, 2*np.pi)
        elif self.prior_type == 'cardinal':
            # Sample from von Mises centered at 0 with kappa=3
            vm_sample = np.random.vonmises(0, 3)
            # Uniformly pick one of the four cardinal directions
            cardinal_base = np.random.choice([0, np.pi/2, np.pi, 3*np.pi/2])
            context_angle = (vm_sample + cardinal_base) % (2 * np.pi)
        return context_angle
    
    def generate_context(self, block_lengths):
        """
        Generate one context with specified block lengths.
        
        Returns:
            stimuli: (seq_len, 2) array of stimuli
            targets: (seq_len, 2) array of targets for next-step prediction
            block_values: (n_blocks,) array of true block means (for alternative loss)
            is_break: (seq_len,) boolean mask indicating break positions
        """
        # Sample context mean uniformly on circle
        context_angle = self.sample_context_angle()
        
        stimuli_list = []
        targets_list = []
        block_values_list = []
        is_break_list = []
        
        for block_len in block_lengths:
            # Sample block value from context prior
            block_angle = np.random.vonmises(context_angle, self.kappa_prior)
            block_value = self.angle_to_vec(block_angle)
            block_values_list.append(block_value)
            
            # Generate stimuli for this block
            block_stimuli = self.sample_von_mises(block_angle, self.kappa_stim, size=block_len)
            
            # Add stimuli to list
            for i in range(block_len):
                stimuli_list.append(block_stimuli[i])
                is_break_list.append(False)
                # Target is next stimulus (or break signal if last in block)
                if i < block_len - 1:
                    targets_list.append(block_stimuli[i + 1])
                else:
                    targets_list.append(np.array([0.0, 0.0]))  # predict break
            
            # Add break signal (except after last block)
            if len(stimuli_list) < sum(block_lengths) + len(block_lengths) - 1:
                stimuli_list.append(np.array([0.0, 0.0]))
                is_break_list.append(True)
                # After break, predict next block's first stimulus or another break
                # For now, just predict [0, 0] (we'll handle this in loss)
                targets_list.append(np.array([0.0, 0.0]))
        
        if len(block_lengths) > 0:
            stimuli = np.stack(stimuli_list)
            targets = np.stack(targets_list)
            block_values = np.stack(block_values_list)
            is_break = np.array(is_break_list)
        else:
            stimuli = np.zeros([0, 2])
            targets = np.zeros([0, 2])
            block_values = np.zeros(0,)
            is_break = np.zeros(0,)
        
        return stimuli, targets, block_values, is_break, context_angle
    
    def generate_batch(self, batch_size, num_blocks: Optional[int] = None):
        """
        Generate a batch of contexts with same sequence structure.
        
        Returns:
            stimuli: (batch_size, seq_len, 2)
            targets: (batch_size, seq_len, 2)
            block_values: (batch_size, n_blocks, 2)
            is_break: (batch_size, seq_len)
        """
        # Sample block lengths (same for all items in batch)
        if num_blocks is None:
            num_blocks = self.n_blocks_per_context
        block_lengths = np.random.randint(self.n_min, self.n_max + 1, size=num_blocks)
        
        batch_stimuli = []
        batch_targets = []
        batch_block_values = []
        batch_is_break = []
        prior_means = []
        
        for _ in range(batch_size):
            # Shuffle block lengths for this batch item
            shuffled_lengths = np.random.permutation(block_lengths)
            
            stimuli, targets, block_values, is_break, prior_mean = self.generate_context(shuffled_lengths)
            
            batch_stimuli.append(stimuli)
            batch_targets.append(targets)
            batch_block_values.append(block_values)
            batch_is_break.append(is_break)
            prior_means.append(prior_mean)
        
        # Stack into tensors
        batch_stimuli = torch.tensor(np.stack(batch_stimuli), dtype=torch.float32, device=self.device)
        batch_targets = torch.tensor(np.stack(batch_targets), dtype=torch.float32, device=self.device)
        batch_block_values = torch.tensor(np.stack(batch_block_values), dtype=torch.float32, device=self.device)
        batch_is_break = torch.tensor(np.stack(batch_is_break), dtype=torch.bool, device=self.device)
        prior_means = torch.tensor(np.stack(prior_means), dtype=torch.bool, device=self.device)
        
        return {
            'stimuli': batch_stimuli,
            'targets': batch_targets,
            'block_values': batch_block_values,
            'is_break': batch_is_break,
            'prior_means': prior_means
        }
    
    def visualize_context(self, stimuli, is_break, block_lengths):
        """
        Visualize one context showing stimuli colored by block.
        
        Args:
            stimuli: (seq_len, 2) array of stimulus positions
            is_break: (seq_len,) boolean array marking breaks
            block_lengths: list of block lengths for this context
        """
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Draw unit circle
        circle = plt.Circle((0, 0), 1, fill=False, linestyle='--', color='gray', linewidth=1)
        ax.add_patch(circle)
        
        # Color map for blocks - continuous colormap
        colors = plt.cm.viridis(np.linspace(0, 1, len(block_lengths)))
        
        # Track position in sequence
        pos = 0
        
        for block_idx, block_len in enumerate(block_lengths):
            # Get stimuli for this block
            block_stimuli = stimuli[pos:pos + block_len]
            
            # Plot stimuli
            ax.scatter(
                block_stimuli[:, 0], 
                block_stimuli[:, 1],
                c=[colors[block_idx]],
                s=100,
                alpha=0.7,
                label=f'Block {block_idx + 1}'
            )
            
            # Move past this block and its break signal (if not last block)
            pos += block_len
            if pos < len(stimuli):  # Skip break if present
                pos += 1
        
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')
        ax.set_title('Context Visualization: Stimuli by Block')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        
        return fig
    
    def __iter__(self):
        """Iterator for DataLoader compatibility."""
        while True:
            yield self.generate_batch(batch_size=1)


# Example usage
if __name__ == "__main__":
    dataset = HierarchicalVonMisesDataset(
        kappa_prior=2.0,
        kappa_stim=10.0,
        n_min=3,
        n_max=10,
        prior_type='cardinal',
        n_blocks_per_context=21
    )
    
    # Generate a batch
    batch = dataset.generate_batch(batch_size=4)
    
    print("Batch shapes:")
    print(f"Stimuli: {batch['stimuli'].shape}")  # (batch, seq_len, 2)
    print(f"Targets: {batch['targets'].shape}")  # (batch, seq_len, 2)
    print(f"Block values: {batch['block_values'].shape}")  # (batch, n_blocks, 2)
    print(f"Is break: {batch['is_break'].shape}")  # (batch, seq_len)
    
    print(f"\nExample sequence length: {batch['stimuli'].shape[1]}")
    print(f"Number of breaks: {batch['is_break'][0].sum().item()}")
    
    # Visualize first context in batch
    # Reconstruct block lengths from is_break pattern
    is_break_np = batch['is_break'][0].cpu().numpy()
    stimuli_np = batch['stimuli'][0].cpu().numpy()
    
    # Find block boundaries (positions where is_break is True)
    break_positions = np.where(is_break_np)[0]
    block_lengths = []
    start = 0
    for break_pos in break_positions:
        block_lengths.append(break_pos - start)
        start = break_pos + 1
    # Last block (no break after it)
    if start < len(stimuli_np):
        block_lengths.append(len(stimuli_np) - start)
    
    fig = dataset.visualize_context(stimuli_np, is_break_np, block_lengths)
    plt.savefig('context_visualization.png', dpi=150, bbox_inches='tight')
    print("\nVisualization saved to 'context_visualization.png'")
    plt.show()