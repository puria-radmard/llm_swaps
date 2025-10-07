import torch
import torch.nn.functional as F
import numpy as np
from abc import ABC, abstractmethod


class TrainingObjective(ABC):
    """Base class for training objectives."""
    
    @abstractmethod
    def compute_loss(self, model_output, batch_data):
        """Compute loss given model outputs and batch data."""
        pass
    
    @abstractmethod
    def compute_metrics(self, model, dataset, device, num_batches=10):
        """Compute evaluation metrics."""
        pass


class NextStimulusPrediction(TrainingObjective):
    """
    Next-stimulus prediction objective.
    Model predicts the next stimulus at each position.
    """
    
    def compute_loss(self, model_output, batch_data):
        """
        Args:
            model_output: ModelOutput from transformer
            batch_data: dict with keys 'stimuli', 'targets', 'is_break', 'block_values'
        
        Returns:
            loss: scalar tensor
            metrics: dict of useful training metrics
        """
        predictions = model_output.output  # [b, s, 2]
        targets = batch_data['targets']  # [b, s, 2]
        is_break = batch_data['is_break']  # [b, s]
        
        # MSE loss on non-break positions
        mse = F.mse_loss(predictions, targets, reduction='none').sum(dim=-1)  # [b, s]
        
        # Mask out break positions (where target is [0, 0] by convention)
        # We could predict these, but let's focus on actual stimuli for now
        non_break_mask = ~is_break
        
        if non_break_mask.sum() > 0:
            loss = (mse * non_break_mask.float()).sum() / non_break_mask.sum()
        else:
            loss = mse.mean()
        
        # Compute metrics
        with torch.no_grad():
            # Angular error (for non-break positions)
            pred_angles = torch.atan2(predictions[:, :, 1], predictions[:, :, 0])
            target_angles = torch.atan2(targets[:, :, 1], targets[:, :, 0])
            angular_diff = torch.abs(pred_angles - target_angles)
            angular_diff = torch.minimum(angular_diff, 2 * np.pi - angular_diff)
            
            mean_angular_error = (angular_diff * non_break_mask.float()).sum() / (non_break_mask.sum() + 1e-8)
        
        metrics = {
            'angular_error': mean_angular_error.item(),
            'mse': loss.item()
        }
        
        return loss, metrics
    
    def compute_metrics(self, model, dataset, device, num_batches=10):
        """
        Evaluate model on test batches.
        
        Returns:
            dict of metrics
        """
        model.eval()
        
        total_angular_error = 0.0
        total_mse = 0.0
        total_samples = 0
        
        with torch.no_grad():
            for _ in range(num_batches):
                batch_data = dataset.generate_batch(batch_size=32)
                
                stimuli = batch_data['stimuli'].to(device)
                model_output = model(stimuli, return_intermediates=False)
                
                _, metrics = self.compute_loss(model_output, batch_data)
                
                batch_size = stimuli.shape[0]
                total_angular_error += metrics['angular_error'] * batch_size
                total_mse += metrics['mse'] * batch_size
                total_samples += batch_size
        
        model.train()
        
        return {
            'angular_error': total_angular_error / total_samples,
            'mse': total_mse / total_samples
        }


class BlockMeanPrediction(TrainingObjective):
    """
    Block mean prediction objective.
    After seeing [0,0] break signal, model predicts the mean of the preceding block.
    """
    
    def compute_loss(self, model_output, batch_data):
        """
        Args:
            model_output: ModelOutput from transformer
            batch_data: dict with keys 'stimuli', 'targets', 'is_break', 'block_values'
        
        Returns:
            loss: scalar tensor
            metrics: dict of useful training metrics
        """
        predictions = model_output.output  # [b, s, 2]
        is_break = batch_data['is_break']  # [b, s]
        block_values = batch_data['block_values']  # [b, n_blocks, 2]
        
        # We want to predict block means at positions RIGHT AFTER breaks
        # Find positions that come after breaks
        b, s, _ = predictions.shape
        
        # Shift is_break by 1 to get "position after break"
        # is_break: [F, F, F, T, F, F, T, ...]
        # after_break: [F, F, F, F, T, T, T, ...] (shifted left, padded with F)
        after_break = torch.zeros_like(is_break)
        after_break[:, 1:] = is_break[:, :-1]
        
        # For each after_break position, we need to know which block it corresponds to
        # This is tricky - we need to map positions to block indices
        # Let's compute this per batch item
        
        losses = []
        angular_errors = []
        
        for batch_idx in range(b):
            break_positions = torch.where(is_break[batch_idx])[0]
            
            if len(break_positions) == 0:
                continue
            
            # For each break, predict the block mean at the next position
            for block_idx, break_pos in enumerate(break_positions):
                if break_pos + 1 >= s:  # No position after this break
                    continue
                
                pred_pos = break_pos + 1
                pred = predictions[batch_idx, pred_pos]  # [2]
                target = block_values[batch_idx, block_idx]  # [2]
                
                loss = F.mse_loss(pred, target)
                losses.append(loss)
                
                # Angular error
                pred_angle = torch.atan2(pred[1], pred[0])
                target_angle = torch.atan2(target[1], target[0])
                angular_diff = torch.abs(pred_angle - target_angle)
                angular_diff = torch.minimum(angular_diff, 2 * np.pi - angular_diff)
                angular_errors.append(angular_diff)
        
        if len(losses) > 0:
            loss = torch.stack(losses).mean()
            mean_angular_error = torch.stack(angular_errors).mean()
        else:
            loss = torch.tensor(0.0, device=predictions.device)
            mean_angular_error = torch.tensor(0.0, device=predictions.device)
        
        metrics = {
            'angular_error': mean_angular_error.item(),
            'mse': loss.item()
        }
        
        return loss, metrics
    
    def compute_metrics(self, model, dataset, device, num_batches=10):
        """Evaluate model on test batches."""
        model.eval()
        
        total_angular_error = 0.0
        total_mse = 0.0
        total_samples = 0
        
        with torch.no_grad():
            for _ in range(num_batches):
                batch_data = dataset.generate_batch(batch_size=32)
                
                stimuli = batch_data['stimuli'].to(device)
                model_output = model(stimuli, return_intermediates=False)
                
                _, metrics = self.compute_loss(model_output, batch_data)
                
                # Count actual prediction positions
                n_predictions = (batch_data['is_break'].sum(dim=1) > 0).sum().item()
                
                if n_predictions > 0:
                    total_angular_error += metrics['angular_error'] * n_predictions
                    total_mse += metrics['mse'] * n_predictions
                    total_samples += n_predictions
        
        model.train()
        
        if total_samples > 0:
            return {
                'angular_error': total_angular_error / total_samples,
                'mse': total_mse / total_samples
            }
        else:
            return {
                'angular_error': 0.0,
                'mse': 0.0
            }


def get_objective(objective_name: str) -> TrainingObjective:
    """Factory function to get objective by name."""
    objectives = {
        'next_stimulus': NextStimulusPrediction,
        'block_mean': BlockMeanPrediction,
    }
    
    if objective_name not in objectives:
        raise ValueError(f"Unknown objective: {objective_name}. Choose from {list(objectives.keys())}")
    
    return objectives[objective_name]()