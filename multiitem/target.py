import torch
from abc import ABC, abstractmethod
from multiitem.task import colour_values, generate_wm_batch, location_slots


class TargetDistribution(ABC):
    @abstractmethod
    def get_distribution(self, all_locations, all_colours, cued_indexes, batch_size):
        """
        Returns a probability distribution over colours for each batch item.
        
        Args:
            all_locations: List of lists of location strings
            all_colours: List of lists of colour strings  
            cued_indexes: List of integers indicating which item was cued
            batch_size: Integer
            
        Returns:
            torch.Tensor of shape [batch_size, num_colours] with probabilities
        """
        pass
    
    @abstractmethod
    def compute_metrics(self, model, device, set_sizes, batch_size, num_test_batches):
        """
        Compute target-specific metrics.
        
        Returns:
            dict mapping set_size to dict of metric_name: value
        """
        pass


class OneHotTarget(TargetDistribution):
    def get_distribution(self, all_locations, all_colours, cued_indexes, batch_size):
        num_colours = len(colour_values)
        target_dist = torch.zeros(batch_size, num_colours)
        
        for b in range(batch_size):
            target_colour = all_colours[b][cued_indexes[b]]
            target_idx = colour_values.index(target_colour)
            target_dist[b, target_idx] = 1.0
            
        return target_dist
    
    @torch.no_grad()
    def compute_metrics(self, model, device, set_sizes, batch_size, num_test_batches):
        
        model.eval()
        metrics = {}
        
        for set_size in set_sizes:
            correct = 0
            total = 0
            
            for _ in range(num_test_batches):
                batch_data = generate_wm_batch(set_size, batch_size)
                
                inputs = torch.tensor(batch_data["batch"]).to(device)
                outputs = model(inputs)
                predictions = outputs[:, -1, :].argmax(dim=-1)
                
                for b in range(batch_size):
                    target_colour = batch_data["all_colours"][b][batch_data["cued_indexes"][b]]
                    target_idx = colour_values.index(target_colour)
                    
                    if predictions[b].item() == target_idx:
                        correct += 1
                    total += 1
            
            metrics[set_size] = {'accuracy': correct / total}
        
        model.train()
        return metrics


class AdjacentTarget(TargetDistribution):
    def __init__(self, correct_prob=0.7):
        self.correct_prob = correct_prob
        self.adjacent_prob = (1.0 - correct_prob) / 2.0
    
    def get_distribution(self, all_locations, all_colours, cued_indexes, batch_size):
        num_colours = len(colour_values)
        target_dist = torch.zeros(batch_size, num_colours)
        
        for b in range(batch_size):
            target_colour = all_colours[b][cued_indexes[b]]
            target_idx = colour_values.index(target_colour)
            
            target_dist[b, target_idx] = self.correct_prob
            target_dist[b, (target_idx - 1) % num_colours] = self.adjacent_prob
            target_dist[b, (target_idx + 1) % num_colours] = self.adjacent_prob
            
        return target_dist
    
    @torch.no_grad()
    def compute_metrics(self, model, device, set_sizes, batch_size, num_test_batches):
        
        model.eval()
        metrics = {}
        
        for set_size in set_sizes:
            correct = 0
            prob_correct_sum = 0.0
            prob_adjacent_sum = 0.0
            prob_non_adjacent_sum = 0.0
            total = 0
            
            for _ in range(num_test_batches):
                batch_data = generate_wm_batch(set_size, batch_size)
                
                inputs = torch.tensor(batch_data["batch"]).to(device)
                outputs = model(inputs)
                probs = torch.softmax(outputs[:, -1, :], dim=-1)
                predictions = probs.argmax(dim=-1)
                
                for b in range(batch_size):
                    target_colour = batch_data["all_colours"][b][batch_data["cued_indexes"][b]]
                    target_idx = colour_values.index(target_colour)
                    
                    if predictions[b].item() == target_idx:
                        correct += 1
                    
                    num_colours = len(colour_values)
                    adjacent_left = (target_idx - 1) % num_colours
                    adjacent_right = (target_idx + 1) % num_colours
                    
                    prob_correct_sum += probs[b, target_idx].item()
                    prob_adjacent_sum += probs[b, adjacent_left].item() + probs[b, adjacent_right].item()
                    
                    non_adjacent_prob = 0.0
                    for i in range(num_colours):
                        if i not in [target_idx, adjacent_left, adjacent_right]:
                            non_adjacent_prob += probs[b, i].item()
                    prob_non_adjacent_sum += non_adjacent_prob
                    
                    total += 1
            
            metrics[set_size] = {
                'accuracy': correct / total,
                'prob_correct': prob_correct_sum / total,
                'prob_adjacent': prob_adjacent_sum / total,
                'prob_non_adjacent': prob_non_adjacent_sum / total
            }
        
        model.train()
        return metrics


class AdjacentSwaps(TargetDistribution):
    def __init__(self, correct_prob=0.7, location_radius=2):
        self.correct_prob = correct_prob
        self.swap_prob = 1.0 - correct_prob
        self.location_radius = location_radius
    
    def get_distribution(self, all_locations, all_colours, cued_indexes, batch_size):
        
        num_colours = len(colour_values)
        target_dist = torch.zeros(batch_size, num_colours)
        
        for b in range(batch_size):
            target_colour = all_colours[b][cued_indexes[b]]
            target_idx = colour_values.index(target_colour)
            target_dist[b, target_idx] = self.correct_prob
            
            cued_location = all_locations[b][cued_indexes[b]]
            cued_loc_idx = location_slots.index(cued_location)
            
            nearby_colours = []
            for item_idx in range(len(all_locations[b])):
                item_location = all_locations[b][item_idx]
                item_loc_idx = location_slots.index(item_location)
                
                distance = min(
                    abs(item_loc_idx - cued_loc_idx),
                    len(location_slots) - abs(item_loc_idx - cued_loc_idx)
                )
                
                if distance <= self.location_radius:
                    nearby_colours.append(all_colours[b][item_idx])
            
            if len(nearby_colours) > 0:
                swap_per_item = self.swap_prob / len(nearby_colours)
                for colour in nearby_colours:
                    colour_idx = colour_values.index(colour)
                    target_dist[b, colour_idx] += swap_per_item
            
        return target_dist
    
    @torch.no_grad()
    def compute_metrics(self, model, device, set_sizes, batch_size, num_test_batches):
        
        model.eval()
        metrics = {}
        
        for set_size in set_sizes:
            correct = 0
            prob_correct_sum = 0.0
            prob_swappable_sum = 0.0
            prob_non_swappable_sum = 0.0
            total = 0
            
            for _ in range(num_test_batches):
                batch_data = generate_wm_batch(set_size, batch_size)
                
                inputs = torch.tensor(batch_data["batch"]).to(device)
                outputs = model(inputs)
                probs = torch.softmax(outputs[:, -1, :], dim=-1)
                predictions = probs.argmax(dim=-1)
                
                for b in range(batch_size):
                    target_colour = batch_data["all_colours"][b][batch_data["cued_indexes"][b]]
                    target_idx = colour_values.index(target_colour)
                    
                    if predictions[b].item() == target_idx:
                        correct += 1
                    
                    cued_location = batch_data["all_locations"][b][batch_data["cued_indexes"][b]]
                    cued_loc_idx = location_slots.index(cued_location)
                    
                    swappable_colours = set()
                    for item_idx in range(len(batch_data["all_locations"][b])):
                        item_location = batch_data["all_locations"][b][item_idx]
                        item_loc_idx = location_slots.index(item_location)
                        
                        distance = min(
                            abs(item_loc_idx - cued_loc_idx),
                            len(location_slots) - abs(item_loc_idx - cued_loc_idx)
                        )
                        
                        if distance <= self.location_radius:
                            swappable_colours.add(batch_data["all_colours"][b][item_idx])
                    
                    swappable_indices = [colour_values.index(c) for c in swappable_colours]
                    
                    prob_correct_sum += probs[b, target_idx].item()
                    
                    prob_swappable = sum(probs[b, i].item() for i in swappable_indices)
                    prob_swappable_sum += prob_swappable
                    
                    prob_non_swappable = 1.0 - prob_swappable
                    prob_non_swappable_sum += prob_non_swappable
                    
                    total += 1
            
            metrics[set_size] = {
                'accuracy': correct / total,
                'prob_correct': prob_correct_sum / total,
                'prob_swappable': prob_swappable_sum / total,
                'prob_non_swappable': prob_non_swappable_sum / total
            }
        
        model.train()
        return metrics



class AdjacentSwapsWithAdjacentTargets(TargetDistribution):
    def __init__(self, correct_prob_swap=0.7, correct_prob_emission=0.7, location_radius=2):
        self.correct_prob_swap = correct_prob_swap
        self.swap_prob = 1.0 - correct_prob_swap
        self.location_radius = location_radius
        self.correct_prob_emission = correct_prob_emission
        self.adjacent_prob = (1.0 - correct_prob_emission) / 2.0
    
    def get_distribution(self, all_locations, all_colours, cued_indexes, batch_size):
        
        num_colours = len(colour_values)
        target_dist = torch.zeros(batch_size, num_colours)
        
        for b in range(batch_size):
            target_colour = all_colours[b][cued_indexes[b]]
            target_idx = colour_values.index(target_colour)

            target_dist[b, target_idx] = self.correct_prob_swap * self.correct_prob_emission
            target_dist[b, (target_idx - 1) % num_colours] = self.correct_prob_swap * self.adjacent_prob
            target_dist[b, (target_idx + 1) % num_colours] = self.correct_prob_swap * self.adjacent_prob
            
            cued_location = all_locations[b][cued_indexes[b]]
            cued_loc_idx = location_slots.index(cued_location)
            
            nearby_colours = []
            for item_idx in range(len(all_locations[b])):
                item_location = all_locations[b][item_idx]
                item_loc_idx = location_slots.index(item_location)
                
                distance = min(
                    abs(item_loc_idx - cued_loc_idx),
                    len(location_slots) - abs(item_loc_idx - cued_loc_idx)
                )
                
                if distance <= self.location_radius:
                    nearby_colours.append(all_colours[b][item_idx])
            
            if len(nearby_colours) > 0:
                swap_per_item = (self.swap_prob / len(nearby_colours))
                for colour in nearby_colours:
                    colour_idx = colour_values.index(colour)
                    target_dist[b, colour_idx] += swap_per_item * self.correct_prob_emission
                    target_dist[b, colour_idx] += swap_per_item * self.adjacent_prob
                    target_dist[b, colour_idx] += swap_per_item * self.adjacent_prob

        return target_dist
    
    @torch.no_grad()
    def compute_metrics(self, model, device, set_sizes, batch_size, num_test_batches):
        
        model.eval()
        metrics = {}
        
        for set_size in set_sizes:
            correct = 0
            prob_correct_sum = 0.0
            prob_swappable_sum = 0.0
            prob_non_swappable_sum = 0.0
            total = 0
            
            for _ in range(num_test_batches):
                batch_data = generate_wm_batch(set_size, batch_size)
                
                inputs = torch.tensor(batch_data["batch"]).to(device)
                outputs = model(inputs)
                probs = torch.softmax(outputs[:, -1, :], dim=-1)
                predictions = probs.argmax(dim=-1)
                
                for b in range(batch_size):
                    target_colour = batch_data["all_colours"][b][batch_data["cued_indexes"][b]]
                    target_idx = colour_values.index(target_colour)
                    
                    if predictions[b].item() == target_idx:
                        correct += 1
                    
                    cued_location = batch_data["all_locations"][b][batch_data["cued_indexes"][b]]
                    cued_loc_idx = location_slots.index(cued_location)
                    
                    swappable_colours = set()
                    for item_idx in range(len(batch_data["all_locations"][b])):
                        item_location = batch_data["all_locations"][b][item_idx]
                        item_loc_idx = location_slots.index(item_location)
                        
                        distance = min(
                            abs(item_loc_idx - cued_loc_idx),
                            len(location_slots) - abs(item_loc_idx - cued_loc_idx)
                        )
                        
                        if distance <= self.location_radius:
                            swappable_colours.add(batch_data["all_colours"][b][item_idx])
                    
                    swappable_indices = [colour_values.index(c) for c in swappable_colours]
                    
                    prob_correct_sum += probs[b, target_idx].item()
                    
                    prob_swappable = sum(probs[b, i].item() for i in swappable_indices)
                    prob_swappable_sum += prob_swappable
                    
                    prob_non_swappable = 1.0 - prob_swappable
                    prob_non_swappable_sum += prob_non_swappable
                    
                    total += 1
            
            metrics[set_size] = {
                'accuracy': correct / total,
                'prob_correct': prob_correct_sum / total,
                'prob_swappable': prob_swappable_sum / total,
                'prob_non_swappable': prob_non_swappable_sum / total
            }
        
        model.train()
        return metrics
