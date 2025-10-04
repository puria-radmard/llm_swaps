import string
import random


location_slots = '0123456789'
colour_values = string.ascii_lowercase
delims = '-,:'

vocab = location_slots + colour_values + delims


def generate_wm_batch(set_size: int, batch_size: int):
    batch = []
    batch_strs = []
    all_locations = []
    all_colours = []
    cued_indexes = []

    for _ in range(batch_size):
        
        locations = random.sample(location_slots, set_size)
        colours = random.sample(colour_values, set_size)

        all_locations.append(locations)
        all_colours.append(colours)

        item_string = ""
        for l, c in zip(locations, colours):
            item_string += f"{l}{c},"
        
        cued_index = random.randint(0, set_size - 1)
        item_string += f'-{locations[cued_index]}'

        cued_indexes.append(cued_index)

        batch_strs.append(item_string)
        batch.append([vocab.index(char) for char in item_string])

        assert len(set(locations)) == len(set(locations)) == set_size
    
    return {
        "batch": batch,
        "batch_strs": batch_strs,
        "all_locations": all_locations,
        "all_colours": all_colours,
        "cued_indexes": cued_indexes,
    }