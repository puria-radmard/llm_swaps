import torch
import random
from util import load_model_and_tokenizer


def generate_next_item(sequence: list[str], p_true: float, vocab: list[str], n: int):

    Vinv = 1 / len(vocab)
    adjusted_p_true = (p_true - Vinv) / (1 - Vinv)
    
    u = random.random()

    if len(sequence) >= n:
        n_back = sequence[-n]
        if u < adjusted_p_true:
            return n_back, True
        else:
            ret = random.choice(vocab)
            return ret, (ret == n_back)
    else:
        ret = random.choice(vocab)
        return ret, False


instructions = """You are asked to perform a {n_in_digit}-back task. You will see a sequence of letters. The sequence will be presented one letter at a time. Your task is to respond with "m" whenever the current letter is the same as the letter presented exactly {n_in_word} letter(s) before, and "-" otherwise. Only "m" and "-" are allowed responses, answer with nothing else. The sequence will be presented one letter at a time. """

feedback_mode = 'none'

if feedback_mode != 'none':
    instructions += 'Feedback on whether your last response was correct or wrong will also be presented. Please take advantage of feedback information to improve your performance. '


vocab = list("bcdfghjklnpqrstvwxyz")

p_true = 0.5

n, nw = 3, "three"
# n, nw = 2, "two"
# n, nw = 1, "one"

# model, tokenizer = load_model_and_tokenizer('Qwen/Qwen2.5-1.5B-Instruct')
model, tokenizer = load_model_and_tokenizer('meta-llama/Llama-3.1-8B-Instruct')
# model, tokenizer = load_model_and_tokenizer('mistralai/Mistral-Small-24B-Instruct-2501')
# model, tokenizer = load_model_and_tokenizer('google/gemma-3-12b-it')

conversation = [
    {'role': 'system', 'content': instructions.format(n_in_digit = n, n_in_word = nw)}
]

seq = random.choice(vocab)
# all_flags = []
all_correct = []

feedback_string = ""

for i in range(100):
    
    new_item, nback_flag = generate_next_item(seq, p_true, vocab, n)

    conversation.append({'role': 'user', 'content': f"{feedback_string}{new_item}" if feedback_mode != 'none' else new_item})

    input_tokens = tokenizer.apply_chat_template(conversation, tokenize = True, add_generation_prompt = True)

    pred = model(torch.tensor([input_tokens]))
    pred_string = tokenizer.decode(pred.logits[0, -1].argmax())
    assert pred_string in "-m"

    pred_bool = (pred_string == "m")

    conversation.append({'role': 'assistant', 'content': pred_string})
    
    seq = seq + new_item

    #all_flags.append(nback_flag)
    #p_flag = sum(all_flags) / len(all_flags)
    #print(p_flag)

    was_correct = pred_bool == nback_flag
    all_correct.append(was_correct)
    accuracy = sum(all_correct) / len(all_correct)
    print(i+1, accuracy, sep='\t')

    if feedback_mode == 'correct':
        feedback_string = "Correct\n" if was_correct else "Incorrect\n"
    elif feedback_mode == 'incorrect':
        feedback_string = "Correct\n" if not was_correct else "Incorrect\n"
    