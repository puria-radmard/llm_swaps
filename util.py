import torch

from transformers import AutoTokenizer, AutoModelForCausalLM


def load_model_and_tokenizer(model_name: str, device: str = "auto"):
    """
    Load any causal language model and tokenizer from Hugging Face Hub
    
    Args:
        model_name: HuggingFace model identifier (e.g., "meta-llama/Llama-3.2-1B")
        device: Device to load model on ("cpu", "cuda", "auto")
    
    Returns:
        tuple: (model, tokenizer)
    """
    print(f"Loading {model_name}...")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Add pad token if it doesn't exist (needed for some models)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map=device
    )
    
    model.eval()
    print(f"Model loaded on {next(model.parameters()).device}")
    return model, tokenizer
