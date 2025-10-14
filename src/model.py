import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from peft import LoraConfig, get_peft_model

def setup_model(model_name='google/gemma-3-1b-pt', HF_TOKEN=None, device=None):
    """
    Set up the model and tokenizer.
    
    Args:
        model_name (str): Name of the model to load
        device (torch.device): Device to put the model on
        
    Returns:
        tuple: (model, tokenizer, pipeline)
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=HF_TOKEN)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        output_hidden_states=True,
        return_dict=True,
        token=HF_TOKEN,
        # force_download=True,
        # local_files_only=False,
    )
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    gen_pipeline = pipeline(
        'text-generation',
        model=model,
        tokenizer=tokenizer,
        device=device
    )
    
    return model, tokenizer, gen_pipeline