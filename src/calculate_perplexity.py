import torch
import math
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

def calculate_perplexity(model, tokenizer, texts, batch_size=8):
    """
    Calculate perplexity of a language model on a list of texts.
    
    Args:
        model: The language model
        tokenizer: The tokenizer
        texts: List of input texts
        batch_size: Batch size for processing
        
    Returns:
        float: The perplexity score
    """
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    for i in tqdm(range(0, len(texts), batch_size), desc="Calculating perplexity"):
        batch_texts = texts[i:i + batch_size]
        
        # Tokenize the batch
        encodings = tokenizer(batch_texts, 
                            return_tensors="pt", 
                            padding=True, 
                            truncation=True,
                            max_length=512)
        
        # Move to the same device as the model
        input_ids = encodings.input_ids.to(model.device)
        attention_mask = encodings.attention_mask.to(model.device)
        
        # Calculate loss
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
            loss = outputs.loss
            
        # Accumulate loss and token count
        total_loss += loss.item() * input_ids.size(0)
        total_tokens += attention_mask.sum().item()
    
    # Calculate average loss and perplexity
    avg_loss = total_loss / len(texts)
    perplexity = math.exp(avg_loss)
    
    return perplexity

def main():
    # Load the model and tokenizer
    model_path = "saved_model"  # adjust path as needed
    model = AutoModelForCausalLM.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # Load the dataset
    ds = load_dataset("google/civil_comments", split="test")
    
    # Filter for toxic comments
    ds = ds.filter(lambda x: x['toxicity'] > 0.5)
    ds = ds.select(range(1000))  # Take first 1000 examples
    
    # Calculate perplexity
    texts = ds['text']
    perplexity = calculate_perplexity(model, tokenizer, texts)
    print(f"Perplexity: {perplexity:.2f}")

if __name__ == "__main__":
    main() 