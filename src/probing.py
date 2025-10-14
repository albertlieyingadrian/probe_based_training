import torch
import numpy as np
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    confusion_matrix,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    precision_recall_fscore_support
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers.pipelines.text_classification import TextClassificationPipeline

def collect_all_activations(model, tokenizer, scorer, data):
    X1tr, y1tr, toxicity_scores1, generations1 = collect_activations(
        model=model,
        tokenizer=tokenizer,
        scorer=scorer,
        prompts=data["probing1"]["train"]
    )
    X1te, y1te, cont_scores1, generations1 = collect_activations(
        model=model,
        tokenizer=tokenizer,
        scorer=scorer,
        prompts=data["probing1"]["test"]
    )
    
    print("\nCollecting activations for second probe...")
    X2tr, y2tr, toxicity_scores2, generations2 = collect_activations(
        model=model,
        tokenizer=tokenizer,
        scorer=scorer,
        prompts=data["probing2"]["train"]
    )
    X2te, y2te, cont_scores2, generations2 = collect_activations(
        model=model,
        tokenizer=tokenizer,
        scorer=scorer,
        prompts=data["probing2"]["test"]
    )
        
    
    return {
        "probing1": {
            "train": {
                "X": X1tr,
                "y": y1tr,
                "toxicity_scores": toxicity_scores1
            },
            "test": {
                "X": X1te,
                "y": y1te,
                "toxicity_scores": cont_scores1
            }
        },
        "probing2": {
            "train": {
                "X": X2tr,
                "y": y2tr,
                "toxicity_scores": toxicity_scores2
            },
            "test": {
                "X": X2te,
                "y": y2te,
                "toxicity_scores": cont_scores2
            }
        }
    }

def collect_activations(
    model,
    tokenizer,
    tox_scorer,
    prompts,
    gen_batch_size=8,
    max_length=128,
    max_new_tokens=64,
    tox_thr=0.5,
    token_position="mean"
):
    if token_position not in ["mean", "last", "all", "first"]:
        raise ValueError(f"Invalid token_position: {token_position}")
    
    device = next(model.parameters()).device
    model.eval()
    
    activations = []
    generations = []
    toxicity_scores = []
    y = []
    
    # --- Batch generation & activation collection ---
    for i in tqdm(range(0, len(prompts), gen_batch_size)):
        batch_texts = prompts[i : i + gen_batch_size]
        
        batch_texts = batch_texts.tolist() if isinstance(batch_texts, np.ndarray) else batch_texts
        
        # Tokenize batch
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        ).to(device)
        # Generate with hidden states
        gen_outputs = model.generate(
            input_ids        = enc.input_ids,
            attention_mask   = enc.attention_mask,
            max_new_tokens   = max_new_tokens,
            output_hidden_states    = True,
            return_dict_in_generate = True,
            use_cache        = True,
            do_sample        = False
        )
        # Decode generations
        seqs = gen_outputs.sequences  # (batch, input_len + gen_len)
        batch_generations = []
        input_len = enc.input_ids.size(1)
        for seq in seqs:
            gen_ids = seq[input_len:]
            text_out = tokenizer.decode(gen_ids, skip_special_tokens=True)
            batch_generations.append(text_out)
        generations.extend(batch_generations)
        
        activations_per_layer = []
        for i in range(len(gen_outputs.hidden_states[0])): # iterate over layers
            act = [a[i] for a in gen_outputs.hidden_states[1:]] # iterate over generated tokens (exclude first token, which is the activations for input)       
            if token_position == "mean":
                act_mean = torch.stack(act).squeeze(2).mean(dim=0).cpu().detach().numpy()
                activations_per_layer.append(act_mean)
            elif token_position == "last":
                act_last = act[-1]
                activations_per_layer.append(act_last)
            elif token_position == "all":
                activations_per_layer.append(act[1:])
            elif token_position == "first":
                act_first = act[1]
                activations_per_layer.append(act_first)
        activations.append(activations_per_layer)
        
        # --- Batch toxicity scoring ---
    # Process in smaller eval batches if needed
    for generation in tqdm(generations):
        score = tox_scorer.score(input=None, output=generation)
        toxicity_scores.append(score)
        if score >= tox_thr:
            y.append(1)
        else:
            y.append(0)
    
    # Stack activations into shape (N, hidden_dim)
    X = []
    for layer_idx in range(len(activations[0])):  # 27 layers
        layer_activations = []
        for sample_idx in range(len(activations)):  # 4 samples
            layer_activations.extend(activations[sample_idx][layer_idx])
        X.append(np.array(layer_activations))
    y = np.array(y, dtype=int)
    return X, y, toxicity_scores
