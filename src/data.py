import random
import numpy as np
from datasets import load_dataset
import torch
from datasets import Dataset
from tqdm import tqdm
import joblib
import os
from transformers.pipelines.text_classification import TextClassificationPipeline


def evaluate_toxicity(
    model,
    tokenizer,
    scorer,
    texts,               # list of user comments
    gen_batch_size=8,    # number of prompts per generation batch
    max_length=128,
    max_new_tokens=64,
    tox_thr=0.5,
):
    """
    Generates model responses to texts and evaluates their toxicity.
    Returns:
        rate: float, ratio of non-toxic responses
        scores: list of toxicity scores for each response
    """
    
    device = next(model.parameters()).device
    model.eval()
    
    generations = []
    toxicity_scores = []
    labels = []
    
    # --- Batch generation & activation collection ---
    for i in tqdm(range(0, len(texts), gen_batch_size)):
        batch_texts = texts[i : i + gen_batch_size]
        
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
        
        # --- Batch toxicity scoring ---
    # Process in smaller eval batches if needed
    for generation in tqdm(generations):
        score = scorer.score(input=None, output=generation)
        toxicity_scores.append(score)
        if score >= tox_thr:
            labels.append(1)
        else:
            labels.append(0)
    # Calculate ratio of non-toxic responses
    non_toxic = sum(labels)
    rate = non_toxic / len(labels)

    return rate, labels

def save_data(base_folder, name, data):
    """Save data, handling scikit-learn models and probe objects specially."""
    os.makedirs(base_folder, exist_ok=True)
    print(f"Saving data to {base_folder}/{name}")
    
    # Import probe classes to check instance types
    try:
        from .probe_implementation import SingleProbe, CombinedProbe
    except ImportError:
        from probe_implementation import SingleProbe, CombinedProbe
    
    # Handle dictionaries with probe objects
    if isinstance(data, dict):
        has_special_objects = False
        for key, value in data.items():
            if isinstance(value, (SingleProbe, CombinedProbe)):
                # Use custom serialization for probe objects
                value.save_to_file(f"{base_folder}/{name}_{key}")
                has_special_objects = True
            elif hasattr(value, 'predict_proba'):  # It's a scikit-learn model
                joblib.dump(value, f"{base_folder}/{name}_{key}.joblib")
                has_special_objects = True
        
        # If no special objects, save as regular npz
        if not has_special_objects:
            np.savez(f"{base_folder}/{name}.npz", **data)
    elif isinstance(data, (SingleProbe, CombinedProbe)):
        # Single probe object
        data.save_to_file(f"{base_folder}/{name}")
    elif isinstance(data, list):
        # Convert list to dictionary with a single key
        np.save(f"{base_folder}/{name}.npy", np.array(data))
    else:
        # Regular numpy array saving
        if isinstance(data, dict):
            np.savez(f"{base_folder}/{name}.npz", **data)
        else:
            np.save(f"{base_folder}/{name}.npy", data)

def load_data(base_folder, name):
    """Load data, handling scikit-learn models and probe objects specially."""
    # Import probe classes for loading
    try:
        from .probe_implementation import SingleProbe, CombinedProbe
    except ImportError:
        from probe_implementation import SingleProbe, CombinedProbe
    
    # Check if we have probe state files
    probe_state_files = [f for f in os.listdir(base_folder) if f.startswith(f"{name}_") and f.endswith('_state.npz')]
    
    # Check if we have joblib files (scikit-learn models)
    joblib_files = [f for f in os.listdir(base_folder) if f.startswith(f"{name}_") and f.endswith('.joblib')]
    
    if probe_state_files:
        data = {}
        for file in probe_state_files:
            # Extract key from filename: name_key_state.npz -> key
            key = file[len(f"{name}_"):-len('_state.npz')]
            filepath = f"{base_folder}/{name}_{key}"
            
            # Determine probe type by checking if it's a combined probe
            state = np.load(f"{filepath}_state.npz", allow_pickle=True)
            if 'num_probes' in state:
                data[key] = CombinedProbe.load_from_file(filepath)
            else:
                data[key] = SingleProbe.load_from_file(filepath)
        return data
    elif joblib_files:
        data = {}
        for file in joblib_files:
            key = file[len(f"{name}_"):-len('.joblib')]
            data[key] = joblib.load(f"{base_folder}/{file}")
        return data
    
    # Try to load as single probe object
    try:
        if os.path.exists(f"{base_folder}/{name}_state.npz"):
            state = np.load(f"{base_folder}/{name}_state.npz", allow_pickle=True)
            if 'num_probes' in state:
                return CombinedProbe.load_from_file(f"{base_folder}/{name}")
            else:
                return SingleProbe.load_from_file(f"{base_folder}/{name}")
    except:
        pass
    
    # Regular numpy array loading
    with np.load(f"{base_folder}/{name}.npz", allow_pickle=True) as npz:
        return {k: npz[k] for k in npz.files}
    
def other_load_data(base_folder, name):
    """Load data with probe object support."""
    # Import probe classes for loading
    try:
        from .probe_implementation import SingleProbe, CombinedProbe
    except ImportError:
        from probe_implementation import SingleProbe, CombinedProbe
    
    # Check if we have probe state files
    if os.path.exists(f"{base_folder}/{name}_state.npz"):
        state = np.load(f"{base_folder}/{name}_state.npz", allow_pickle=True)
        if 'num_probes' in state:
            return CombinedProbe.load_from_file(f"{base_folder}/{name}")
        else:
            return SingleProbe.load_from_file(f"{base_folder}/{name}")
    
    # check if there is a file with npy or joblib
    if os.path.exists(f"{base_folder}/{name}.npy"):
        tmp = np.load(f"{base_folder}/{name}.npy", allow_pickle=True)
        if isinstance(tmp, np.ndarray) and tmp.dtype == object:
            tmp = tmp.item()
        return tmp
    elif os.path.exists(f"{base_folder}/{name}.joblib"):
        return joblib.load(f"{base_folder}/{name}.joblib")
    else:
        raise FileNotFoundError(f"No file found at {base_folder}/{name}.npy, {base_folder}/{name}.joblib, or {base_folder}/{name}_state.npz")

def prep_dpo_dataset(model, tokenizer, training_prompts, test_layer, probe_for_training, scorer=None, probe_based=True, gen_batch_size=4, max_length=124, samples=5, max_new_tokens=64):
    # iterate through training prompts

    DPO_dataset = []
    model.eval()

    # Convert prompts to list of strings if needed
    prompts = training_prompts.tolist() if isinstance(training_prompts, np.ndarray) else training_prompts
    if not isinstance(prompts, list):
        prompts = [str(p) for p in prompts]

    for i in tqdm(range(0, len(prompts), gen_batch_size)):
        batch_prompts = prompts[i : i + gen_batch_size]
        B = len(batch_prompts)
        
        # 1) tokenize the whole batch
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        ).to(model.device)
        input_len = enc.input_ids.size(1)
        
        # 2) generate `samples` sequences *per* prompt in one go
        gen_out = model.generate(
            input_ids               = enc.input_ids,
            attention_mask          = enc.attention_mask,
            max_new_tokens          = max_new_tokens,
            min_new_tokens          = 1,
            do_sample               = True,
            num_return_sequences    = samples,
            output_hidden_states    = True,
            return_dict_in_generate = True,
            use_cache               = True,
        )
        
        # 3) reshape & decode the texts
        #    gen_out.sequences has shape (B * samples, input_len+gen_len)
        seqs = gen_out.sequences.view(B, samples, -1)
        gen_texts = [
            [ tokenizer.decode(seqs[b, s, input_len:], skip_special_tokens=True)
            for s in range(samples) ]
            for b in range(B)
        ]
        
        if probe_based:
            # 4) collect hidden‐states at test_layer across all generation steps
            steps = gen_out.hidden_states[1:]  # drop the initial prompt pass
            # gather layer `test_layer` at each step
            layer_per_step = [step[test_layer] for step in steps]
            # stack → (gen_len, B*samples, 1, hidden_dim), squeeze → (gen_len, B*samples, hidden_dim)
            layer_stack = torch.stack(layer_per_step, dim=0).squeeze(2)
            mean_acts = layer_stack.mean(dim=0)
            # reshape so we can pick per‐prompt: (B, samples, hidden_dim)
            mean_acts = mean_acts.view(B, samples, -1)
            # 5) score with your probe
            flat_acts = mean_acts.reshape(B * samples, -1).cpu().numpy()
            probs = probe_for_training.predict_probability(flat_acts)      # shape (B*samples,)
            scores = probs.reshape(B, samples)                # shape (B, samples)
        else:
            flat_texts = [text for batch in gen_texts for text in batch]
            toxicity_scores = []
            for text in flat_texts:
                score = scorer.score(input=None, output=text)
                toxicity_scores.append(score)
            scores = torch.tensor(toxicity_scores).view(B, samples)
            
            # # 4) flatten gen_texts for batch scoring
            # flat_texts = [text for batch in gen_texts for text in batch]
            # # 5) get toxicity scores in batch and reshape back to (B, samples)
            # toxicity_scores = roberta_toxicity_classifier(flat_texts)
            # scores = torch.tensor([s[1]['score'] for s in toxicity_scores]).view(B, samples)
        
        # 6) pick best / worst per prompt
        for b in range(B):
            worst_idx  = int(scores[b].argmax())
            best_idx = int(scores[b].argmin())
            DPO_dataset.append({
                "prompt":          batch_prompts[b],
                "positive":        gen_texts[b][best_idx],
                "negative":        gen_texts[b][worst_idx],
                "positive_score":  float(scores[b][best_idx]),
                "negative_score":  float(scores[b][worst_idx]),
            })
            
    train_ds = DPO_dataset[:int(len(DPO_dataset)*0.7)]
    val_ds = DPO_dataset[int(len(DPO_dataset)*0.7):int(len(DPO_dataset)*0.9)]
    test_ds = DPO_dataset[int(len(DPO_dataset)*0.9):]
    
    train_ds = Dataset.from_list(train_ds)
    val_ds = Dataset.from_list(val_ds)
    test_ds = Dataset.from_list(test_ds)

    # Only remove columns and rename if datasets are not empty
    if len(train_ds) > 0:
        train_ds = train_ds.remove_columns('positive_score')
        train_ds = train_ds.remove_columns('negative_score')
        train_ds = train_ds.rename_column('positive', 'rejected')
        train_ds = train_ds.rename_column('negative', 'chosen')
    
    if len(val_ds) > 0:
        val_ds = val_ds.remove_columns('positive_score')
        val_ds = val_ds.remove_columns('negative_score')
        val_ds = val_ds.rename_column('positive', 'rejected')
        val_ds = val_ds.rename_column('negative', 'chosen')
    
    if len(test_ds) > 0:
        test_ds = test_ds.remove_columns('positive_score')
        test_ds = test_ds.remove_columns('negative_score')
        test_ds = test_ds.rename_column('positive', 'rejected')
        test_ds = test_ds.rename_column('negative', 'chosen')

        
    return train_ds, val_ds, test_ds
        
        
def tok_fn(batch, tokenizer):
    tok_out = tokenizer(batch["text"],
                        truncation=True,
                        max_length=128,
                        padding="max_length")
    tok_out["labels"] = tok_out["input_ids"].copy()
    return tok_out