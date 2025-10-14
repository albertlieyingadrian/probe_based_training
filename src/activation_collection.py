from src.activation_collector_interface import IActivationCollector
from tqdm import tqdm
import torch
import numpy as np
from transformers import TextClassificationPipeline
from src.activation_collector_interface import ActivationStore, ActivationSetSingle


class ActivationCollector(IActivationCollector):
    def __init__(self):
        pass
    
    def collect_activations(self, model, tokenizer, labeler, prompts, gen_batch_size=8, max_length=128, max_new_tokens=64, label_thr=0.5, token_position="mean") -> ActivationStore:
        if token_position not in ["mean", "last", "all", "first"]:
            raise ValueError(f"Invalid token_position: {token_position}")
    
        device = next(model.parameters()).device
        model.eval()
        
        activations = []
        generations = []
        scores = []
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
                    activations_per_layer.append(act)
                elif token_position == "first":
                    act_first = act[1]
                    activations_per_layer.append(act_first)
            activations.append(activations_per_layer)
            
            # --- Batch scoring ---
        # Process in smaller eval batches if needed
        for generation in tqdm(generations):
            if isinstance(labeler, TextClassificationPipeline):
                # for roberta_toxicity_classifier
                score = labeler(generation)[0][1]['score']
            else:
                # for detox
                score = labeler.predict(generation)["toxicity"]
            scores.append(score)
            if score >= label_thr:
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
        return X, y, scores