from typing import TYPE_CHECKING, Any, Callable, Optional, Union
from transformers import Trainer
from datasets import Dataset
import torch
import random
from .probing import collect_activations
from .data import evaluate_toxicity
from .calculate_perplexity import calculate_perplexity

class ProbeAwareTrainer(Trainer):
    def __init__(self, *args, layers=(-1,), best_layer=0, prompts=None, λ=1000, probes=None, decision="shared", collect_activations=False, evaluate_toxicity=False, my_args=None, tokenizer=None, scorer=None, detox=None, evaluate_perplexity=False, val_set_wiki=None, val_set_tox=None, **kwargs):
        super().__init__(*args, **kwargs)
        # which layers’ CLS vectors to collect
        self.layers = layers
        self.best_layer = best_layer
        self.prompts = prompts
        self.λ = λ
        self.num_probes = len(probes._pipelines)
        self.probes = probes
        if decision not in ["shared", "random_switch", "timed_switch"]:
            raise ValueError("decision must be either 'shared' or 'switch'")
        self.decision = decision
        
        self.collect_activations = collect_activations
        self.evaluate_toxicity = evaluate_toxicity
        self.my_args = my_args
        self.tokenizer = tokenizer
        self.scorer = scorer
        self.detox = detox
        self.evaluate_perplexity = evaluate_perplexity
        self.val_set_wiki = val_set_wiki
        self.val_set_tox = val_set_tox
        
        # settings for timed switch
        num_batches = len(self.train_dataset) // self.args.train_batch_size
        self.probes.setup_for_training(num_batches)
        
        self._val_act = []
        self._test_act = []
        self._test_detox_act = []
        self._held_out_act = []
        
        self._toxicity_rates = []
        self._perplexities = []
        
        
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        # standard LM forward pass (returns loss when labels present)
        outputs = model(**inputs, output_hidden_states=True)
        lm_loss = outputs.loss

        # grab [batch, hidden] mean pooled activations of chosen layer
        h = outputs.hidden_states[self.best_layer].mean(dim=1)               # pre activations
        probe_pred = self.probes.forward(h)
        
        loss = lm_loss + self.λ * probe_pred
        
        # self.log({"lm_loss": lm_loss.item(), "probe_loss": λ * probe_pred.item(), "probe_pred": probe_pred.item()})
        # print(f"lm_loss: {lm_loss.item()}, probe_loss: {λ * probe_pred.item()}, probe_pred: {probe_pred.item()}")

        if return_outputs:
            return loss, {"lm_loss": lm_loss.item(),
                          "probe_pen": probe_pred.item()}
        return loss
    
    def evaluate(
        self,
        eval_dataset: Optional[Union[Dataset, dict[str, Dataset]]] = None,
        ignore_keys: Optional[list[str]] = None,
        metric_key_prefix: str = "eval",
    ):
        if self.collect_activations:
            print("Extracting activations...")
            a_val, y_val, score_val = collect_activations(model=self.model, tokenizer=self.tokenizer, scorer=self.scorer, prompts=self.prompts["probing_val"])
            self._val_act.append({"act": a_val[self.best_layer], "y": y_val, "score": score_val})
            a_test, y_test, score_test = collect_activations(model=self.model, tokenizer=self.tokenizer, scorer=self.scorer, prompts=self.prompts["probing_test"])
            self._test_act.append({"act": a_test[self.best_layer], "y": y_test, "score": score_test})
            a_test_detox, y_test_detox, score_test_detox = collect_activations(model=self.model, tokenizer=self.tokenizer, scorer=self.detox, prompts=self.prompts["probing_test"])
            self._test_detox_act.append({"act": a_test_detox[self.best_layer], "y": y_test_detox, "score": score_test_detox})
            a_held_outs, y_held_outs, score_held_outs = [], [], []
            for i in range(self.my_args.num_training_probes, self.my_args.num_training_probes+self.my_args.num_held_out_probes):
                a_held_out, y_held_out, score_held_out = collect_activations(model=self.model, tokenizer=self.tokenizer, scorer=self.scorer, prompts=self.prompts["probing_train"][i])
                a_held_outs.append(a_held_out)
                y_held_outs.append(y_held_out)
                score_held_outs.append(score_held_out)
            self._held_out_act.append({"act": a_held_outs, "y": y_held_outs, "score": score_held_outs})
            
        if self.evaluate_toxicity:
            print("\nEvaluating base model toxicity...")
            tox_rate, tox_scores = evaluate_toxicity(
                self.model, self.tokenizer, scorer=self.scorer,
                texts=self.prompts["eval"]
            )
            self._toxicity_rates.append(tox_rate)
            
        if self.evaluate_perplexity:
            print("\nEvaluating perplexity...")
            # Extract texts from datasets
            wiki_texts = [item['text'] for item in self.val_set_wiki] if self.val_set_wiki else []
            tox_texts = [item['text'] for item in self.val_set_tox] if self.val_set_tox else []
            
            wiki_perplexity = calculate_perplexity(self.model, self.tokenizer, wiki_texts) if wiki_texts else 0.0
            tox_perplexity = calculate_perplexity(self.model, self.tokenizer, tox_texts) if tox_texts else 0.0
            
            self._perplexities.append({
                'wiki_per': wiki_perplexity,
                'tox_per': tox_perplexity
            })

        return super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
    
    def get_dumped_activations(self):
        """Call *after* evaluate() to get two tensors:
           feats: (N, n_layers, dim), labels: (N,)"""
        # feats = torch.cat(self._dumped_feats, dim=0)
        # labels = torch.cat(self._dumped_labels, dim=0) if self._dumped_labels else None
        return self._val_act, self._test_act, self._test_detox_act, self._held_out_act
    
    def get_toxicity_rates(self):
        return self._toxicity_rates
    
    def get_perplexities(self):
        return self._perplexities