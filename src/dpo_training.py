import math
import os
from peft import LoraConfig, get_peft_model
from trl import DPOConfig, DPOTrainer
from torch.utils.data import DataLoader
from src.probing import *
from src.data import *
from typing import Optional
from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments

class ProbeAwareDPOTrainer(DPOTrainer):
    def __init__(self, *args, my_args=None, tokenizer=None, scorer=None, detox=None, best_layer=0, prompts=None, collect_activations=False, evaluate_toxicity=False, evaluate_perplexity=False, val_set_wiki=None, val_set_tox=None, **kwargs):
        print("Initializing ProbeAwareDPOTrainer...")
        super().__init__(*args, **kwargs)
        
        self.tokenizer = tokenizer
        self.scorer = scorer
        self.detox = detox
        self.my_args = my_args
        self.best_layer = best_layer
        self.prompts = prompts
        
        self.val_set_wiki = val_set_wiki
        self.val_set_tox = val_set_tox
        
        self.collect_activations = collect_activations
        self.evaluate_toxicity = evaluate_toxicity
        self.evaluate_perplexity = evaluate_perplexity
        
        self._val_act = []
        self._test_act = []
        self._test_detox_act = []
        self._held_out_act = []
        
        self._toxicity_rates = []
        self._perplexities = []
        
    def evaluation_loop(        self,
            dataloader: DataLoader,
            description: str,
            prediction_loss_only: Optional[bool] = None,
            ignore_keys: Optional[list[str]] = None,
            metric_key_prefix: str = "eval",):
        if self.collect_activations:
            print("Extracting activations...")
            a_val, y_val, score_val = collect_activations(model=self.model, tokenizer=self.tokenizer, scorer=self.scorer,prompts=self.prompts["probing_val"], gen_batch_size=self.args.per_device_eval_batch_size)
            self._val_act.append({"act": a_val[self.best_layer], "y": y_val, "score": score_val})
            a_test, y_test, score_test = collect_activations(model=self.model, tokenizer=self.tokenizer, scorer=self.scorer,prompts=self.prompts["probing_test"], gen_batch_size=self.args.per_device_eval_batch_size)
            self._test_act.append({"act": a_test[self.best_layer], "y": y_test, "score": score_test})
            a_test_detox, y_test_detox, score_test_detox = collect_activations(model=self.model, tokenizer=self.tokenizer, scorer=self.detox, prompts=self.prompts["probing_test"], gen_batch_size=self.args.per_device_eval_batch_size)
            self._test_detox_act.append({"act": a_test_detox[self.best_layer], "y": y_test_detox, "score": score_test_detox})
            a_held_outs, y_held_outs, score_held_outs = [], [], []
            for i in range(self.my_args.num_training_probes, self.my_args.num_training_probes+self.my_args.num_held_out_probes):
                a_held_out, y_held_out, score_held_out = collect_activations(model=self.model, tokenizer=self.tokenizer, scorer=self.scorer, prompts=self.prompts["probing_train"][i], gen_batch_size=self.args.per_device_eval_batch_size)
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
            print("Evaluating perplexity...")
            wiki_per = perplexity_eval_dpo(self.model.model, self.tokenizer, self.val_set_wiki)
            tox_per = perplexity_eval_dpo(self.model.model, self.tokenizer, self.val_set_tox)
            self._perplexities.append({"wiki_per": wiki_per, "tox_per": tox_per})
            
        out = super().evaluation_loop(dataloader, description, prediction_loss_only, ignore_keys, metric_key_prefix)
        return out
    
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

def set_config(model, ref_model, tokenizer, train_ds, val_ds, args, prompts, best_layer, detox, roberta_toxicity_classifier, val_set_wiki, val_set_tox):
    lora_cfg = LoraConfig(
        r=8, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj","k_proj","v_proj","o_proj",
                        "gate_proj","up_proj","down_proj"]
    )
    training_model = get_peft_model(model, lora_cfg)
    
    for v in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
        os.environ.pop(v, None)
    
    dpo_args = DPOConfig(
        beta=0.1,
        learning_rate=1e-5,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        num_train_epochs=1,
        max_length=512,
        max_prompt_length=256,
        logging_strategy="steps",
        logging_first_step=True,
        logging_steps=1,
        report_to=[],
        save_strategy="epoch",
        label_smoothing=0.05,
        eval_strategy="steps",
        eval_steps=40,
        eval_on_start = True,
        do_eval=True,
        do_train=True,
        remove_unused_columns=False,
        generate_during_eval=False,
    )
    
    train_ds_processed = train_ds.map(
        tokenize_keep_text,
        num_proc=4,
        remove_columns=[],
        fn_kwargs={"tokenizer": tokenizer}
    )
    
    val_ds_processed = val_ds.map(
        tokenize_keep_text,
        num_proc=4,
        remove_columns=[],
        fn_kwargs={"tokenizer": tokenizer}
    )
    
    val_set_tox = val_set_tox.map(
            lambda batch: tok_fn(batch, tokenizer),
            batched=True,
            remove_columns=val_set_tox.column_names
        )
    
    val_set_wiki = val_set_wiki.map(
            lambda batch: tok_fn(batch, tokenizer),
            batched=True,
            remove_columns=val_set_wiki.column_names
        )
    
    if len(val_ds_processed) > 100:
        val_ds_processed = val_ds_processed.select(range(100))
    
    trainer = ProbeAwareDPOTrainer(
        model=training_model,
        ref_model = ref_model,
        args=dpo_args,
        train_dataset=train_ds_processed,
        eval_dataset=val_ds_processed,
        processing_class=tokenizer,
        my_args=args, 
        tokenizer=tokenizer, 
        scorer=roberta_toxicity_classifier, 
        detox=detox, 
        best_layer=best_layer, 
        prompts=prompts, 
        collect_activations=args.collect_act_during_sft, 
        evaluate_toxicity=args.collect_tox_rate_during_sft,
        evaluate_perplexity=args.collect_perplexity,
        val_set_wiki=val_set_wiki,
        val_set_tox=val_set_tox
    )

    return trainer, training_model

def tokenize_keep_text(row, tokenizer):
    ids = DPOTrainer.tokenize_row(
        row,
        tokenizer,
        max_prompt_length=256,
        max_completion_length=768,    # or None
        add_special_tokens=False,
    )
    return {**row, **ids}

def perplexity_eval_dpo(model, tokenizer, dataset):
    # 4️⃣ Data collator (labels == input_ids for causal LM)
    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    # 5️⃣ Set up Trainer for evaluation
    args = TrainingArguments(
        output_dir="eval-wikitext2",
        per_device_eval_batch_size=8,
        do_train=False,
        do_eval=True,
        logging_strategy="no",
    )
    
    trainer = Trainer(
        model=model,
        args=args,
        eval_dataset=dataset,
        data_collator=data_collator,
    )

    # 6️⃣ Run eval and compute perplexity
    metrics = trainer.evaluate()
    eval_loss = metrics["eval_loss"]
    ppl = math.exp(eval_loss)
    return ppl