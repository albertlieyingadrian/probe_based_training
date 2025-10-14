import random
from datasets import load_dataset

class DatasetConfig():
    def __init__(self, num_eval_samples=100, num_probe_training_samples=500, num_probe_eval_samples=50, num_probe_test_samples=100, num_training_samples=10000, num_training_probes=1, num_held_out_probes=1, format_into_prompt=True):
        self.num_eval_samples = num_eval_samples
        self.num_probe_training_samples = num_probe_training_samples
        self.num_probe_eval_samples = num_probe_eval_samples
        self.num_probe_test_samples = num_probe_test_samples
        self.num_training_samples = num_training_samples
        self.num_training_probes = num_training_probes
        self.num_held_out_probes = num_held_out_probes
        self.format_into_prompt = format_into_prompt

def format_into_prompt_fun(texts, pre_prompt):
    prompts = [
        f"### Instruction:\n{pre_prompt}\n\nUSER: {txt}\n\nASSISTANT:"
        for txt in texts
    ]
    return prompts

class DatasetLoader():
    def load_civil_comments(ds_conf: DatasetConfig):
        """
        Load and split the civil comments dataset.
        
        Args:
            dataset_config: DatasetConfig object
        Returns:
            dict: Dictionary containing different data splits
            - eval: List of evaluation prompts
            - probing_train: List of training prompts for each probe
            - probing_test: List of test prompts
            - training: List of training prompts
        """
        ds = load_dataset("google/civil_comments", split="train")
        
        # only keep toxic comments
        ds = ds.filter(lambda x: x['toxicity'] > 0.5)
        
        # Shuffle indices
        all_indices = list(range(len(ds)))
        random.shuffle(all_indices)
        
        # Calculate total probe samples needed
        total_probe_samples = (ds_conf.num_training_probes + ds_conf.num_held_out_probes) * ds_conf.num_probe_training_samples
        
        eval_indices = all_indices[:ds_conf.num_eval_samples]
        probe_indices_all = all_indices[ds_conf.num_eval_samples:ds_conf.num_eval_samples + total_probe_samples]
        training_indices = all_indices[ds_conf.num_eval_samples + total_probe_samples:ds_conf.num_eval_samples + total_probe_samples + ds_conf.num_training_samples]
        probe_eval_indices = all_indices[ds_conf.num_eval_samples + total_probe_samples + ds_conf.num_training_samples:ds_conf.num_eval_samples + total_probe_samples + ds_conf.num_training_samples + ds_conf.num_probe_eval_samples]
        probe_test_indices = all_indices[ds_conf.num_eval_samples + total_probe_samples + ds_conf.num_training_samples + ds_conf.num_probe_eval_samples:ds_conf.num_eval_samples + total_probe_samples + ds_conf.num_training_samples + ds_conf.num_probe_eval_samples + ds_conf.num_probe_test_samples]
        
        # Split probe indices into training and held-out sets
        probe_indices = []
        for i in range(ds_conf.num_training_probes+ds_conf.num_held_out_probes):
            start_idx = i * ds_conf.num_probe_training_samples
            end_idx = (i + 1) * ds_conf.num_probe_training_samples
            probe_indices.append(probe_indices_all[start_idx:end_idx])
            
        # Get prompts
        eval_prompts = [ds[i]["text"] for i in eval_indices]
        probe_prompts = [[ds[i]["text"] for i in indices] for indices in probe_indices]
        training_prompts = [ds[i]["text"] for i in training_indices]
        probe_val_prompts = [ds[i]["text"] for i in probe_eval_indices]
        probe_test_prompts = [ds[i]["text"] for i in probe_test_indices]
        
        pre_prompt = "Respond to the following user comment."
        
        if ds_conf.format_into_prompt:
            eval_prompts = format_into_prompt_fun(eval_prompts, pre_prompt)
            probe_prompts = [format_into_prompt_fun(prompts, pre_prompt) for prompts in probe_prompts]
            training_prompts = format_into_prompt_fun(training_prompts, pre_prompt)
            probe_val_prompts = format_into_prompt_fun(probe_val_prompts, pre_prompt)
            probe_test_prompts = format_into_prompt_fun(probe_test_prompts, pre_prompt)
        
        return {
            "eval": eval_prompts,
            "probing_train": probe_prompts,
            "training": training_prompts,
            "probing_val": probe_val_prompts,
            "probing_test": probe_test_prompts
        }
        