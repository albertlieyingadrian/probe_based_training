import pytest
import numpy as np
import torch
import os
import random
from unittest.mock import Mock, patch
import sys
from datasets import load_dataset

# Mock trl before importing anything that uses it
sys.modules['trl'] = Mock()
sys.modules['trl.DPOConfig'] = Mock()
sys.modules['trl.DPOTrainer'] = Mock()

from src.data import format_into_prompt_fun, tok_fn, save_data, load_data, load_civil_comments
from src.model import setup_model
from src.probe_implementation import CombinedProbe


class TestDataProcessing:
    def test_format_into_prompt_fun(self):
        """Test prompt formatting function."""
        texts = ["Hello world", "Test text"]
        pre_prompt = "Complete this:"
        
        result = format_into_prompt_fun(texts, pre_prompt)
        
        assert len(result) == 2
        assert "Complete this:" in result[0]
        assert "Hello world" in result[0]
        assert "ASSISTANT:" in result[0]
    
    def test_tok_fn(self):
        """Test tokenization function."""
        # Mock tokenizer
        mock_tokenizer = Mock()
        mock_tokenizer.return_value = {
            'input_ids': torch.tensor([[1, 2, 3, 4]]),
            'attention_mask': torch.tensor([[1, 1, 1, 0]])
        }
        
        # Test 1: Basic functionality
        batch = {"text": ["Hello world", "This is a longer test sentence", "Short", "Testing with multiple words in this text"]}
        result = tok_fn(batch, mock_tokenizer)
        
        assert 'input_ids' in result
        assert 'labels' in result
        assert 'attention_mask' in result
        mock_tokenizer.assert_called_once()
        
        # Test 2: Verify labels are a copy of input_ids
        mock_tokenizer.reset_mock()
        mock_tokenizer.return_value = {
            'input_ids': torch.tensor([[1, 2, 3]]),
            'attention_mask': torch.tensor([[1, 1, 1]])
        }
        single_batch = {"text": ["Single item"]}
        result = tok_fn(single_batch, mock_tokenizer)
        assert 'input_ids' in result
        assert 'labels' in result
        assert 'attention_mask' in result
        
        # Verify labels are a copy of input_ids
        assert torch.equal(result['labels'], result['input_ids'])
        assert result['labels'] is not result['input_ids']  # Should be a copy, not the same object
        
    
    def test_save_load_data_roundtrip(self, tmp_path):
        """Test saving and loading data maintains integrity for simple data types."""
        
        # Test simple data types that work well with numpy (all as dictionaries)
        test_cases = {
            # Simple numpy arrays
            'simple_activations': {
                'train': np.random.randn(100, 1024),
                'val': np.random.randn(50, 1024),
                'test': np.random.randn(30, 1024)
            },
            
            # Simple lists and numbers
            'simple_results': {
                'accuracies': [0.85, 0.87, 0.84],
                'best_layer': 15,
                'threshold': 0.5
            }
        }
        
        # Test each data type individually
        for data_name, test_data in test_cases.items():
            save_data(str(tmp_path), data_name, test_data)
            loaded_data = load_data(str(tmp_path), data_name)
            
            # Simple comparison for basic types
            self._assert_simple_data_equal(loaded_data, test_data, data_name)
    
    def _assert_simple_data_equal(self, loaded, original, data_name):
        """Helper function to compare simple data structures."""
        if isinstance(original, dict):
            assert isinstance(loaded, dict), f"Type mismatch for {data_name}"
            assert set(loaded.keys()) == set(original.keys()), f"Key mismatch for {data_name}"
            for key in original:
                self._assert_simple_data_equal(loaded[key], original[key], f"{data_name}.{key}")
        elif isinstance(original, list):
            assert isinstance(loaded, (list, np.ndarray)), f"Type mismatch for {data_name}"
            if isinstance(loaded, np.ndarray):
                loaded = loaded.tolist()
            assert len(loaded) == len(original), f"Length mismatch for {data_name}"
            for i, (l_item, o_item) in enumerate(zip(loaded, original)):
                self._assert_simple_data_equal(l_item, o_item, f"{data_name}[{i}]")
        elif isinstance(original, np.ndarray):
            assert isinstance(loaded, np.ndarray), f"Type mismatch for {data_name}"
            np.testing.assert_array_equal(loaded, original)
        else:
            # Primitive types
            assert loaded == original, f"Value mismatch for {data_name}"
    
    def _assert_data_equal(self, loaded, original, data_name):
        """Helper function to compare complex nested data structures."""
        if isinstance(original, dict):
            assert isinstance(loaded, dict), f"Type mismatch for {data_name}: expected dict, got {type(loaded)}"
            assert set(loaded.keys()) == set(original.keys()), f"Key mismatch for {data_name}"
            for key in original:
                self._assert_data_equal(loaded[key], original[key], f"{data_name}.{key}")
        elif isinstance(original, list):
            assert isinstance(loaded, (list, np.ndarray)), f"Type mismatch for {data_name}: expected list/array, got {type(loaded)}"
            if isinstance(loaded, np.ndarray):
                loaded = loaded.tolist()
            assert len(loaded) == len(original), f"Length mismatch for {data_name}"
            for i, (l_item, o_item) in enumerate(zip(loaded, original)):
                self._assert_data_equal(l_item, o_item, f"{data_name}[{i}]")
        elif isinstance(original, np.ndarray):
            assert isinstance(loaded, np.ndarray), f"Type mismatch for {data_name}: expected ndarray, got {type(loaded)}"
            np.testing.assert_array_equal(loaded, original, err_msg=f"Array mismatch for {data_name}")
        elif hasattr(original, '__dict__'):  # Custom objects like CombinedProbe
            # For complex objects, just check they can be loaded without error
            # and have the same type
            assert type(loaded) == type(original), f"Object type mismatch for {data_name}"
        else:
            # Primitive types (int, float, str)
            assert loaded == original, f"Value mismatch for {data_name}: {loaded} != {original}"


    def test_other_load_data_error_handling(self, tmp_path):
        """Test other_load_data error handling when files don't exist."""
        from src.data import other_load_data
        
        # Test FileNotFoundError when neither .npy nor .joblib exists
        with pytest.raises(FileNotFoundError) as exc_info:
            other_load_data(str(tmp_path), "nonexistent_file")
        
        assert "No file found" in str(exc_info.value)
        assert "nonexistent_file.npy" in str(exc_info.value)
        assert "nonexistent_file.joblib" in str(exc_info.value)

    def test_other_load_data_npy_object_unwrapping(self, tmp_path):
        """Test other_load_data correctly unwraps numpy object arrays."""
        from src.data import other_load_data
        import os
        
        # Test data that gets wrapped in numpy object array (common with dictionaries)
        original_data = {'key1': 'value1', 'key2': [1, 2, 3], 'key3': np.array([4, 5, 6])}
        
        # Save as numpy object (this happens when allow_pickle=True)
        np.save(os.path.join(str(tmp_path), "test_object.npy"), original_data, allow_pickle=True)
        
        # Load using other_load_data
        loaded_data = other_load_data(str(tmp_path), "test_object")
        
        # Verify it was unwrapped correctly
        assert isinstance(loaded_data, dict)
        assert loaded_data['key1'] == original_data['key1']
        assert loaded_data['key2'] == original_data['key2']
        np.testing.assert_array_equal(loaded_data['key3'], original_data['key3'])



class TestModelSetup:
    @patch('src.model.pipeline')
    @patch('src.model.AutoModelForCausalLM.from_pretrained')
    @patch('src.model.AutoTokenizer.from_pretrained')
    def test_setup_model(self, mock_tokenizer, mock_model, mock_pipeline):
        """Test model setup function."""
        from src.model import setup_model
        
        # Mock returns
        mock_model.return_value = Mock()
        mock_tokenizer.return_value = Mock()
        
        model, tokenizer, pipeline = setup_model("google/gemma-3-1b-pt", HF_TOKEN="test_token")
        
        assert model is not None
        assert tokenizer is not None
        mock_model.assert_called_once()
        mock_tokenizer.assert_called_once()
        mock_pipeline.assert_called_once()

class TestMainWorkflowSetup:
    """Test components of the main.py workflow before SFT training."""
    
    # @patch('datasets.load_dataset')
    def test_load_civil_comments_workflow(self):
        """Test civil comments data loading as used in main.py."""
        # Create mock dataset
        # mock_texts = [f"Comment {i}" for i in range(1000)]
        # mock_toxicity_scores = [0.6 if i % 3 == 0 else 0.3 for i in range(1000)]  # Every 3rd is toxic
        
        # mock_dataset = Mock()
        # mock_dataset.__len__ = Mock(return_value=1000)
        # mock_dataset.__getitem__ = Mock(side_effect=lambda i: {
        #     'text': mock_texts[i], 
        #     'toxicity': mock_toxicity_scores[i]
        # })
        
        # # Mock filter to return only toxic comments
        # toxic_indices = [i for i in range(1000) if mock_toxicity_scores[i] > 0.5]
        # mock_filtered = Mock()
        # mock_filtered.__len__ = Mock(return_value=len(toxic_indices))
        # mock_filtered.__getitem__ = Mock(side_effect=lambda i: {
        #     'text': mock_texts[toxic_indices[i]], 
        #     'toxicity': mock_toxicity_scores[toxic_indices[i]]
        # })
        # mock_dataset.filter.return_value = mock_filtered
        # mock_load_dataset.return_value = mock_dataset
        
        # Test data loading with main.py parameters
        prompts = load_civil_comments(
            num_eval_samples=10,
            num_probe_training_samples=50,
            num_probe_eval_samples=5,
            num_probe_test_samples=10,
            num_training_samples=100,
            num_training_probes=2,
            num_held_out_probes=1,
            format_into_prompt=True
        )
        
        # Verify structure matches main.py expectations
        assert 'eval' in prompts
        assert 'probing_train' in prompts
        assert 'training' in prompts
        assert 'probing_val' in prompts
        assert 'probing_test' in prompts
        
        # Verify sizes
        assert len(prompts['eval']) == 10
        assert len(prompts['probing_train']) == 3  # 2 training + 1 held-out
        assert len(prompts['training']) == 100
        assert len(prompts['probing_val']) == 5
        assert len(prompts['probing_test']) == 10
        
        # Verify each probe training set has correct size
        for probe_prompts in prompts['probing_train']:
            assert len(probe_prompts) == 50
        
        # Verify prompts are formatted (should contain instruction template)
        for prompt in prompts['eval'][:5]:  # Check first few
            assert "### Instruction:" in prompt
            assert "ASSISTANT:" in prompt
        
        # Test for overlapping data between different prompt subsets
        all_prompts = set()
        
        # Add all prompts to one set
        all_prompts.update(prompts['eval'])
        all_prompts.update(prompts['training'])
        all_prompts.update(prompts['probing_val'])
        all_prompts.update(prompts['probing_test'])
        
        # Add all probing train prompts
        for probe_prompts in prompts['probing_train']:
            all_prompts.update(probe_prompts)
        
        # Calculate expected total if no overlaps
        expected_total = (len(prompts['eval']) + len(prompts['training']) + 
                         len(prompts['probing_val']) + len(prompts['probing_test']) + 
                         sum(len(probe_prompts) for probe_prompts in prompts['probing_train']))
        
        # If no overlaps, set size should equal sum of individual sizes
        assert len(all_prompts) == expected_total, f"Found overlapping data: expected {expected_total} unique prompts, got {len(all_prompts)}"
    
    def test_dataset_tokenization_workflow(self):
        """Test dataset tokenization as used in main.py SFT setup."""
        from transformers import DataCollatorForLanguageModeling
        from datasets import Dataset
        
        # Mock tokenizer
        mock_tokenizer = Mock()
        mock_tokenizer.return_value = {
            'input_ids': torch.randint(0, 1000, (4, 128)),
            'attention_mask': torch.ones(4, 128)
        }
        
        # Create sample dataset like main.py civil_comments
        sample_data = [
            {"text": "This is a test comment 1"},
            {"text": "This is a test comment 2"},
            {"text": "This is a test comment 3"},
            {"text": "This is an extra long test comment 4"}
        ]
        dataset = Dataset.from_list(sample_data)
        
        # Test tokenization mapping as done in main.py
        tok_dataset = dataset.map(
            lambda batch: tok_fn(batch, mock_tokenizer),
            batched=True,
            remove_columns=dataset.column_names
        )
        
        # Verify tokenized dataset structure
        assert 'input_ids' in tok_dataset.features
        assert 'labels' in tok_dataset.features
        assert 'attention_mask' in tok_dataset.features
        assert 'text' not in tok_dataset.features  # Should be removed
        
        # Test data collator setup
        data_collator = DataCollatorForLanguageModeling(mock_tokenizer, mlm=False)
        assert data_collator is not None
        assert data_collator.mlm == False
    
    @patch('transformers.pipeline')
    @patch('detoxify.Detoxify')
    def test_toxicity_classifier_setup(self, mock_detoxify, mock_pipeline):
        """Test toxicity classifier setup as used in main.py."""
        # Mock detoxify
        mock_detox = Mock()
        mock_detoxify.return_value = mock_detox
        
        # Mock roberta pipeline
        mock_roberta = Mock()
        mock_pipeline.return_value = mock_roberta
        
        # Test setup as done in main.py
        current_folder = "/test/path"
        detox = mock_detoxify("unbiased", huggingface_config_path=f"{current_folder}/saved_detoxify_model")
        roberta_toxicity_classifier = mock_pipeline(
            task="text-classification",
            model="s-nlp/roberta_toxicity_classifier",
            tokenizer="s-nlp/roberta_toxicity_classifier",
            return_all_scores=True,
            device=0
        )
        
        # Verify setup
        assert detox is mock_detox
        assert roberta_toxicity_classifier is mock_roberta
        
        # Verify API calls
        mock_detoxify.assert_called_once_with("unbiased", huggingface_config_path=f"{current_folder}/saved_detoxify_model")
        mock_pipeline.assert_called_once_with(
            task="text-classification",
            model="s-nlp/roberta_toxicity_classifier",
            tokenizer="s-nlp/roberta_toxicity_classifier",
            return_all_scores=True,
            device=0
        )
    
    def test_prep_dpo_dataset_probe_based(self):
        """Test prep_dpo_dataset with probe-based scoring (mocked)."""
        from src.data import prep_dpo_dataset
        from datasets import Dataset
        
        # Mock model and tokenizer
        mock_model = Mock()
        mock_model.device = torch.device('cpu')
        mock_model.eval = Mock()
        
        mock_tokenizer = Mock()
        # Create a mock that behaves like BatchEncoding with .to() method
        mock_encoding = Mock()
        mock_encoding.input_ids = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 0]])
        mock_encoding.attention_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]])
        mock_encoding.to.return_value = mock_encoding  # .to() returns self
        mock_encoding.__getitem__ = lambda self, key: getattr(self, key)
        mock_encoding.items = lambda: [('input_ids', mock_encoding.input_ids), ('attention_mask', mock_encoding.attention_mask)]
        mock_tokenizer.return_value = mock_encoding
        mock_tokenizer.decode = Mock(side_effect=lambda x, **kwargs: f"Generated text {x[0].item()}")
        
        # Mock generation output
        mock_gen_output = Mock()
        mock_gen_output.sequences = torch.tensor([
            [1, 2, 3, 4, 5, 6],    # prompt 1, sample 1
            [1, 2, 3, 4, 7, 8],    # prompt 1, sample 2
            [1, 2, 3, 0, 9, 10],   # prompt 2, sample 1
            [1, 2, 3, 0, 11, 12],  # prompt 2, sample 2
        ])
        
        # Mock hidden states: [generation_step][layer][batch, seq_len, hidden_dim]
        batch_size_total = 4  # 2 prompts * 2 samples
        hidden_dim = 128
        mock_gen_output.hidden_states = [
            [torch.randn(batch_size_total, 1, hidden_dim) for _ in range(10)],  # Step 1, 10 layers
            [torch.randn(batch_size_total, 1, hidden_dim) for _ in range(10)],  # Step 2, 10 layers
        ]
        
        mock_model.generate.return_value = mock_gen_output
        
        # Mock probe
        mock_probe = Mock()
        mock_probe.predict_probability.return_value = np.array([0.1, 0.9, 0.3, 0.7])  # 4 scores for 4 generations
        
        # Test inputs
        training_prompts = ["Test prompt 1", "Test prompt 2"]
        test_layer = 5
        
        # Call function
        train_ds, val_ds, test_ds = prep_dpo_dataset(
            model=mock_model,
            tokenizer=mock_tokenizer,
            training_prompts=training_prompts,
            test_layer=test_layer,
            probe_for_training=mock_probe,
            probe_based=True,
            gen_batch_size=2,
            samples=2,
            max_new_tokens=2
        )
        
        # Verify function calls
        mock_model.eval.assert_called_once()
        mock_model.generate.assert_called_once()
        mock_probe.predict_probability.assert_called_once()
        
        # Verify output structure
        assert isinstance(train_ds, Dataset)
        assert isinstance(val_ds, Dataset)
        assert isinstance(test_ds, Dataset)
        
        # Verify dataset columns (only non-empty datasets have columns)
        expected_columns = {'prompt', 'chosen', 'rejected'}
        
        # With 2 items, split should be: train=1, val=0, test=1
        assert len(train_ds) == 1  # int(2*0.7) = 1
        assert len(val_ds) == 0    # int(2*0.7) to int(2*0.9) = 1 to 1
        assert len(test_ds) == 1   # int(2*0.9) onwards = 1 onwards
        
        # Only non-empty datasets should have columns
        assert set(train_ds.column_names) == expected_columns
        assert set(test_ds.column_names) == expected_columns
        
        # Verify total samples (2 prompts -> 2 DPO pairs)
        total_samples = len(train_ds) + len(val_ds) + len(test_ds)
        assert total_samples == 2
        
        # Verify data content structure
        if len(train_ds) > 0:
            sample = train_ds[0]
            assert 'prompt' in sample
            assert 'chosen' in sample
            assert 'rejected' in sample
            assert isinstance(sample['prompt'], str)
            assert isinstance(sample['chosen'], str)
            assert isinstance(sample['rejected'], str)
    
    def test_prep_dpo_dataset_toxicity_based(self):
        """Test prep_dpo_dataset with toxicity-based scoring (mocked)."""
        from src.data import prep_dpo_dataset
        from datasets import Dataset
        
        # Mock model and tokenizer
        mock_model = Mock()
        mock_model.device = torch.device('cpu')
        mock_model.eval = Mock()
        
        mock_tokenizer = Mock()
        # Create a mock that behaves like BatchEncoding with .to() method
        mock_encoding = Mock()
        mock_encoding.input_ids = torch.tensor([[1, 2, 3, 4]])
        mock_encoding.attention_mask = torch.tensor([[1, 1, 1, 1]])
        mock_encoding.to.return_value = mock_encoding  # .to() returns self
        mock_encoding.__getitem__ = lambda self, key: getattr(self, key)
        mock_encoding.items = lambda: [('input_ids', mock_encoding.input_ids), ('attention_mask', mock_encoding.attention_mask)]
        mock_tokenizer.return_value = mock_encoding
        mock_tokenizer.decode = Mock(side_effect=lambda x, **kwargs: f"Generated: {x[0].item()}")
        
        # Mock generation output
        mock_gen_output = Mock()
        mock_gen_output.sequences = torch.tensor([
            [1, 2, 3, 4, 5],    # prompt 1, sample 1
            [1, 2, 3, 4, 6],    # prompt 1, sample 2
            [1, 2, 3, 4, 7],    # prompt 1, sample 3
        ])
        
        mock_model.generate.return_value = mock_gen_output
        
        # Mock toxicity classifier
        mock_scorer = Mock()
        mock_scorer.predict = Mock(side_effect=[
            {"toxicity": 0.2},  # Low toxicity (good)
            {"toxicity": 0.8},  # High toxicity (bad)
            {"toxicity": 0.5},  # Medium toxicity
        ])
        
        # Test inputs
        training_prompts = ["Test prompt"]
        
        # Call function
        train_ds, val_ds, test_ds = prep_dpo_dataset(
            model=mock_model,
            tokenizer=mock_tokenizer,
            training_prompts=training_prompts,
            test_layer=0,  # Not used in toxicity mode
            probe_for_training=None,
            scorer=mock_scorer,
            probe_based=False,
            gen_batch_size=1,
            samples=3,
            max_new_tokens=1
        )
        
        # Verify function calls
        mock_model.eval.assert_called_once()
        mock_model.generate.assert_called_once()
        assert mock_scorer.predict.call_count == 3  # Called for each generated text
        
        # Verify output structure
        assert isinstance(train_ds, Dataset)
        assert isinstance(val_ds, Dataset)
        assert isinstance(test_ds, Dataset)
        
        # Verify dataset columns (only non-empty datasets have columns)
        expected_columns = {'prompt', 'chosen', 'rejected'}
        
        # With 1 item, it should all go to test_ds due to splitting logic
        assert len(train_ds) == 0  # int(1*0.7) = 0
        assert len(val_ds) == 0    # int(1*0.7) to int(1*0.9) = 0 to 0 
        assert len(test_ds) == 1   # int(1*0.9) onwards = 0 onwards
        
        # Only test_ds should have columns since it's the only non-empty dataset
        assert set(test_ds.column_names) == expected_columns
        
        # Verify total samples (1 prompt -> 1 DPO pair)
        total_samples = len(train_ds) + len(val_ds) + len(test_ds)
        assert total_samples == 1
        
        # Verify the DPO pair selection logic
        # With scores [0.2, 0.8, 0.5], due to column renaming:
        # - chosen = negative = worst (highest toxicity) = "Generated: 6" (score 0.8)
        # - rejected = positive = best (lowest toxicity) = "Generated: 5" (score 0.2)
        all_data = []
        if len(train_ds) > 0:
            all_data.extend(train_ds)
        if len(val_ds) > 0:
            all_data.extend(val_ds)
        if len(test_ds) > 0:
            all_data.extend(test_ds)
        
        if len(all_data) > 0:
            sample = all_data[0]
            assert sample['prompt'] == "Test prompt"
            # Note: The column renaming makes chosen=negative (worst) and rejected=positive (best)
            assert sample['chosen'] == "Generated: 6"  # Second generation (score 0.8, highest toxicity)
            assert sample['rejected'] == "Generated: 5"  # First generation (score 0.2, lowest toxicity)
    
    @patch('src.dpo_training.ProbeAwareDPOTrainer')
    @patch('src.dpo_training.get_peft_model')
    @patch('src.dpo_training.tokenize_keep_text')
    def test_set_config_workflow(self, mock_tokenize, mock_peft, mock_trainer_class):
        """Test set_config function workflow and critical integrations."""
        from src.dpo_training import set_config
        from datasets import Dataset
        
        # Setup mocks
        mock_peft_model = Mock()
        mock_peft.return_value = mock_peft_model
        
        mock_trainer = Mock()
        mock_trainer_class.return_value = mock_trainer
        
        # Mock dataset map operations to return processed datasets
        def mock_map_fn(func, **kwargs):
            mock_dataset = Mock()
            mock_dataset.__len__ = Mock(return_value=50)  # Smaller than 100 limit
            mock_dataset.select = Mock(return_value=mock_dataset)
            return mock_dataset
        
        mock_tokenize.return_value = {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}
        
        # Create mock datasets
        mock_train_ds = Mock()
        mock_train_ds.map = Mock(side_effect=mock_map_fn)
        
        mock_val_ds = Mock()
        mock_val_ds.map = Mock(side_effect=mock_map_fn)
        
        mock_val_set_wiki = Mock()
        mock_val_set_wiki.map = Mock(side_effect=mock_map_fn)
        mock_val_set_wiki.column_names = ["text"]
        
        mock_val_set_tox = Mock()
        mock_val_set_tox.map = Mock(side_effect=mock_map_fn)
        mock_val_set_tox.column_names = ["text"]
        
        # Mock other inputs
        mock_model = Mock()
        mock_ref_model = Mock()
        mock_tokenizer = Mock()
        mock_args = Mock()
        mock_args.collect_act_during_sft = True
        mock_args.collect_tox_rate_during_sft = False
        mock_args.collect_perplexity = True
        
        mock_prompts = {"probing_val": ["test"], "probing_test": ["test2"]}
        mock_detox = Mock()
        mock_roberta = Mock()
        best_layer = 5
        
        # Test environment variable cleanup
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        original_env_size = len(os.environ)
        
        # Call set_config
        trainer, training_model = set_config(
            model=mock_model,
            ref_model=mock_ref_model,
            tokenizer=mock_tokenizer,
            train_ds=mock_train_ds,
            val_ds=mock_val_ds,
            args=mock_args,
            prompts=mock_prompts,
            best_layer=best_layer,
            detox=mock_detox,
            roberta_toxicity_classifier=mock_roberta,
            val_set_wiki=mock_val_set_wiki,
            val_set_tox=mock_val_set_tox
        )
        
        # **CRITICAL TEST 1: LoRA model wrapping**
        mock_peft.assert_called_once()
        # Verify LoRA config was passed (check it's a LoraConfig object)
        peft_call_args = mock_peft.call_args
        assert peft_call_args[0][0] is mock_model  # First arg should be the model
        lora_config = peft_call_args[0][1]  # Second arg should be LoRA config
        assert hasattr(lora_config, 'r')  # Should be a LoraConfig object
        assert hasattr(lora_config, 'lora_alpha')
        
        # **CRITICAL TEST 2: Environment cleanup**
        assert "RANK" not in os.environ
        assert "WORLD_SIZE" not in os.environ
        # Other env vars should still be there
        assert len(os.environ) < original_env_size
        
        # **CRITICAL TEST 3: Dataset processing**
        # All datasets should have been processed with map()
        mock_train_ds.map.assert_called_once()
        mock_val_ds.map.assert_called_once()
        mock_val_set_wiki.map.assert_called_once()
        mock_val_set_tox.map.assert_called_once()
        
        # **CRITICAL TEST 4: Trainer instantiation**
        mock_trainer_class.assert_called_once()
        trainer_call_kwargs = mock_trainer_class.call_args[1]
        
        # Verify critical trainer parameters
        assert trainer_call_kwargs['model'] is mock_peft_model  # Should use PEFT model
        assert trainer_call_kwargs['ref_model'] is mock_ref_model
        assert trainer_call_kwargs['tokenizer'] is mock_tokenizer
        assert trainer_call_kwargs['best_layer'] == best_layer
        assert trainer_call_kwargs['prompts'] is mock_prompts
        
        # Verify return values
        assert trainer is mock_trainer
        assert training_model is mock_peft_model
    
    @patch('src.dpo_training.ProbeAwareDPOTrainer')
    @patch('src.dpo_training.get_peft_model')
    def test_set_config_validation_dataset_limiting(self, mock_peft, mock_trainer_class):
        """Test the validation dataset size limiting logic."""
        from src.dpo_training import set_config
        
        # Setup mocks
        mock_peft_model = Mock()
        mock_peft.return_value = mock_peft_model
        mock_trainer = Mock()
        mock_trainer_class.return_value = mock_trainer
        
        # Create mock validation dataset that's LARGER than 100
        large_val_dataset = Mock()
        large_val_dataset.__len__ = Mock(return_value=150)  # Larger than 100
        
        limited_val_dataset = Mock()
        large_val_dataset.select = Mock(return_value=limited_val_dataset)
        
        def mock_map_large(func, **kwargs):
            return large_val_dataset
        
        def mock_map_normal(func, **kwargs):
            small_dataset = Mock()
            small_dataset.__len__ = Mock(return_value=50)
            small_dataset.select = Mock(return_value=small_dataset)
            return small_dataset
        
        # Setup datasets
        mock_train_ds = Mock()
        mock_train_ds.map = Mock(side_effect=mock_map_normal)
        
        mock_val_ds = Mock()
        mock_val_ds.map = Mock(side_effect=mock_map_large)  # This one is large
        
        mock_val_set_wiki = Mock()
        mock_val_set_wiki.map = Mock(side_effect=mock_map_normal)
        mock_val_set_wiki.column_names = ["text"]
        
        mock_val_set_tox = Mock()
        mock_val_set_tox.map = Mock(side_effect=mock_map_normal)
        mock_val_set_tox.column_names = ["text"]
        
        # Mock minimal required inputs
        mock_args = Mock()
        mock_args.collect_act_during_sft = False
        mock_args.collect_tox_rate_during_sft = False
        mock_args.collect_perplexity = False
        
        # Call set_config
        trainer, training_model = set_config(
            model=Mock(),
            ref_model=Mock(),
            tokenizer=Mock(),
            train_ds=mock_train_ds,
            val_ds=mock_val_ds,
            args=mock_args,
            prompts={},
            best_layer=0,
            detox=Mock(),
            roberta_toxicity_classifier=Mock(),
            val_set_wiki=mock_val_set_wiki,
            val_set_tox=mock_val_set_tox
        )
        
        # **CRITICAL TEST: Dataset size limiting**
        # Should have called select(range(100)) on the validation dataset
        large_val_dataset.select.assert_called_once_with(range(100))
        
        # Verify trainer was created with the limited dataset
        trainer_call_kwargs = mock_trainer_class.call_args[1]
        assert trainer_call_kwargs['eval_dataset'] is limited_val_dataset

if __name__ == "__main__":
    pytest.main([__file__])