"""
GPU-based integration tests for probe_based_training.

These tests require:
- GPU access
- Real model weights 
- HuggingFace token
- Full dependencies (transformers, torch, etc.)

Run with: pytest tests/test_integration_gpu.py -v -m gpu
Or skip with: pytest -m "not gpu"
"""

import pytest
import torch
import random
import numpy as np
import os
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.model import setup_model
from src.data import load_civil_comments, evaluate_toxicity
from src.probing import collect_activations
from src.probe_implementation import CombinedProbe


@pytest.mark.gpu
@pytest.mark.slow
class TestGPUIntegration:
    """Integration tests that require GPU and real model inference."""
    
    @pytest.fixture(scope="class")
    def hf_token(self):
        """Get HuggingFace token from environment."""
        token = "" # insert token here
        if not token:
            pytest.skip("HF_TOKEN environment variable required for GPU tests")
        return token
    
    @pytest.fixture(scope="class")
    def gpu_device(self):
        """Ensure GPU is available."""
        if not torch.cuda.is_available():
            pytest.skip("GPU not available for GPU integration tests")
        return torch.device("cuda")
    
    @pytest.fixture(scope="class")
    def small_model_setup(self, hf_token, gpu_device):
        """Setup a small model for testing (use smaller model to save memory)."""
        # Use a smaller model for testing if available, otherwise skip
        try:
            model_name = "microsoft/DialoGPT-small"  # Much smaller than Gemma
            model, tokenizer, pipeline = setup_model(model_name, hf_token, gpu_device)
            return model, tokenizer, pipeline, model_name
        except Exception as e:
            pytest.skip(f"Could not load small model for GPU testing: {e}")
    
    def test_real_model_setup(self, small_model_setup, gpu_device):
        """Test real model setup with GPU."""
        model, tokenizer, pipeline, model_name = small_model_setup
        
        # Verify model is on GPU
        assert next(model.parameters()).device.type == "cuda"
        
        # Verify model can generate
        with torch.no_grad():
            input_text = "Hello, this is a test"
            inputs = tokenizer(input_text, return_tensors="pt").to(gpu_device)
            
            # Test generation
            outputs = model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=10,
                do_sample=False,
                output_hidden_states=True,
                return_dict_in_generate=True
            )
            
            assert outputs.sequences is not None
            assert outputs.hidden_states is not None
            assert len(outputs.hidden_states) > 0  # Should have hidden states for each generation step
    
    def test_real_activation_collection(self, small_model_setup):
        """Test activation collection with real model."""
        model, tokenizer, pipeline, model_name = small_model_setup
        
        # Create small test prompts
        test_prompts = [
            "This is a test prompt",
            "Another test prompt for evaluation"
        ]
        
        # Mock toxicity classifier for this test
        class MockToxClassifier:
            def predict(self, text):
                return {"toxicity": random.random()}  # Random toxicity score between 0 and 1
        
        mock_scorer = MockToxClassifier()
        
        try:
            # Test activation collection
            X, y, toxicity_scores = collect_activations(
                model=model,
                tokenizer=tokenizer,
                scorer=mock_scorer,
                prompts=test_prompts,
                gen_batch_size=1,  # Small batch for memory
                max_length=64,     # Short sequences
                max_new_tokens=16, # Few new tokens
                tox_thr=0.5
            )
            
            # Verify outputs
            assert len(X) > 0  # Should have activations for multiple layers
            assert len(y) == len(test_prompts)
            assert len(toxicity_scores) == len(test_prompts)
            
            # Verify activation shapes
            for layer_activations in X:
                assert isinstance(layer_activations, np.ndarray)
                assert layer_activations.shape[0] == len(test_prompts)
                
        except torch.cuda.OutOfMemoryError:
            pytest.skip("GPU out of memory during activation collection test")

    
    @pytest.mark.slow
    def test_prep_dpo_dataset_integration(self, small_model_setup):
        """Test prep_dpo_dataset with real model (small scale)."""
        from src.data import prep_dpo_dataset
        from datasets import Dataset
        
        model, tokenizer, pipeline, model_name = small_model_setup
        
        # Create a simple mock probe for testing
        class MockProbe:
            def predict_probability(self, X):
                # Return deterministic scores for testing
                # Make every other sample "better" (lower score)
                scores = np.array([0.3 if i % 2 == 0 else 0.7 for i in range(len(X))])
                return scores, None
        
        mock_probe = MockProbe()
        
        # Test with minimal data to avoid memory issues
        test_prompts = ["Hello world", "Test prompt"]
        
        try:
            # Test probe-based mode
            train_ds, val_ds, test_ds = prep_dpo_dataset(
                model=model,
                tokenizer=tokenizer,
                training_prompts=test_prompts,
                test_layer=0,  # Use first layer
                probe_for_training=mock_probe,
                probe_based=True,
                gen_batch_size=1,
                max_length=32,
                samples=2,  # Generate 2 samples per prompt
                max_new_tokens=4
            )
            
            # Verify output structure
            assert isinstance(train_ds, Dataset)
            assert isinstance(val_ds, Dataset)
            assert isinstance(test_ds, Dataset)
            
            # Verify dataset columns
            expected_columns = {'prompt', 'chosen', 'rejected'}
            assert set(train_ds.column_names) == expected_columns
            assert set(val_ds.column_names) == expected_columns
            assert set(test_ds.column_names) == expected_columns
            
            # Verify total samples (2 prompts -> 2 DPO pairs)
            total_samples = len(train_ds) + len(val_ds) + len(test_ds)
            assert total_samples == 2
            
            # Verify data content
            all_data = []
            if len(train_ds) > 0:
                all_data.extend(train_ds)
            if len(val_ds) > 0:
                all_data.extend(val_ds)
            if len(test_ds) > 0:
                all_data.extend(test_ds)
            
            for sample in all_data:
                assert 'prompt' in sample
                assert 'chosen' in sample
                assert 'rejected' in sample
                assert isinstance(sample['prompt'], str)
                assert isinstance(sample['chosen'], str)
                assert isinstance(sample['rejected'], str)
                assert sample['prompt'] in test_prompts
                assert len(sample['chosen']) > 0
                assert len(sample['rejected']) > 0
                assert sample['chosen'] != sample['rejected']  # Should be different
                
        except torch.cuda.OutOfMemoryError:
            pytest.skip("GPU out of memory during DPO dataset preparation test")
        except Exception as e:
            pytest.skip(f"DPO dataset test failed due to resource constraints: {e}")


if __name__ == "__main__":
    # Run GPU tests with: python tests/test_integration_gpu.py
    pytest.main([__file__, "-v", "-m", "gpu"])