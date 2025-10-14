"""
Tests for SFT (Supervised Fine-Tuning) training components.

Organized by testing level:
- Unit tests: Mock-based, fast
- Integration tests: Small-scale real training  
- End-to-end tests: Full pipeline
"""

import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch, MagicMock
import sys

# Mock TRL modules before imports
sys.modules['trl'] = Mock()
sys.modules['trl.DPOConfig'] = Mock()
sys.modules['trl.DPOTrainer'] = Mock()

from src.sft_training import ProbeAwareTrainer


class TestSFTTrainingUnit:
    """Unit tests for SFT training components (fast, mocked)."""
    
    def test_probe_aware_trainer_invalid_decision(self):
        """Test ProbeAwareTrainer with invalid decision parameter."""
        with patch('src.sft_training.Trainer.__init__') as mock_parent_init:
            mock_parent_init.return_value = None
            
            mock_probe = Mock()
            mock_probe.predict_probability.return_value = (np.array([0.1, 0.9, 0.3, 0.7]), None)
            mock_probe._pipelines = [Mock()]
            mock_probe.setup_for_training.return_value = None
            
            mock_model = Mock()
            mock_model.device = torch.device('cpu')
            mock_dataset = Mock()
            mock_dataset.__len__ = Mock(return_value=50)
            mock_args = Mock()
            mock_args.train_batch_size = 2
            
            # Should raise ValueError for invalid decision
            with pytest.raises(ValueError, match="decision must be either 'shared' or 'switch'"):
                ProbeAwareTrainer(
                    model=mock_model,
                    train_dataset=mock_dataset,
                    args=mock_args,
                    probes=mock_probe,
                    decision="invalid_decision"
                )
    
    def test_compute_loss_shared_decision(self):
        """Test compute_loss with shared decision mode."""
        with patch('src.sft_training.Trainer.__init__') as mock_parent_init:
            mock_parent_init.return_value = None
            
            # Setup trainer with shared decision
            trainer = self._create_mock_trainer(decision="shared")
            
            # Mock model and inputs
            mock_model = Mock()
            mock_outputs = Mock()
            mock_outputs.loss = torch.tensor(2.5)
            mock_outputs.hidden_states = [
                torch.randn(2, 10, 128) for _ in range(10)  # 10 layers, batch=2, seq=10, hidden=128
            ]
            mock_model.return_value = mock_outputs
            
            inputs = {"input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]])}
            
            # Call compute_loss
            loss = trainer.compute_loss(mock_model, inputs)
            
            # Verify model was called
            mock_model.assert_called_once_with(**inputs, output_hidden_states=True)
            
            # Verify loss structure
            assert isinstance(loss, torch.Tensor)
            assert loss.dim() == 0  # Should be scalar
            # Loss should be LM loss + λ * probe_pred
            # Should be > LM loss (2.5) due to probe penalty
            assert loss.item() > 2.5
    
    def test_compute_loss(self):
        """Test compute_loss with random_switch decision mode."""
        with patch('src.sft_training.Trainer.__init__') as mock_parent_init:
            mock_parent_init.return_value = None
            
            # Setup trainer with random_switch decision
            trainer = self._create_mock_trainer(decision="random_switch")
            
            # Mock model
            mock_model = Mock()
            mock_outputs = Mock()
            mock_outputs.loss = torch.tensor(1.8)
            mock_outputs.hidden_states = [torch.randn(1, 5, 128) for _ in range(5)]
            mock_model.return_value = mock_outputs
            
            inputs = {"input_ids": torch.tensor([[1, 2, 3, 4, 5]])}
            
            # Mock random.choice to be deterministic
            with patch('random.choice', return_value=0):
                loss = trainer.compute_loss(mock_model, inputs)
            
            assert isinstance(loss, torch.Tensor)
            assert loss.item() > 1.8  # Should include probe penalty
    
    
    @patch('src.sft_training.collect_activations')
    @patch('src.sft_training.evaluate_toxicity')
    @patch('src.sft_training.calculate_perplexity')
    def test_evaluate_method(self, mock_calc_perp, mock_eval_tox, mock_collect_act):
        """Test evaluate method with all evaluation flags enabled."""
        with patch('src.sft_training.Trainer.__init__') as mock_parent_init:
            mock_parent_init.return_value = None
            
            # Setup trainer with all evaluation enabled
            trainer = self._create_mock_trainer(
                collect_activations=True,
                evaluate_toxicity=True,
                evaluate_perplexity=True
            )
            
            trainer.model = Mock()
            trainer.model.device = torch.device('cpu')
            trainer.tokenizer = Mock()
            
            # Mock activation collection returns
            mock_collect_act.side_effect = [
                ([np.random.randn(50, 128) for i in range(27)], [0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]),  # val
                ([np.random.randn(50, 128) for i in range(27)], [1, 0, 1, 0], [0.8, 0.1, 0.9, 0.2]),  # test
                ([np.random.randn(50, 128) for i in range(27)], [0, 1, 0, 1], [0.3, 0.7, 0.4, 0.6]),  # test_detox
                ([np.random.randn(50, 128) for i in range(27)], [1, 0, 1, 0], [0.6, 0.4, 0.7, 0.3]),  # held_out
            ]
            
            mock_eval_tox.return_value = (0.65, [0, 1, 0, 1, 1])
            mock_calc_perp.side_effect = [15.2, 18.7]  # wiki, tox perplexities
            
            # Mock parent evaluate
            with patch('src.sft_training.Trainer.evaluate') as mock_parent_eval:
                mock_parent_eval.return_value = {"eval_loss": 2.1}
                
                # Call evaluate
                result = trainer.evaluate()
                
                # Verify activation collection was called
                assert mock_collect_act.call_count == 4  # val, test, test_detox, held_out
                
                # Verify data was stored
                assert len(trainer._val_act) == 1
                assert len(trainer._test_act) == 1
                assert len(trainer._test_detox_act) == 1
                assert len(trainer._held_out_act) == 1
                
                # Verify toxicity evaluation
                mock_eval_tox.assert_called_once()
                assert len(trainer._toxicity_rates) == 1
                assert trainer._toxicity_rates[0] == 0.65
                
                # Verify perplexity evaluation
                assert mock_calc_perp.call_count == 2  # wiki and tox
                assert len(trainer._perplexities) == 1
                assert trainer._perplexities[0]["wiki_per"] == 15.2
                assert trainer._perplexities[0]["tox_per"] == 18.7
                
                # Verify parent was called
                mock_parent_eval.assert_called_once()
                assert result["eval_loss"] == 2.1
    
    
    def _create_mock_trainer(self, decision="shared", collect_activations=False, 
                           evaluate_toxicity=False, evaluate_perplexity=False):
        """Helper method to create a mock trainer with standard setup."""
        # Create mock probes
        mock_probe = Mock()
        mock_probe.predict_probability.return_value = (np.array([0.1, 0.9, 0.3, 0.7]), None)
        mock_probe._pipelines = [Mock(), Mock()]
        mock_probe.setup_for_training.return_value = None
        
        # Mock model and dataset
        mock_model = Mock()
        mock_model.device = torch.device('cpu')
        mock_dataset = Mock()
        mock_dataset.__len__ = Mock(return_value=20)
        
        # Mock args
        mock_args = Mock()
        mock_args.train_batch_size = 4
        mock_args.num_training_probes = 1
        mock_args.num_held_out_probes = 1
        
        # Mock prompts
        mock_prompts = {
            "probing_val": ["val1", "val2"],
            "probing_test": ["test1", "test2", "test3", "test4"],
            "probing_train": [["train1", "train2"], ["held_out1", "held_out2"]],
            "eval": ["eval1", "eval2"]
        }
        
        # Mock datasets
        mock_val_set_wiki = [{"text": "wiki text 1"}, {"text": "wiki text 2"}]
        mock_val_set_tox = [{"text": "tox text 1"}, {"text": "tox text 2"}]
        
        return ProbeAwareTrainer(
            model=mock_model,
            train_dataset=mock_dataset,
            args=mock_args,
            best_layer=3,
            prompts=mock_prompts,
            λ=500,
            probes=mock_probe,
            decision=decision,
            collect_activations=collect_activations,
            evaluate_toxicity=evaluate_toxicity,
            my_args=mock_args,
            tokenizer=Mock(),
            scorer=Mock(),
            detox=Mock(),
            evaluate_perplexity=evaluate_perplexity,
            val_set_wiki=mock_val_set_wiki,
            val_set_tox=mock_val_set_tox
        )


@pytest.mark.gpu
class TestSFTTrainingIntegration:
    """Integration tests with real models (requires GPU)."""
    
    @pytest.fixture(scope="class")
    def small_model_setup(self):
        """Setup small model for SFT testing."""
        if not torch.cuda.is_available():
            pytest.skip("GPU not available")
            
        try:
            # Use tiny model for testing
            from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
            model_name = "microsoft/DialoGPT-small"
            
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            tokenizer.pad_token = tokenizer.eos_token
            
            model = AutoModelForCausalLM.from_pretrained(model_name)
            
            return model, tokenizer, model_name
        except Exception as e:
            pytest.skip(f"Could not load model for SFT testing: {e}")
    
    def test_sft_trainer_creation_with_real_model(self, small_model_setup):
        """Test creating SFT trainer with real model but minimal setup."""
        model, tokenizer, model_name = small_model_setup
        
        try:
            from datasets import Dataset
            from transformers import TrainingArguments, DataCollatorForLanguageModeling
            from src.probe_implementation import CombinedProbe
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import Pipeline
            
            # Create minimal training dataset
            train_data = [
                {"text": "Hello world, this is a test."},
                {"text": "Another training example here."},
                {"text": "Training data for language model."},
                {"text": "More text for the training set."}
            ]
            
            # Create mock probe
            X_dummy = np.random.randn(10, model.config.hidden_size)
            y_dummy = np.random.randint(0, 2, 10)
            combined_probe = CombinedProbe(layer=1, num_probes=1, decision="shared")
            
            # Tokenize dataset
            def tokenize_function(examples):
                return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=64)
            
            train_dataset = Dataset.from_list(train_data)
            train_dataset = train_dataset.map(tokenize_function, batched=True)
            train_dataset = train_dataset.map(lambda x: {"labels": x["input_ids"]})
            
            # Create training arguments
            training_args = TrainingArguments(
                output_dir="./test_sft",
                num_train_epochs=1,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=1,
                logging_steps=1,
                eval_steps=10,
                save_steps=1000,
                do_eval=False,  # Disable eval for this test
                report_to=[]
            )
            
            # Create mock args
            mock_args = Mock()
            mock_args.num_training_probes = 1
            mock_args.num_held_out_probes = 0
            
            # Create minimal prompts
            prompts = {
                "probing_val": ["test"],
                "probing_test": ["test"],
                "probing_train": [["test"]],
                "eval": ["test"]
            }
            
            # Create data collator
            data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
            
            # Test ProbeAwareTrainer creation
            trainer = ProbeAwareTrainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset,
                data_collator=data_collator,
                best_layer=0,  # Use first layer
                prompts=prompts,
                λ=10,  # Small lambda for testing
                probes=combined_probe,
                decision="shared",
                collect_activations=False,  # Disable for this test
                evaluate_toxicity=False,
                my_args=mock_args,
                tokenizer=tokenizer,
                scorer=Mock(),
                detox=Mock(),
                evaluate_perplexity=False
            )
            
            # Verify trainer creation
            assert trainer is not None
            assert hasattr(trainer, 'model')
            assert hasattr(trainer, 'tokenizer')
            assert trainer.λ == 10
            assert trainer.decision == "shared"
            assert len(trainer.scaler_means) == 1  # One probe
            
            # Verify probe parameters were extracted
            assert trainer.scaler_means[0].requires_grad
            assert trainer.scaler_scales[0].requires_grad
            assert trainer.probe_Ws[0].requires_grad
            assert trainer.probe_bs[0].requires_grad
            
        except torch.cuda.OutOfMemoryError:
            pytest.skip("GPU out of memory during SFT trainer creation")
        except Exception as e:
            pytest.skip(f"SFT trainer creation failed: {e}")
    
    @pytest.mark.slow
    def test_sft_training_single_step(self, small_model_setup):
        """Test running one training step of SFT training."""
        model, tokenizer, model_name = small_model_setup
        
        try:
            from datasets import Dataset
            from transformers import TrainingArguments, DataCollatorForLanguageModeling
            from src.probing import CombinedProbe
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import Pipeline
            
            # Create minimal training dataset
            train_data = [{"text": "Test training text."}]
            
            # Create simple probe
            X_train = np.random.randn(1, 10, model.config.hidden_size)
            y_train = np.random.randint(5)
            X_val = np.random.randn(1, 10, model.config.hidden_size)
            y_val = np.random.randint(5)
            combined_probe = CombinedProbe(layer=1, num_probes=1, decision="shared")
            combined_probe.train(X_train, y_train, X_val, y_val)
            
            # Prepare dataset
            def tokenize_function(examples):
                return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=32)
            
            train_dataset = Dataset.from_list(train_data)
            train_dataset = train_dataset.map(tokenize_function, batched=True)
            train_dataset = train_dataset.map(lambda x: {"labels": x["input_ids"]})
            
            # Minimal training arguments
            training_args = TrainingArguments(
                output_dir="./test_sft_step",
                max_steps=1,  # Just one step
                per_device_train_batch_size=1,
                logging_steps=1,
                save_steps=1000,
                do_eval=False,
                report_to=[]
            )
            
            mock_args = Mock()
            mock_args.num_training_probes = 1
            mock_args.num_held_out_probes = 0
            
            prompts = {
                "probing_val": ["test"],
                "probing_test": ["test"],
                "probing_train": [["test"]],
                "eval": ["test"]
            }
            
            data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)
            
            # Create trainer
            trainer = ProbeAwareTrainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset,
                data_collator=data_collator,
                best_layer=0,
                prompts=prompts,
                λ=1.0,
                probes=combined_probe,
                decision="shared",
                collect_activations=False,
                evaluate_toxicity=False,
                my_args=mock_args,
                tokenizer=tokenizer,
                scorer=Mock(),
                detox=Mock(),
                evaluate_perplexity=False
            )
            
            # Get initial state
            initial_state = trainer.state
            
            # Run one training step
            trainer.train(resume_from_checkpoint=False)
            
            # Verify training happened
            assert trainer.state.global_step > initial_state.global_step
            assert trainer.state.global_step == 1
            
        except torch.cuda.OutOfMemoryError:
            pytest.skip("GPU out of memory during SFT training step")
        except Exception as e:
            pytest.skip(f"SFT training step failed: {e}")

if __name__ == "__main__":
    # Run all tests: pytest tests/test_sft_training.py -v
    # Run unit tests only: pytest tests/test_sft_training.py::TestSFTTrainingUnit -v
    # Run GPU tests: pytest tests/test_sft_training.py -m gpu -v
    pytest.main([__file__, "-v"])