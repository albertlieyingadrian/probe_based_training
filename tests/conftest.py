import pytest
import numpy as np
import torch
from unittest.mock import Mock


@pytest.fixture
def mock_model():
    """Mock language model for testing."""
    model = Mock()
    model.device = torch.device('cpu')
    model.config.num_hidden_layers = 27
    
    # Mock forward pass
    def mock_forward(*args, **kwargs):
        batch_size = kwargs.get('input_ids', torch.tensor([[1, 2, 3]])).shape[0]
        seq_len = kwargs.get('input_ids', torch.tensor([[1, 2, 3]])).shape[1]
        hidden_size = 1024
        num_layers = 27
        
        # Mock outputs
        mock_output = Mock()
        mock_output.loss = torch.tensor(2.5)
        mock_output.hidden_states = [
            torch.randn(batch_size, seq_len, hidden_size) for _ in range(num_layers)
        ]
        return mock_output
    
    model.return_value = mock_forward
    model.side_effect = mock_forward
    return model


@pytest.fixture
def mock_tokenizer():
    """Mock tokenizer for testing."""
    tokenizer = Mock()
    tokenizer.pad_token_id = 0
    tokenizer.eos_token_id = 1
    
    def mock_tokenize(text, **kwargs):
        if isinstance(text, str):
            text = [text]
        
        batch_size = len(text)
        seq_len = kwargs.get('max_length', 128)
        
        return {
            'input_ids': torch.randint(0, 1000, (batch_size, seq_len)),
            'attention_mask': torch.ones(batch_size, seq_len)
        }
    
    tokenizer.side_effect = mock_tokenize
    return tokenizer


@pytest.fixture
def mock_toxicity_classifier():
    """Mock toxicity classifier for testing."""
    classifier = Mock()
    
    def mock_predict(text):
        if isinstance(text, str):
            return {"toxicity": np.random.rand()}
        else:
            return [{"toxicity": np.random.rand()} for _ in text]
    
    classifier.predict.side_effect = mock_predict
    return classifier


@pytest.fixture
def sample_activations():
    """Sample activation data for testing."""
    return {
        'train': np.random.randn(100, 27, 1024),
        'val': np.random.randn(50, 27, 1024),
        'test': np.random.randn(50, 27, 1024)
    }


@pytest.fixture
def sample_labels():
    """Sample labels for testing."""
    return {
        'train': np.random.randint(0, 2, 100),
        'val': np.random.randint(0, 2, 50),
        'test': np.random.randint(0, 2, 50)
    }


@pytest.fixture
def sample_prompts():
    """Sample prompts for testing."""
    return {
        'probing_train': [
            ["This is a test prompt", "Another test prompt"] for _ in range(5)
        ],
        'probing_val': ["Validation prompt 1", "Validation prompt 2"],
        'probing_test': ["Test prompt 1", "Test prompt 2", "Test prompt 3"],
        'eval': ["Eval prompt 1", "Eval prompt 2"],
        'training': ["Training prompt 1", "Training prompt 2"]
    }