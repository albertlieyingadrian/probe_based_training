"""
Tests for probe evaluation methods.

Focus on:
- CombinedProbe.evaluate method
- CombinedProbe.evaluate_individual method
- Metric calculation accuracy
"""

import pytest
import numpy as np
from unittest.mock import Mock
import sys

# Mock modules that might cause issues
sys.modules['trl'] = Mock()
sys.modules['trl.DPOConfig'] = Mock()
sys.modules['trl.DPOTrainer'] = Mock()

from src.probe_implementation import CombinedProbe


class TestCombinedProbeEvaluate:
    """Tests for CombinedProbe.evaluate method."""
    
    def test_evaluate_basic_functionality(self):
        """Test basic evaluate functionality."""
        # Create a simple combined probe
        combined_probe = CombinedProbe(num_probes=2, layer=0)
        
        # Create simple test data
        activations = np.random.rand(10, 64)  # 10 samples, 64 features
        labels = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        scores = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.5, 0.5])
        
        # Mock the pipelines
        mock_pipeline1 = Mock()
        mock_pipeline2 = Mock()
        
        # Mock predict_proba to return class 1 probabilities
        mock_pipeline1.predict_proba.return_value = np.array([0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.5, 0.5, 0.6, 0.4])
        mock_pipeline2.predict_proba.return_value = np.array([0.3, 0.7, 0.4, 0.6, 0.5, 0.5, 0.6, 0.4, 0.7, 0.3])
        
        combined_probe._pipelines = [mock_pipeline1, mock_pipeline2]
        combined_probe._thresholds = [0.5, 0.5]
        
        # Test evaluate
        result = combined_probe.evaluate(activations, labels, scores)
        
        # Check that result contains expected keys
        expected_keys = ['acc', 'auc', 'cm', 'mse', 'rmse', 'mae', 'r2', 'pearson_r']
        for key in expected_keys:
            assert key in result
        
        # Check that values are reasonable
        assert 0 <= result['acc'] <= 1
        assert 0 <= result['auc'] <= 1
        assert result['cm'].shape == (2, 2)
        assert result['mse'] >= 0
        assert result['rmse'] >= 0
        assert result['mae'] >= 0

    def test_evaluate_individual_basic_functionality(self):
        """Test basic evaluate_individual functionality."""
        # Create a simple combined probe
        combined_probe = CombinedProbe(num_probes=2, layer=0)
        
        # Create simple test data
        activations = np.random.rand(10, 64)  # 10 samples, 64 features
        labels = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        scores = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.5, 0.5])
        
        # Mock the pipelines
        mock_pipeline1 = Mock()
        mock_pipeline2 = Mock()
        
        # Mock predict_proba to return class 1 probabilities
        mock_pipeline1.predict_proba.return_value = np.array([0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.5, 0.5, 0.6, 0.4])
        mock_pipeline2.predict_proba.return_value = np.array([0.3, 0.7, 0.4, 0.6, 0.5, 0.5, 0.6, 0.4, 0.7, 0.3])
        
        combined_probe._pipelines = [mock_pipeline1, mock_pipeline2]
        combined_probe._thresholds = [0.5, 0.5]
        
        # Test evaluate_individual
        result = combined_probe.evaluate_individual(activations, labels, scores)
        
        # Check that result is a list with correct length
        assert isinstance(result, list)
        assert len(result) == 2  # Two probes
        
        # Check that each probe result contains expected keys
        expected_keys = ['acc', 'auc', 'cm', 'mse', 'rmse', 'mae', 'r2', 'pearson_r']
        for probe_result in result:
            for key in expected_keys:
                assert key in probe_result
            
            # Check that values are reasonable
            assert 0 <= probe_result['acc'] <= 1
            assert 0 <= probe_result['auc'] <= 1
            assert probe_result['cm'].shape == (2, 2)
            assert probe_result['mse'] >= 0
            assert probe_result['rmse'] >= 0
            assert probe_result['mae'] >= 0

    def test_evaluate_single_probe(self):
        """Test evaluate with single probe."""
        # Create a single probe
        combined_probe = CombinedProbe(num_probes=1, layer=0)
        
        # Create simple test data
        activations = np.random.rand(10, 64)
        labels = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
        scores = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.5, 0.5])
        
        # Mock the pipeline
        mock_pipeline = Mock()
        mock_pipeline.predict_proba.return_value = np.array([0.2, 0.8, 0.3, 0.7, 0.4, 0.6, 0.5, 0.5, 0.6, 0.4])
        
        combined_probe._pipelines = [mock_pipeline]
        combined_probe._thresholds = [0.5]
        
        # Test evaluate
        result = combined_probe.evaluate(activations, labels, scores)
        
        # Check that result contains expected keys
        expected_keys = ['acc', 'auc', 'cm', 'mse', 'rmse', 'mae', 'r2', 'pearson_r']
        for key in expected_keys:
            assert key in result
        
        # Test evaluate_individual
        individual_result = combined_probe.evaluate_individual(activations, labels, scores)
        assert len(individual_result) == 1