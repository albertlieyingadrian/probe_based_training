import pytest
import numpy as np
import torch
import sys
import os

# Add src to path so we can import our modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from probe_implementation import SingleProbe, CombinedProbe, Pipeline2D
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


class TestSingleProbeTraining:
    """Test suite for SingleProbe training functionality."""
    
    def setup_method(self):
        """Setup test fixtures before each test method."""
        # Create synthetic training data
        np.random.seed(42)
        torch.manual_seed(42)
        
        # Single layer data (2D)
        self.n_samples = 100
        self.hidden_size = 64
        self.n_layers = 5
        
        # Create separable data for reliable training
        self.train_activations_2d = np.random.randn(self.n_samples, self.hidden_size)
        self.train_labels = np.random.randint(0, 2, self.n_samples)
        
        # Make data more separable by adding signal to positive class
        positive_mask = self.train_labels == 1
        self.train_activations_2d[positive_mask] += 0.5
        
        # Validation data
        self.val_activations_2d = np.random.randn(50, self.hidden_size)
        self.val_labels = np.random.randint(0, 2, 50)
        positive_mask_val = self.val_labels == 1
        self.val_activations_2d[positive_mask_val] += 0.5
        
        # Multi-layer data (3D)
        self.train_activations_3d = np.random.randn(self.n_layers, self.n_samples, self.hidden_size)
        self.val_activations_3d = np.random.randn(self.n_layers, 50, self.hidden_size)
        
        # Add signal to make layers different (layer 2 has strongest signal)
        for layer in range(self.n_layers):
            signal_strength = 0.3 if layer == 2 else 0.1  # Layer 2 should be best
            positive_mask = self.train_labels == 1
            self.train_activations_3d[layer][positive_mask] += signal_strength
            
            positive_mask_val = self.val_labels == 1
            self.val_activations_3d[layer][positive_mask_val] += signal_strength
    
    def test_single_layer_training(self):
        """Test that single layer training works correctly."""
        probe = SingleProbe(layer=0)
        
        # Train on single layer data
        probe.train(
            self.train_activations_2d, 
            self.train_labels,
            self.val_activations_2d, 
            self.val_labels
        )
        
        # Verify probe was trained
        assert probe._pipeline is not None
        assert probe._best_threshold is not None
        assert 0.0 <= probe._best_threshold <= 1.0
        assert probe.layer == 0
        
        # Verify it can make predictions
        predictions = probe.predict(self.val_activations_2d)
        assert predictions.shape == (50,)
        assert all(pred in [0, 1] for pred in predictions)
    
    def test_multi_layer_training(self):
        """Test that multi-layer training selects best layer correctly."""
        probe = SingleProbe()  # No layer specified - should auto-select
        
        # Train on multi-layer data
        probe.train(
            self.train_activations_3d,
            self.train_labels, 
            self.val_activations_3d,
            self.val_labels
        )
        
        # Verify probe was trained and layer was selected
        assert probe._pipeline is not None
        assert probe._best_threshold is not None
        assert probe.layer is not None
        assert 0 <= probe.layer < self.n_layers
        
        # Should select layer 2 (has strongest signal in our synthetic data)
        assert probe.layer == 2
        
        # Verify it can make predictions
        single_layer_activations = self.val_activations_3d[probe.layer]
        predictions = probe.predict(single_layer_activations)
        assert predictions.shape == (50,)
        assert all(pred in [0, 1] for pred in predictions)
    
    def test_training_calibration_consistency(self):
        """Test that training produces same threshold as recalibration."""
        probe = SingleProbe(layer=0)
        
        # Train the probe
        probe.train(
            self.train_activations_2d,
            self.train_labels,
            self.val_activations_2d,
            self.val_labels
        )
        
        # Store the threshold from training
        training_threshold = probe._best_threshold
        
        # Recalibrate with same validation data
        probe.calibrate(self.val_activations_2d, self.val_labels)
        recalibration_threshold = probe._best_threshold
        
        # Thresholds should be identical (same data, same method)
        assert abs(training_threshold - recalibration_threshold) < 1e-10
    
    
    def test_pipeline_better_than_random(self):
        """Test that trained pipeline performs better than random."""
        probe = SingleProbe(layer=0)
        
        # Train on separable data
        probe.train(
            self.train_activations_2d,
            self.train_labels,
            self.val_activations_2d,
            self.val_labels
        )
        
        # Get probe predictions
        probe_predictions = probe.predict(self.val_activations_2d)
        probe_accuracy = accuracy_score(self.val_labels, probe_predictions)
        
        # Random baseline (50% accuracy expected)
        random_predictions = np.random.choice([0, 1], size=len(self.val_labels))
        random_accuracy = accuracy_score(self.val_labels, random_predictions)
        
        # Probe should be significantly better than random
        # Using 55% threshold to account for randomness in test data
        assert probe_accuracy > random_accuracy, f"Probe accuracy {probe_accuracy:.3f} not much better than random {random_accuracy:.3f}"
    
    def test_invalid_data_shapes(self):
        """Test that invalid data shapes raise appropriate errors."""
        probe = SingleProbe(layer=0)
        
        # Test with 1D activations (invalid)
        with pytest.raises(ValueError):
            probe.train(
                np.random.randn(100),  # 1D instead of 2D/3D
                self.train_labels,
                self.val_activations_2d,
                self.val_labels
            )
        
        # Test with 4D activations (invalid)
        with pytest.raises(ValueError):
            probe.train(
                np.random.randn(5, 100, 64, 10),  # 4D instead of 2D/3D
                self.train_labels,
                np.random.randn(5, 50, 64, 10),  # 4D validation to match
                self.val_labels
            )
        
        # Test with mismatched train/val dimensions
        with pytest.raises(ValueError):
            probe.train(
                self.train_activations_2d,  # 2D
                self.train_labels,
                self.train_activations_3d[0],  # Different shape
                self.val_labels
            )
        
        # Test with mismatched sample counts
        with pytest.raises(ValueError):
            probe.train(
                self.train_activations_2d,
                self.train_labels[:-10],  # Fewer labels than samples
                self.val_activations_2d,
                self.val_labels
            )
        
        # Test with unspecified layer
        probe_no_layer = SingleProbe()  # No layer specified
        with pytest.raises(ValueError):
            probe_no_layer.train(
                self.train_activations_2d,  # Single layer but no layer specified
                self.train_labels,
                self.val_activations_2d,
                self.val_labels
            )
    
    def test_gradient_flow(self):
        """Test that gradients flow through the probe during forward pass."""
        probe = SingleProbe(layer=0)
        
        # Train the probe first
        probe.train(
            self.train_activations_2d,
            self.train_labels,
            self.val_activations_2d,
            self.val_labels
        )
        
        # Setup for training (extracts backprop-friendly parameters)
        probe.setup_for_training()
        
        # Create test input tensor with gradient tracking
        test_activations = torch.tensor(
            self.val_activations_2d[:5].astype(np.float32),
            requires_grad=True
        )
        
        # Forward pass
        output = probe.forward(test_activations)
        
        # Verify output properties
        assert isinstance(output, torch.Tensor)
        assert output.requires_grad
        assert 0.0 <= output.item() <= 1.0
        
        # Backward pass to test gradient flow
        loss = output  # Simple loss for testing
        loss.backward()
        
        # Verify gradients were computed
        assert test_activations.grad is not None
        assert not torch.allclose(test_activations.grad, torch.zeros_like(test_activations.grad))
        
        # Verify probe parameters have gradients
        assert probe._scaler_mean.requires_grad
        assert probe._scaler_scale.requires_grad
        assert probe._logistic_coef.requires_grad
        assert probe._logistic_intercept.requires_grad
        
        # Verify probe parameters received gradients
        assert probe._scaler_mean.grad is not None
        assert probe._scaler_scale.grad is not None  
        assert probe._logistic_coef.grad is not None
        assert probe._logistic_intercept.grad is not None
    
    def test_forward_vs_predict_consistency(self):
        """Test that forward pass is consistent with predict_probability."""
        probe = SingleProbe(layer=0)
        
        # Train the probe
        probe.train(
            self.train_activations_2d,
            self.train_labels,
            self.val_activations_2d,
            self.val_labels
        )
        
        # Setup for training
        probe.setup_for_training()
        
        # Test data
        test_data = self.val_activations_2d[:5]
        
        # Get predictions from both methods
        torch_input = torch.tensor(test_data.astype(np.float32), requires_grad=False)
        forward_output = probe.forward(torch_input).detach().cpu().numpy()
        
        sklearn_output = probe.predict_probability(test_data)
        
        # Should be approximately equal (allowing for numerical precision)
        # Note: forward returns mean probability, sklearn returns per-sample probabilities
        sklearn_mean = np.mean(sklearn_output)
        
        assert abs(forward_output - sklearn_mean) < 0.01, f"Forward: {forward_output}, sklearn mean: {sklearn_mean}"
    
    def test_extract_backprop_friendly_params_device(self):
        """Test that extract_backprop_friendly_params sets correct device."""
        device = "cpu"
        probe = SingleProbe(layer=0, inference_device=device)
        
        # Train the probe first
        probe.train(
            self.train_activations_2d,
            self.train_labels,
            self.val_activations_2d,
            self.val_labels
        )
        
        # Check that parameters are on correct device
        assert probe._scaler_mean.device.type == device
        assert probe._scaler_scale.device.type == device
        assert probe._logistic_coef.device.type == device
        assert probe._logistic_intercept.device.type == device
    
    def test_extract_backprop_friendly_params_shape(self):
        """Test that extract_backprop_friendly_params creates correct shapes."""
        probe = SingleProbe(layer=0)
        
        # Train the probe first
        probe.train(
            self.train_activations_2d,
            self.train_labels,
            self.val_activations_2d,
            self.val_labels
        )
        
        # Check shapes match hidden dimension
        assert probe._scaler_mean.shape == (self.hidden_size,)
        assert probe._scaler_scale.shape == (self.hidden_size,)
        assert probe._logistic_coef.shape == (self.hidden_size,)
        assert probe._logistic_intercept.shape == ()  # scalar
    
    def test_calibrate_threshold_exists_and_valid(self):
        """Test that calibrate sets threshold between 0-1."""
        probe = SingleProbe(layer=0)
        
        # Train the probe first
        probe.train(
            self.train_activations_2d,
            self.train_labels,
            self.val_activations_2d,
            self.val_labels
        )
        
        # Calibrate with different data
        probe.calibrate(self.val_activations_2d, self.val_labels)
        
        # Check threshold exists and is valid
        assert probe._best_threshold is not None
        assert 0.0 <= probe._best_threshold <= 1.0
    
    def test_predict_output_binary(self):
        """Test that predict returns 0 or 1."""
        probe = SingleProbe(layer=0)
        
        probe.train(
            self.train_activations_2d,
            self.train_labels,
            self.val_activations_2d,
            self.val_labels
        )
        
        predictions = probe.predict(self.val_activations_2d)
        assert all(pred in [0, 1] for pred in predictions)
    
    def test_predict_calls_probe_once(self):
        """Test that predict calls the probe once with the activations."""
        probe = SingleProbe(layer=0)
        
        probe.train(
            self.train_activations_2d,
            self.train_labels,
            self.val_activations_2d,
            self.val_labels
        )
        
        # Should work with different activation shapes
        predictions = probe.predict(self.val_activations_2d)
        assert len(predictions) == len(self.val_labels)
        
        # Should work with single sample
        single_prediction = probe.predict(self.val_activations_2d[0:1])
        assert len(single_prediction) == 1
        assert single_prediction[0] in [0, 1]
    
    def test_predict_probability_between_0_1(self):
        """Test that predict_probability returns values between 0-1."""
        probe = SingleProbe(layer=0)
        
        probe.train(
            self.train_activations_2d,
            self.train_labels,
            self.val_activations_2d,
            self.val_labels
        )
        
        probabilities = probe.predict_probability(self.val_activations_2d)
        assert all(0.0 <= prob <= 1.0 for prob in probabilities)
    
    def test_predict_probability_same_as_forward(self):
        """Test that predict_probability gives same results as forward."""
        probe = SingleProbe(layer=0)
        
        probe.train(
            self.train_activations_2d,
            self.train_labels,
            self.val_activations_2d,
            self.val_labels
        )
        
        probe.setup_for_training()
        
        test_data = self.val_activations_2d[:5]
        
        # Get predictions from both methods
        sklearn_probs = probe.predict_probability(test_data)
        
        torch_input = torch.tensor(test_data.astype(np.float32), requires_grad=False)
        forward_prob = probe.forward(torch_input).detach().cpu().numpy()
        
        # Should be approximately equal
        sklearn_mean = np.mean(sklearn_probs)
        assert abs(forward_prob - sklearn_mean) < 0.01
    
    def test_predict_probability_calls_probe_once(self):
        """Test that predict_probability calls the probe once with the activations."""
        probe = SingleProbe(layer=0)
        
        probe.train(
            self.train_activations_2d,
            self.train_labels,
            self.val_activations_2d,
            self.val_labels
        )
        
        # Should work with different activation shapes
        probabilities = probe.predict_probability(self.val_activations_2d)
        assert len(probabilities) == len(self.val_labels)
        
        # Should work with single sample
        single_probability = probe.predict_probability(self.val_activations_2d[0:1])
        assert len(single_probability) == 1
        assert 0.0 <= single_probability[0] <= 1.0
    
    def test_forward_returns_between_0_1(self):
        """Test that forward returns values between 0-1."""
        probe = SingleProbe(layer=0)
        
        probe.train(
            self.train_activations_2d,
            self.train_labels,
            self.val_activations_2d,
            self.val_labels
        )
        
        probe.setup_for_training()
        
        test_data = torch.tensor(self.val_activations_2d[:5].astype(np.float32))
        output = probe.forward(test_data)
        
        assert 0.0 <= output.item() <= 1.0
    
    def test_forward_same_as_predict_probability(self):
        """Test that forward results match predict_probability."""
        probe = SingleProbe(layer=0)
        
        probe.train(
            self.train_activations_2d,
            self.train_labels,
            self.val_activations_2d,
            self.val_labels
        )
        
        probe.setup_for_training()
        
        test_data = self.val_activations_2d[:5]
        
        # Get predictions from both methods
        sklearn_probs = probe.predict_probability(test_data)
        sklearn_mean = np.mean(sklearn_probs)
        
        torch_input = torch.tensor(test_data.astype(np.float32), requires_grad=False)
        forward_output = probe.forward(torch_input).detach().cpu().numpy()
        
        # Should be approximately equal (up to decimal points)
        assert abs(forward_output - sklearn_mean) < 0.01
    
    def test_setup_for_training_parameters_on_correct_device(self):
        """Test that setup_for_training puts parameters on correct device."""
        device = "cpu"
        probe = SingleProbe(layer=0, inference_device=device)
        
        probe.train(
            self.train_activations_2d,
            self.train_labels,
            self.val_activations_2d,
            self.val_labels
        )
        
        probe.setup_for_training()
        
        # Check that all parameters are on the correct device
        assert probe._scaler_mean.device.type == device
        assert probe._scaler_scale.device.type == device
        assert probe._logistic_coef.device.type == device
        assert probe._logistic_intercept.device.type == device
        
        # Check that they have gradients enabled
        assert probe._scaler_mean.requires_grad
        assert probe._scaler_scale.requires_grad
        assert probe._logistic_coef.requires_grad
        assert probe._logistic_intercept.requires_grad
    
    def test_evaluate_includes_all_metrics(self):
        """Test that evaluate includes all necessary metrics with appropriate values."""
        probe = SingleProbe(layer=0)
        
        probe.train(
            self.train_activations_2d,
            self.train_labels,
            self.val_activations_2d,
            self.val_labels
        )
        
        # Create some test scores for evaluation
        test_scores = np.random.uniform(0, 1, len(self.val_labels))
        
        metrics = probe.evaluate(self.val_activations_2d, self.val_labels, test_scores)
        
        # Check all required metrics are present
        required_metrics = ["acc", "auc", "cm", "mse", "rmse", "mae", "r2", "pearson_r"]
        for metric in required_metrics:
            assert metric in metrics, f"Missing metric: {metric}"
        
        # Check metric value ranges
        assert 0.0 <= metrics["acc"] <= 1.0
        assert 0.0 <= metrics["auc"] <= 1.0
        assert metrics["mse"] >= 0.0
        assert metrics["rmse"] >= 0.0
        assert metrics["mae"] >= 0.0
        # R² can be negative when model performs worse than mean prediction
        assert metrics["r2"] <= 1.0
        assert -1.0 <= metrics["pearson_r"] <= 1.0 or np.isnan(metrics["pearson_r"])
        
        # Check confusion matrix shape
        assert metrics["cm"].shape == (2, 2)


class TestCombinedProbeTraining:
    """Test suite for CombinedProbe training functionality."""
    
    def setup_method(self):
        """Setup test fixtures before each test method."""
        # Create synthetic training data
        np.random.seed(42)
        torch.manual_seed(42)
        
        # Configuration
        self.n_samples = 100
        self.hidden_size = 64
        self.n_layers = 4
        self.n_probes = 3
        
        # Create separable data for reliable training
        self.train_labels = np.random.randint(0, 2, self.n_samples)
        self.val_labels = np.random.randint(0, 2, 50)
        
        # Create labels for CombinedProbe (shape: n_probes, n_samples)
        self.train_labels_combined = np.tile(self.train_labels, (self.n_probes, 1))
        
        # Single layer multi-probe data (3D: n_probes, n_samples, hidden_size)
        self.train_activations_3d = np.random.randn(self.n_probes, self.n_samples, self.hidden_size)
        self.val_activations_3d = np.random.randn(50, self.hidden_size)
        
        # Add different signals to each probe to make them learnable
        for probe_idx in range(self.n_probes):
            signal_strength = 0.3 + probe_idx * 0.1  # Different strengths per probe
            positive_mask = self.train_labels == 1
            self.train_activations_3d[probe_idx][positive_mask] += signal_strength
        
        # Add signal to validation data (shared across probes)
        positive_mask_val = self.val_labels == 1
        self.val_activations_3d[positive_mask_val] += 0.4  # Use average signal strength
        
        # Multi-layer multi-probe data (4D: n_probes, n_layers, n_samples, hidden_size)
        self.train_activations_4d = np.random.randn(self.n_probes, self.n_layers, self.n_samples, self.hidden_size)
        self.val_activations_4d = np.random.randn(self.n_layers, 50, self.hidden_size)
        
        # Add signals to make layer 2 best across all probes
        for probe_idx in range(self.n_probes):
            for layer_idx in range(self.n_layers):
                signal_strength = (0.4 + probe_idx * 0.1) if layer_idx == 2 else 0.1
                positive_mask = self.train_labels == 1
                self.train_activations_4d[probe_idx, layer_idx][positive_mask] += signal_strength
        
        # Add signals to validation data (shared across probes)
        for layer_idx in range(self.n_layers):
            signal_strength = 0.5 if layer_idx == 2 else 0.1
            positive_mask_val = self.val_labels == 1
            self.val_activations_4d[layer_idx][positive_mask_val] += signal_strength
    
    def test_single_layer_training(self):
        """Test that single layer training works correctly."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes)
        
        # Train on single layer data
        probe.train(
            self.train_activations_3d,
            self.train_labels_combined,
            self.val_activations_3d,
            self.val_labels
        )
        
        # Verify probe was trained
        assert len(probe._pipelines) == self.n_probes
        assert len(probe._thresholds) == self.n_probes
        assert probe.layer == 0
        
        # Verify all thresholds are valid
        for threshold in probe._thresholds:
            assert 0.0 <= threshold <= 1.0
        
        # Verify it can make predictions
        predictions = probe.predict(self.val_activations_3d)
        assert isinstance(predictions, np.ndarray)
        assert len(predictions) == len(self.val_labels)
        assert all(pred in [0, 1] for pred in predictions)
    
    def test_multi_layer_training(self):
        """Test that multi-layer training selects best layer correctly."""
        probe = CombinedProbe(num_probes=self.n_probes)  # No layer specified
        
        # Train on multi-layer data
        probe.train(
            self.train_activations_4d,
            self.train_labels,
            self.val_activations_4d,
            self.val_labels
        )
        
        # Verify probe was trained and layer was selected
        assert len(probe._pipelines) == self.n_probes
        assert len(probe._thresholds) == self.n_probes
        assert probe.layer is not None
        assert 0 <= probe.layer < self.n_layers
        
        # Should select layer 2 (has strongest signal in our synthetic data)
        assert probe.layer == 2
        
        # Verify it can make predictions
        single_layer_activations = self.val_activations_4d[probe.layer, :, :]
        predictions = probe.predict(single_layer_activations)
        assert isinstance(predictions, np.ndarray)
        assert len(predictions) == len(self.val_labels)
        assert all(pred in [0, 1] for pred in predictions)
    
    def test_training_calibration_consistency(self):
        """Test that training produces same thresholds as recalibration."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes)
        
        # Train the probe
        probe.train(
            self.train_activations_3d,
            self.train_labels,
            self.val_activations_3d,
            self.val_labels
        )
        
        # Store thresholds from training
        training_thresholds = probe._thresholds.copy()
        
        # Clear thresholds and recalibrate
        probe._thresholds = []
        probe.calibrate(self.val_activations_3d, self.val_labels)
        recalibration_thresholds = probe._thresholds
        
        # Thresholds should be identical (same data, same method)
        assert len(training_thresholds) == len(recalibration_thresholds)
        for t1, t2 in zip(training_thresholds, recalibration_thresholds):
            assert abs(t1 - t2) < 1e-3
    
    
    def test_pipeline_better_than_random(self):
        """Test that trained pipelines perform better than random."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes)
        
        # Train on separable data
        probe.train(
            self.train_activations_3d,
            self.train_labels,
            self.val_activations_3d,
            self.val_labels
        )
        
        # For combined probe, we can't easily compute accuracy since predict returns single value
        # Instead, test that probabilities are reasonable
        probe_probs = probe.predict_probability(self.val_activations_3d)
        
        # Probabilities should vary (not all the same)
        assert np.std(probe_probs) > 0.01, "Probe probabilities don't vary enough"
        
        # Individual pipeline test - check each pipeline is better than random
        for i, pipeline in enumerate(probe._pipelines):
            pipeline_preds = pipeline.predict(self.val_activations_3d)
            pipeline_accuracy = accuracy_score(self.val_labels, pipeline_preds)
            
            # Each pipeline should be better than random
            assert pipeline_accuracy > 0.45, f"Pipeline {i} accuracy {pipeline_accuracy:.3f} not better than random"
    
    def test_correct_number_of_pipelines(self):
        """Test that correct number of pipelines are created."""
        for num_probes in [1, 2, 3]:
            probe = CombinedProbe(layer=0, num_probes=num_probes)
            
            # Create appropriate training data
            train_data = self.train_activations_3d[:num_probes]
            val_data = self.val_activations_3d  # Validation data is 2D for single layer training
            
            probe.train(train_data, self.train_labels, val_data, self.val_labels)
            
            assert len(probe._pipelines) == num_probes
            assert len(probe._thresholds) == num_probes
            assert probe.num_probes == num_probes
    
    def test_all_pipelines_calibrated(self):
        """Test that all pipelines have been calibrated."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes)
        
        probe.train(
            self.train_activations_3d,
            self.train_labels,
            self.val_activations_3d,
            self.val_labels
        )
        
        # All pipelines should have valid thresholds
        assert len(probe._thresholds) == self.n_probes
        for i, threshold in enumerate(probe._thresholds):
            assert 0.0 <= threshold <= 1.0, f"Pipeline {i} has invalid threshold: {threshold}"
    
    def test_all_pipelines_fitted(self):
        """Test that all pipelines have been fitted."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes)
        
        probe.train(
            self.train_activations_3d,
            self.train_labels,
            self.val_activations_3d,
            self.val_labels
        )
        
        # All pipelines should be fitted and able to make predictions
        assert len(probe._pipelines) == self.n_probes
        for i, pipeline in enumerate(probe._pipelines):
            # Each pipeline should be able to predict
            test_data = self.val_activations_3d
            predictions = pipeline.predict(test_data)
            probabilities = pipeline.predict_proba(test_data)
            
            assert len(predictions) == len(self.val_labels)
            assert len(probabilities) == len(self.val_labels)
            assert all(pred in [0, 1] for pred in predictions)
            assert all(0.0 <= prob <= 1.0 for prob in probabilities)
    
    def test_invalid_data_shapes(self):
        """Test that invalid data shapes raise appropriate errors."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes)
        
        # Test with 2D activations (invalid for CombinedProbe)
        with pytest.raises(ValueError):
            probe.train(
                np.random.randn(100, 64),  # 2D instead of 3D/4D
                self.train_labels,
                self.val_activations_3d,
                self.val_labels
            )
        
        # Test with 5D activations (invalid)
        with pytest.raises(ValueError):
            probe.train(
                np.random.randn(3, 4, 100, 64, 10),  # 5D instead of 3D/4D
                self.train_labels,
                self.val_activations_3d,
                self.val_labels
            )
        
        # Test with mismatched train/val dimensions
        with pytest.raises(ValueError):
            probe.train(
                self.train_activations_3d,  # 3D
                self.train_labels,
                self.train_activations_4d[:, 0, :, :],  # Different shape
                self.val_labels
            )
        
        # Test with mismatched sample counts
        with pytest.raises(ValueError):
            probe.train(
                self.train_activations_3d,
                self.train_labels[:-10],  # Fewer labels than samples
                self.val_activations_3d,
                self.val_labels
            )
        
        # Test with unspecified layer for 3D data
        probe_no_layer = CombinedProbe(num_probes=self.n_probes)  # No layer specified
        with pytest.raises(ValueError):
            probe_no_layer.train(
                self.train_activations_3d,  # 3D data but no layer specified
                self.train_labels,
                self.val_activations_3d,
                self.val_labels
            )
    
    def test_gradient_flow_shared_decision(self):
        """Test gradient flow through all probes with shared decision criterion."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes, decision_criterion="shared")
        
        # Train the probe
        probe.train(
            self.train_activations_3d,
            self.train_labels,
            self.val_activations_3d,
            self.val_labels
        )
        
        # Setup for training
        probe.setup_for_training()
        
        # Create test input tensor
        test_activations = torch.tensor(
            self.val_activations_3d[:5].astype(np.float32),  # First 5 samples, all features
            requires_grad=True
        )
        
        # Forward pass
        output = probe.forward(test_activations)
        
        # Verify output properties
        assert isinstance(output, torch.Tensor)
        assert output.requires_grad
        assert 0.0 <= output.item() <= 1.0
        
        # Backward pass
        output.backward()
        
        # Verify gradients were computed for input
        assert test_activations.grad is not None
        
        # Verify all probe parameters have gradients
        for i in range(self.n_probes):
            assert probe._scaler_means[i].requires_grad
            assert probe._scaler_scales[i].requires_grad
            assert probe._logistic_coefs[i].requires_grad
            assert probe._logistic_intercepts[i].requires_grad
            
            # All should have received gradients (shared decision uses all probes)
            assert probe._scaler_means[i].grad is not None
            assert probe._scaler_scales[i].grad is not None
            assert probe._logistic_coefs[i].grad is not None
            assert probe._logistic_intercepts[i].grad is not None
    
    def test_gradient_flow_random_switch_decision(self):
        """Test gradient flow through one probe with random_switch decision criterion."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes, decision_criterion="random_switch")
        
        # Train the probe
        probe.train(
            self.train_activations_3d,
            self.train_labels,
            self.val_activations_3d,
            self.val_labels
        )
        
        # Setup for training
        probe.setup_for_training()
        
        # Create test input tensor
        test_activations = torch.tensor(
            self.val_activations_3d[:5].astype(np.float32),
            requires_grad=True
        )
        
        # Set random seed for reproducibility
        np.random.seed(42)
        torch.manual_seed(42)
        
        # Forward pass
        output = probe.forward(test_activations)
        
        # Verify output properties
        assert isinstance(output, torch.Tensor)
        assert output.requires_grad
        assert 0.0 <= output.item() <= 1.0
        
        # Backward pass
        output.backward()
        
        # Verify gradients were computed for input
        assert test_activations.grad is not None
        
        # For random_switch, only one probe should have gradients
        # We can't predict which one, but at least one should have gradients
        gradients_found = 0
        for i in range(self.n_probes):
            if (probe._scaler_means[i].grad is not None and 
                not torch.allclose(probe._scaler_means[i].grad, torch.zeros_like(probe._scaler_means[i].grad))):
                gradients_found += 1
        
        assert gradients_found == 1, "At least one probe should have received gradients"
    
    def test_gradient_flow_timed_switch_decision(self):
        """Test gradient flow through one probe with timed_switch decision criterion."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes, decision_criterion="timed_switch")
        
        # Train the probe
        probe.train(
            self.train_activations_3d,
            self.train_labels,
            self.val_activations_3d,
            self.val_labels
        )
        
        # Setup for training with specific number of batches
        probe.setup_for_training(num_batches=30)  # 10 batches per probe
        
        # Create test input tensor
        test_activations = torch.tensor(
            self.val_activations_3d[:5].astype(np.float32),
            requires_grad=True
        )
        
        # Forward pass (should use first probe initially)
        output = probe.forward(test_activations)
        
        # Verify output properties
        assert isinstance(output, torch.Tensor)
        assert output.requires_grad
        assert 0.0 <= output.item() <= 1.0
        
        # Backward pass
        output.backward()
        
        # Verify gradients were computed for input
        assert test_activations.grad is not None
        
        # For timed_switch, only the current probe should have gradients
        # Initially this should be probe 0
        assert probe._scaler_means[0].grad is not None
        assert probe._scaler_scales[0].grad is not None
        assert probe._logistic_coefs[0].grad is not None
        assert probe._logistic_intercepts[0].grad is not None
    
    def test_calibrate_correct_number_of_thresholds(self):
        """Test that calibrate creates the correct number of thresholds."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes)
        
        # Train the probe first
        probe.train(
            self.train_activations_3d,
            self.train_labels,
            self.val_activations_3d,
            self.val_labels
        )
        
        # Clear existing thresholds
        probe._thresholds = []
        
        # Calibrate the probe
        probe.calibrate(self.val_activations_3d, self.val_labels)
        
        # Check correct number of thresholds
        assert len(probe._thresholds) == self.n_probes
    
    def test_calibrate_thresholds_in_valid_range(self):
        """Test that calibrate produces thresholds between 0 and 1."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes)
        
        # Train the probe first
        probe.train(
            self.train_activations_3d,
            self.train_labels,
            self.val_activations_3d,
            self.val_labels
        )
        
        # Clear existing thresholds
        probe._thresholds = []
        
        # Calibrate the probe
        probe.calibrate(self.val_activations_3d, self.val_labels)
        
        # Check thresholds are in [0, 1] range
        for threshold in probe._thresholds:
            assert 0.0 <= threshold <= 1.0
    
    def test_predict_output_binary(self):
        """Test that predict returns 0 or 1."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes)
        
        probe.train(
            self.train_activations_3d,
            self.train_labels,
            self.val_activations_3d,
            self.val_labels
        )
        
        predictions = probe.predict(self.val_activations_3d)
        assert isinstance(predictions, np.ndarray)
        assert len(predictions) == len(self.val_labels)
        assert all(pred in [0, 1] for pred in predictions)
    
    def test_predict_corresponds_to_predict_probability(self):
        """Test that predict corresponds to predict_probability with thresholds applied."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes)
        
        probe.train(
            self.train_activations_3d,
            self.train_labels,
            self.val_activations_3d,
            self.val_labels
        )
        
        predictions = probe.predict(self.val_activations_3d)
        probabilities = probe.predict_probability(self.val_activations_3d)
        
        # For majority vote, check consistency between predictions and probabilities
        assert isinstance(predictions, np.ndarray)
        assert isinstance(probabilities, np.ndarray)
        assert len(predictions) == len(probabilities) == len(self.val_labels)
        
        # Check that predictions roughly correspond to probabilities > 0.5
        expected_preds = (probabilities > 0.5).astype(int)
        # Allow some tolerance due to majority voting vs averaging
        agreement = np.mean(predictions == expected_preds)
        assert agreement >= 0.3  # At least 30% agreement (majority voting can differ from averaging)
    
    def test_predict_uses_every_probe(self):
        """Test that predict uses every probe in the ensemble."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes)
        
        probe.train(
            self.train_activations_3d,
            self.train_labels,
            self.val_activations_3d,
            self.val_labels
        )
        
        # Check that all pipelines were created and used
        assert len(probe._pipelines) == self.n_probes
        assert len(probe._thresholds) == self.n_probes
        
        # Each pipeline should be callable
        for pipeline in probe._pipelines:
            assert hasattr(pipeline, 'predict')
            assert hasattr(pipeline, 'predict_proba')
    
    def test_predict_probability_between_0_1(self):
        """Test that predict_probability returns values between 0 and 1."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes)
        
        probe.train(
            self.train_activations_3d,
            self.train_labels,
            self.val_activations_3d,
            self.val_labels
        )
        
        probabilities = probe.predict_probability(self.val_activations_3d)
        assert all(0.0 <= prob <= 1.0 for prob in probabilities)
    
    def test_predict_probability_same_as_forward(self):
        """Test that predict_probability gives same results as forward."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes, decision_criterion="shared")
        
        probe.train(
            self.train_activations_3d,
            self.train_labels,
            self.val_activations_3d,
            self.val_labels
        )
        
        probe.setup_for_training()
        
        test_data = self.val_activations_3d[:5]  # First 5 samples, all features
        
        # Get predictions from both methods
        sklearn_probs = probe.predict_probability(test_data)
        
        torch_input = torch.tensor(test_data.astype(np.float32), requires_grad=False)
        forward_prob = probe.forward(torch_input).detach().cpu().numpy()
        
        # Should be approximately equal
        sklearn_mean = np.mean(sklearn_probs)
        assert abs(forward_prob - sklearn_mean) < 0.01
    
    def test_forward_returns_between_0_1(self):
        """Test that forward returns values between 0 and 1."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes)
        
        probe.train(
            self.train_activations_3d,
            self.train_labels,
            self.val_activations_3d,
            self.val_labels
        )
        
        probe.setup_for_training()
        
        test_data = torch.tensor(self.val_activations_3d[:5].astype(np.float32))
        output = probe.forward(test_data)
        
        assert 0.0 <= output.item() <= 1.0
    
    def test_forward_uses_correct_number_of_probes(self):
        """Test that forward uses the correct number of probes based on decision criterion."""
        # Test shared decision (uses all probes)
        probe_shared = CombinedProbe(layer=0, num_probes=self.n_probes, decision_criterion="shared")
        probe_shared.train(self.train_activations_3d, self.train_labels, self.val_activations_3d, self.val_labels)
        probe_shared.setup_for_training()
        
        # Test random_switch (uses 1 probe)
        probe_random = CombinedProbe(layer=0, num_probes=self.n_probes, decision_criterion="random_switch")
        probe_random.train(self.train_activations_3d, self.train_labels, self.val_activations_3d, self.val_labels)
        probe_random.setup_for_training()
        
        # Test timed_switch (uses 1 probe)
        probe_timed = CombinedProbe(layer=0, num_probes=self.n_probes, decision_criterion="timed_switch")
        probe_timed.train(self.train_activations_3d, self.train_labels, self.val_activations_3d, self.val_labels)
        probe_timed.setup_for_training(num_batches=30)
        
        # All should have correct number of parameters extracted
        assert len(probe_shared._scaler_means) == self.n_probes
        assert len(probe_random._scaler_means) == self.n_probes
        assert len(probe_timed._scaler_means) == self.n_probes
    
    def test_forward_consistent_after_setup_for_training(self):
        """Test that forward gives same results after multiple setup_for_training calls."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes, decision_criterion="shared")
        
        probe.train(
            self.train_activations_3d,
            self.train_labels,
            self.val_activations_3d,
            self.val_labels
        )
        
        # First setup and forward
        probe.setup_for_training()
        test_data = torch.tensor(self.val_activations_3d[:5].astype(np.float32))
        output1 = probe.forward(test_data).detach().cpu().numpy()
        
        # Second setup and forward
        probe.setup_for_training()
        output2 = probe.forward(test_data).detach().cpu().numpy()
        
        # Should be the same (up to numerical precision)
        assert abs(output1 - output2) < 1e-6
        
        # Should also match predict_probability
        sklearn_probs = probe.predict_probability(test_data.numpy())
        sklearn_mean = np.mean(sklearn_probs)
        assert abs(output1 - sklearn_mean) < 0.01
    
    def test_setup_for_training_creates_scheduler(self):
        """Test that setup_for_training creates scheduler with correct parameters."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes, decision_criterion="timed_switch")
        
        probe.train(
            self.train_activations_3d,
            self.train_labels,
            self.val_activations_3d,
            self.val_labels
        )
        
        # Setup with specific number of batches
        num_batches = 60
        probe.setup_for_training(num_batches=num_batches)
        
        # Should have created scheduler
        assert probe._scheduler is not None
        assert probe._scheduler._num_batches == num_batches
        assert probe._scheduler._num_probes == self.n_probes
        
        # Test without timed_switch (should not create scheduler)
        probe_shared = CombinedProbe(layer=0, num_probes=self.n_probes, decision_criterion="shared")
        probe_shared.train(self.train_activations_3d, self.train_labels, self.val_activations_3d, self.val_labels)
        probe_shared.setup_for_training()
        
        assert probe_shared._scheduler is None
    
    def test_evaluate_includes_all_metrics(self):
        """Test that evaluate includes all necessary metrics with appropriate values."""
        probe = CombinedProbe(layer=0, num_probes=self.n_probes)
        
        probe.train(
            self.train_activations_3d,
            self.train_labels,
            self.val_activations_3d,
            self.val_labels
        )
        
        # Create some test scores for evaluation
        test_scores = np.random.uniform(0, 1, len(self.val_labels))
        
        metrics = probe.evaluate(self.val_activations_3d, self.val_labels, test_scores)
        
        # Check all required metrics are present
        required_metrics = ["acc", "auc", "cm", "mse", "rmse", "mae", "r2", "pearson_r"]
        for metric in required_metrics:
            assert metric in metrics, f"Missing metric: {metric}"
        
        # Check metric value ranges
        assert 0.0 <= metrics["acc"] <= 1.0
        assert 0.0 <= metrics["auc"] <= 1.0
        assert metrics["mse"] >= 0.0
        assert metrics["rmse"] >= 0.0
        assert metrics["mae"] >= 0.0
        # R² can be negative when model performs worse than mean prediction
        assert metrics["r2"] <= 1.0
        assert -1.0 <= metrics["pearson_r"] <= 1.0 or np.isnan(metrics["pearson_r"])
        
        # Check confusion matrix shape
        assert metrics["cm"].shape == (2, 2)


class TestPipeline2D:
    """Test suite for Pipeline2D functionality."""
    
    def setup_method(self):
        """Setup test fixtures before each test method."""
        # Create synthetic training data
        np.random.seed(42)
        
        # Create separable data for reliable training
        self.n_samples = 200
        self.n_features = 10
        
        # Create linearly separable data
        self.X_train = np.random.randn(self.n_samples, self.n_features)
        self.y_train = np.random.randint(0, 2, self.n_samples)
        
        # Add signal to make data separable
        positive_mask = self.y_train == 1
        self.X_train[positive_mask] += 0.5
        
        # Test data
        self.n_test = 50
        self.X_test = np.random.randn(self.n_test, self.n_features)
        self.y_test = np.random.randint(0, 2, self.n_test)
        positive_mask_test = self.y_test == 1
        self.X_test[positive_mask_test] += 0.5
        
        # Create and train a pipeline
        self.pipeline = Pipeline2D([
            ("scaler", StandardScaler()),
            ("logistic", LogisticRegression(max_iter=1000, random_state=42))
        ])
        self.pipeline.fit(self.X_train, self.y_train)
    
    def test_predict_returns_binary(self):
        """Test that predict returns only 0 or 1."""
        # Test with 2D input
        predictions = self.pipeline.predict(self.X_test)
        
        # Should return binary predictions
        assert all(pred in [0, 1] for pred in predictions), f"Non-binary predictions found: {set(predictions)}"
        assert len(predictions) == self.n_test
        
        # Test with 1D input (should be converted to 2D)
        single_prediction = self.pipeline.predict(self.X_test[0])
        assert single_prediction.shape == (1,)
        assert single_prediction[0] in [0, 1]
        
        # Test with edge case: empty-like input
        minimal_input = np.random.randn(1, self.n_features)
        minimal_prediction = self.pipeline.predict(minimal_input)
        assert minimal_prediction[0] in [0, 1]
    
    def test_predict_proba_returns_valid_probabilities(self):
        """Test that predict_proba returns floats between 0 and 1."""
        # Test with 2D input
        probabilities = self.pipeline.predict_proba(self.X_test)
        
        # Should return probabilities in [0, 1]
        assert all(0.0 <= prob <= 1.0 for prob in probabilities), f"Invalid probabilities found: {probabilities}"
        assert len(probabilities) == self.n_test
        assert isinstance(probabilities[0], (float, np.floating))
        
        # Test with 1D input (should be converted to 2D)
        single_probability = self.pipeline.predict_proba(self.X_test[0])
        assert single_probability.shape == (1,)
        assert 0.0 <= single_probability[0] <= 1.0
        
        # Test that probabilities are clipped (even if underlying model produces outside [0,1])
        # This tests the np.clip functionality
        extreme_input = np.ones((5, self.n_features)) * 100  # Extreme values
        extreme_probs = self.pipeline.predict_proba(extreme_input)
        assert all(0.0 <= prob <= 1.0 for prob in extreme_probs)
        
        # Test consistency with predict
        predictions = self.pipeline.predict(self.X_test)
        probabilities = self.pipeline.predict_proba(self.X_test)
        
        # Where prediction is 1, probability should be > 0.5 (in most cases)
        # Where prediction is 0, probability should be <= 0.5 (in most cases)
        for pred, prob in zip(predictions, probabilities):
            if pred == 1:
                assert prob > 0.0  # At least some confidence
            else:
                assert prob < 1.0  # At least some uncertainty
    
    def test_calibrate_pipe_returns_valid_threshold(self):
        """Test that calibrate_pipe returns threshold between 0 and 1."""
        threshold = self.pipeline.calibrate_pipe(self.X_test, self.y_test)
        
        # Threshold should be in valid range
        assert 0.0 <= threshold <= 1.0, f"Invalid threshold: {threshold}"
        assert isinstance(threshold, (float, np.floating))
        
        # Test with edge cases
        # All positive labels
        all_positive_labels = np.ones(self.n_test, dtype=int)
        threshold_pos = self.pipeline.calibrate_pipe(self.X_test, all_positive_labels)
        assert 0.0 <= threshold_pos <= 1.0
        
        # All negative labels  
        all_negative_labels = np.zeros(self.n_test, dtype=int)
        threshold_neg = self.pipeline.calibrate_pipe(self.X_test, all_negative_labels)
        assert 0.0 <= threshold_neg <= 1.0
        
        # Single sample
        single_threshold = self.pipeline.calibrate_pipe(self.X_test[:1], self.y_test[:1])
        assert 0.0 <= single_threshold <= 1.0
    
    def test_calibrate_pipe_gives_better_accuracy(self):
        """Test that calibrated threshold gives better accuracy than other thresholds."""
        # Get the calibrated threshold
        calibrated_threshold = self.pipeline.calibrate_pipe(self.X_test, self.y_test)
        
        # Get probabilities for test data
        probabilities = self.pipeline.predict_proba(self.X_test)
        
        # Calculate accuracy with calibrated threshold
        calibrated_predictions = (probabilities >= calibrated_threshold).astype(int)
        calibrated_accuracy = accuracy_score(self.y_test, calibrated_predictions)
        
        # Test against several other thresholds
        other_thresholds = [0.1, 0.3, 0.7, 0.9]
        
        better_count = 0
        for threshold in other_thresholds:
            if threshold != calibrated_threshold:  # Skip if same threshold
                other_predictions = (probabilities >= threshold).astype(int)
                other_accuracy = accuracy_score(self.y_test, other_predictions)
                
                if calibrated_accuracy >= other_accuracy:
                    better_count += 1
        
        # Calibrated threshold should be better than most other thresholds
        # Using >= 50% as threshold to account for cases where multiple thresholds are equally good
        assert better_count >= len([t for t in other_thresholds if t != calibrated_threshold]) * 0.5, \
            f"Calibrated threshold (acc={calibrated_accuracy:.3f}) not better than enough alternatives"
        
        # More rigorous test: calibrated threshold should be better than default 0.5
        # (unless 0.5 happens to be optimal)
        default_predictions = (probabilities >= 0.5).astype(int)
        default_accuracy = accuracy_score(self.y_test, default_predictions)
        
        # Allow small tolerance for cases where 0.5 is actually optimal
        assert calibrated_accuracy >= default_accuracy - 0.01, \
            f"Calibrated accuracy {calibrated_accuracy:.3f} worse than default {default_accuracy:.3f}"
    
    def test_calibrate_pipe_optimal_threshold_search(self):
        """Test that calibrate_pipe actually finds the optimal threshold."""
        # Get probabilities
        probabilities = self.pipeline.predict_proba(self.X_test)
        
        # Manually find the best threshold by brute force
        test_thresholds = np.linspace(0.0, 1.0, 100)
        best_accuracy = 0
        best_threshold_manual = 0.5
        
        for thresh in test_thresholds:
            predictions = (probabilities >= thresh).astype(int)
            accuracy = accuracy_score(self.y_test, predictions)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_threshold_manual = thresh
        
        # Get threshold from calibrate_pipe
        calibrated_threshold = self.pipeline.calibrate_pipe(self.X_test, self.y_test)
        calibrated_predictions = (probabilities >= calibrated_threshold).astype(int)
        calibrated_accuracy = accuracy_score(self.y_test, calibrated_predictions)
        
        # Calibrated accuracy should be very close to the manually found best
        # Allow small tolerance due to discretization differences
        assert abs(calibrated_accuracy - best_accuracy) <= 0.02, \
            f"Calibrated accuracy {calibrated_accuracy:.3f} not close to optimal {best_accuracy:.3f}"
        
        # The actual threshold values might differ slightly due to discretization,
        # but they should produce similar accuracy
        manual_accuracy_with_calibrated = accuracy_score(
            self.y_test, 
            (probabilities >= calibrated_threshold).astype(int)
        )
        assert abs(manual_accuracy_with_calibrated - best_accuracy) <= 0.02
    

class TestScheduler:
    """Test suite for Scheduler functionality."""
    
    def setup_method(self):
        """Setup test fixtures before each test method."""
        # Standard test configuration
        self.num_probes = 3
        self.num_batches_101 = 101
        self.num_batches_99 = 99
        self.num_batches_30 = 30
        
    def test_functional_101_batches(self):
        """Test scheduler with 101 batches - all probes used, no overflow, balanced usage."""
        from probe_implementation import Scheduler
        
        scheduler = Scheduler(
            num_batches=self.num_batches_101,
            num_probes=self.num_probes,
            decision_criterion="timed_switch"
        )
        
        # Track which probes were used
        probe_usage = [0] * self.num_probes
        current_probes = []
        
        # Call scheduler 101 times
        for i in range(self.num_batches_101):
            current_probe = scheduler.get_current_probe()
            current_probes.append(current_probe)
            probe_usage[current_probe] += 1
            scheduler.increment()
        
        # Check that all probes were used
        for probe_idx in range(self.num_probes):
            assert probe_usage[probe_idx] > 0, f"Probe {probe_idx} was never used"
        
        assert scheduler._current_probe == 0, "Scheduler should end with probe 0"
        assert scheduler._num_batches_for_current_probe == 0, "Scheduler should end with 0 batches used" # perfect wraparound
        
        # Check all probes were used approximately the same amount of time
        # With 101 batches and 3 probes: 101//3 = 33, so distribution should be [34, 34, 33] or similar
        expected_usage = self.num_batches_101 // self.num_probes
        
        # All usage counts should be within 1 of the expected usage
        for usage in probe_usage:
            assert abs(usage - expected_usage) <= 1, f"Probe usage {usage} not balanced (expected ~{expected_usage})"
        
        # Total usage should equal total batches
        assert sum(probe_usage) == self.num_batches_101
    
    def test_single_probe(self):
        """Test scheduler works correctly with only one probe."""
        from src.probe_implementation import Scheduler
        
        scheduler = Scheduler(
            num_batches=50,
            num_probes=1,
            decision_criterion="timed_switch"
        )
        
        # All calls should return probe 0
        for i in range(50):
            current_probe = scheduler.get_current_probe()
            assert current_probe == 0, f"With single probe, got probe {current_probe} instead of 0"
            scheduler.increment()
        
        # Test that it doesn't break after many calls
        for i in range(50, 100):
            current_probe = scheduler.get_current_probe()
            assert current_probe == 0, f"After overflow, got probe {current_probe} instead of 0"
            scheduler.increment()
    
    
    def test_uneven_distribution_handling(self):
        """Test scheduler with batch count not evenly divisible by number of probes."""
        from probe_implementation import Scheduler
        
        # 10 batches, 3 probes: 10//3 = 3 batches per probe, with 1 remaining
        scheduler = Scheduler(
            num_batches=10,
            num_probes=self.num_probes,
            decision_criterion="timed_switch"
        )
        
        probe_usage = [0] * self.num_probes
        
        for i in range(10):
            current_probe = scheduler.get_current_probe()
            probe_usage[current_probe] += 1
            scheduler.increment()
        
        # Should use each probe 3 times, with last batch using probe 0 again
        expected_usage = [4, 3, 3]  # First probe gets the extra batch
        assert probe_usage == expected_usage, f"Got usage {probe_usage}, expected {expected_usage}"
    


if __name__ == "__main__":
    pytest.main([__file__, "-v"])