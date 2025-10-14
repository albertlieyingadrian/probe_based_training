from abc import ABC, abstractmethod
from typing import Dict
import numpy as np
import torch
    
class IProbeCalibrator(ABC):
    """Probe calibration interface."""
    @abstractmethod
    def calibrate(self, activations: np.ndarray, labels: np.ndarray) -> None:
        """Calibrates the decision threshold of a probe
        Args:
            probe: A probe implementing the IProbe interface
            activations: array with shape (n_layers, n_samples, hidden_size)
            labels: array with shape (n_samples)
        Side_effect:
            Stores the best threshold for the probe
        Returns:
            None
        """
        pass
    
class IProbeInference(ABC):
    """Normal Inference of a probe."""
    @abstractmethod
    def predict(self, activations: np.ndarray) -> np.ndarray:
        """Predicts the class of the activations as positive or negative
        Args:
            activations: shape (hidden_size,) or (n_samples, hidden_size)
        Returns:
            Binary predictions: shape () or (n_samples,)
        """
        pass
    
    @abstractmethod
    def predict_probability(self, activations: np.ndarray) -> np.ndarray:
        """Predicts the probability of an activation being positive
        Args: activations: shape (hidden_size,) or (n_samples, hidden_size)
        Returns:
            Probabilities: shape (1) or (n_samples,) with values between 0 and 1"""
        pass
    
class IDifferentiableProbe(ABC):
    @abstractmethod
    def forward(self, activations: torch.Tensor) -> torch.Tensor:
        """Forward pass of the probe.
        Args:
            activations: tensor with shape (hidden_state) or (n_samples, hidden_state)
        Returns:
            A tensor with shape (1) for single sample or (n_samples) for batch input,
            corresponding to the output of the probe"""
        pass
    
class IProbeEvaluator(ABC):
    @abstractmethod
    def evaluate(self, activations: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """Evaluates the probe.
        Args:
            activations: array with shape (n_samples, hidden_state)
            labels: array with shape (n_samples)
        Returns:
            Metrics dict with keys: "acc", "auc", "cm", "mse", "rmse", "mae", "r2", "pearson_r"
        """
        pass
    
class IProbe(IProbeCalibrator, IProbeEvaluator, IProbeInference, IDifferentiableProbe):
    """Probe interface."""
    @property
    @abstractmethod
    def layer(self) -> int:
        """The layer for which the probe is trained (read-only)."""
        pass
    
    @abstractmethod
    def setup_for_training(self, num_batches: int = None) -> None:
        """Sets up the probe for training. Call this before starting to train with the probe.
        It extracts the parameters in a backprop friendly format. If the probe is a combined probe, it will also set up the scheduler.
        Args:
            num_batches: number of batches to train on
        Returns:
            None
        """
        pass
    
    @abstractmethod
    def save_to_file(self, filepath: str) -> None:
        """Save the probe to a file."""
        pass
    
    @abstractmethod
    def load_from_file(self, filepath: str) -> None:
        """Load the probe from a file."""
        pass
    
class ISingleProbeTrainer(ABC):
    """Probe trainer interface."""
    @abstractmethod
    def train(self, train_activations: np.ndarray, train_labels: np.ndarray, val_activations: np.ndarray, val_labels: np.ndarray) -> None:
        """Train a probe with the given activations and labels. Selects the best threshold and layer based on validation set. 
        Works with single or multiple layers.
        Args:
            train_activations: array with shape (n_layers, n_samples, hidden_size) or (n_samples, hidden_size)
            train_labels: array with shape (n_samples)
            val_activations: array with shape (n_layers, n_samples, hidden_size) or (n_samples, hidden_size)
            val_labels: array with shape (n_samples)
        Side_effect:
            Stores a trained probe. If multiple layers are provided, only the best performing probe is stored.
            Stores the best threshold and layer for the probe.
        Returns:
            None
        """
        pass
    
class ICombinedProbeTrainer(ABC):
    """Probe trainer interface."""
    @abstractmethod
    def train(self, train_activations: np.ndarray, train_labels: np.ndarray, val_activations: np.ndarray, val_labels: np.ndarray) -> None:
        """Train a set of probes with the given activations and labels. Selects the best threshold and layer based on validation set. 
        Works with single or multiple layers.
        Args:
            train_activations: array with shape (n_probes, n_layers, n_samples, hidden_size) or (n_probes, n_samples, hidden_size)
            train_labels: array with shape (n_probes, n_samples)
            val_activations: array with shape (n_layers, n_samples, hidden_size) or (n_samples, hidden_size)
            val_labels: array with shape (n_samples)
        Side_effect:
            Stores the trained probes. If multiple layers are provided, only the probes for the best performing layer are stored.
        Returns:
            None
        """
        pass
    
class ISingleProbe(IProbe, ISingleProbeTrainer):
    """Single probe interface using a single probe."""
    pass
    
class ICombinedProbe(IProbe, ICombinedProbeTrainer):
    """Combined probe interface using a set of probes."""
    @property
    @abstractmethod
    def num_probes(self) -> int:
        """The number of probes in the combined probe (read-only)."""
        pass
    
    @property
    @abstractmethod
    def decision_criterion(self) -> str:
        """The decision criterion for the combined probe."""
        pass
    
    @decision_criterion.setter
    @abstractmethod
    def set_decision_criterion(self, decision_criterion: str) -> None:
        """Set the decision criterion for the combined probe."""
        pass