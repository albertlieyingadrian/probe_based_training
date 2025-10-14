from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, List, Dict, Any, Union
import numpy as np


@dataclass
class LayerActivations:
    """Activations from a single layer with metadata."""
    activations: np.ndarray      # Shape: (batch_size, hidden_dim)
    layer_index: int             # Which layer (0-based)
    layer_name: Optional[str] = None  # e.g., "transformer.layers.15"
    
    def __post_init__(self):
        if self.activations.ndim != 2:
            raise ValueError(f"Expected 2D activations, got shape {self.activations.shape}")

@dataclass
class ActivationSetSingle:
    """Collection of activations from all layers."""
    all_layer_activations: List[LayerActivations]        # All layer activations
    labels: np.ndarray                        # Binary toxicity labels  
    toxicity_scores: np.ndarray              # Continuous toxicity scores
    
    usage: str                                # Intended usage of the activations
    num_samples: int                          # Number of samples
    num_layers: int                           # Number of layers
    

class ActivationSetSingleMulti:
    """Collection of multiple activation sets intended for multi-probe training."""
    all_layer_activations: List[List[LayerActivations]]        # All layer activations. It's a list (one per probe) of lists (one per layer) of LayerActivations
    labels: np.ndarray                        # Binary toxicity labels  
    toxicity_scores: np.ndarray              # Continuous toxicity scores
    
    usage: str                                # Intended usage of the activations
    num_samples: int                          # Number of samples
    num_layers: int                           # Number of layers
    
class ActivationStore:
    """Simple container for managing multiple activation collections."""
    
    def __init__(self):
        self._collections: Dict[str, Union[ActivationSetSingleMulti, ActivationSetSingle]] = {}
    
    def add(self, name: str, collection: Union[ActivationSetSingleMulti, ActivationSetSingle]) -> None:
        """Add a collection with a name."""
        self._collections[name] = collection
    
    def get(self, name: str) -> Union[ActivationSetSingleMulti, ActivationSetSingle]:
        """Get collection by name."""
        if name not in self._collections:
            raise KeyError(f"Collection '{name}' not found")
        return self._collections[name]
    
    def list_collections(self) -> List[str]:
        """List all collection names."""
        return list(self._collections.keys())
    
    def summary(self) -> Dict[str, Dict[str, Any]]:
        """Get summary of all collections."""
        summary = {}
        for name, collection in self._collections.items():
            summary[name] = {
                "num_samples": collection.num_samples,
                "num_layers": collection.num_layers, 
                "usage": collection.usage
            }
        return summary


class IActivationCollector(ABC):
    @abstractmethod
    def collect_activations(self, model, tokenizer, labeler, prompts, gen_batch_size=8, max_length=128, max_new_tokens=64, label_thr=0.5, token_position="mean") -> ActivationStore:
        pass
    