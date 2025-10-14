from src.probe_interfaces import ICombinedProbe, ISingleProbe
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import numpy as np
import torch
import random
import os
import joblib
from typing import Dict, List
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, roc_auc_score, precision_recall_fscore_support, confusion_matrix

def get_metrics_from_predictions(pred, prob, labels, scores):
    mse  = mean_squared_error(scores, prob)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(scores, prob)
    r2   = r2_score(scores, prob)
    pearson_r = np.corrcoef(scores, prob)[0, 1] if len(scores) > 1 else float('nan')

    # --- 4) Classification metrics ---
    acc = accuracy_score(labels, pred)
    auc  = roc_auc_score(labels, prob)
    cm  = confusion_matrix(labels, pred, labels=[0, 1])
    
    metrics = {
        "acc": acc,
        "auc": auc,
        "cm": cm,
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "pearson_r": pearson_r
    }
    return metrics

class SingleProbe(ISingleProbe):
    def __init__(self, layer: int = None, inference_device: str = "cpu"):
        self._pipeline = None
        self._best_threshold = 0.5   # the threshold for which the probe has the highest AUC
        self._layer = layer   # the layer for which the probe is trained
        self._scaler_mean = None
        self._scaler_scale = None
        self._logistic_coef = None
        self._logistic_intercept = None
        self._inference_device = inference_device
    
    @property
    def layer(self) -> int:
        return self._layer
    
    def extract_backprop_friendly_params(self) -> None:
        self._scaler_mean = torch.tensor(self._pipeline["scaler"].mean_, dtype=torch.float32, device=self._inference_device, requires_grad=True)
        self._scaler_scale = torch.tensor(self._pipeline["scaler"].scale_, dtype=torch.float32, device=self._inference_device, requires_grad=True)
        # Ensure these are leaf tensors by flattening the numpy arrays first
        coef_data = self._pipeline["logistic"].coef_.flatten()
        intercept_data = self._pipeline["logistic"].intercept_.flatten()
        self._logistic_coef = torch.tensor(coef_data, dtype=torch.float32, device=self._inference_device, requires_grad=True)
        self._logistic_intercept = torch.tensor(intercept_data[0], dtype=torch.float32, device=self._inference_device, requires_grad=True)
    
    def train(self, train_activations: np.ndarray, train_labels: np.ndarray, val_activations: np.ndarray, val_labels: np.ndarray) -> None:
        # input validations
        if len(train_activations.shape) != len(val_activations.shape):
            raise ValueError(f"Train and validation activations must have the same number of dimensions: {train_activations.shape} != {val_activations.shape}")
        if not len(train_activations.shape) in [2, 3]:
            raise ValueError(f"Train activations must have 2 or 3 dimensions: {train_activations.shape}")
        if train_activations.shape[-2] != train_labels.shape[0]:
            raise ValueError(f"Train activations and labels must have the same number of samples: {train_activations.shape[0]} != {train_labels.shape[0]}")
        if val_activations.shape[-2] != val_labels.shape[0]:
            raise ValueError(f"Validation activations and labels must have the same number of samples: {val_activations.shape[0]} != {val_labels.shape[0]}")
        if self._layer is None and len(train_activations.shape) == 2:
            raise ValueError("Probe layer not specified yet. Has to be specified in the constructor when only one layer is provided.")
        
        # Training a single layer
        if len(train_activations.shape) == 2:
            pipe = Pipeline2D([
                ("scaler", StandardScaler()),
                ("logistic", LogisticRegression(max_iter=1000))
            ])
            pipe.fit(train_activations, train_labels)
            self._pipeline = pipe
            self._best_threshold = self._pipeline.calibrate_pipe(val_activations, val_labels)
    
        # Training multiple layers
        else:
            pipes = []
            thresholds = []
            aucs = []
            for layer in range(train_activations.shape[0]):
                pipe = Pipeline2D([
                    ("scaler", StandardScaler()),
                    ("logistic", LogisticRegression(max_iter=1000))
                ])
                pipe.fit(train_activations[layer], train_labels)
                pipes.append(pipe)
                threshold = pipe.calibrate_pipe(val_activations[layer], val_labels)
                thresholds.append(threshold)
                auc = pipe.evaluate_pipe(val_activations[layer], val_labels, threshold)['auc']
                aucs.append(auc)
            best_layer = aucs.index(max(aucs))
            self._pipeline = pipes[best_layer]
            self._best_threshold = thresholds[best_layer]
            self._layer = best_layer
    
        self.extract_backprop_friendly_params()
    
    def calibrate(self, activations: np.ndarray, labels: np.ndarray) -> None:
        self._best_threshold = self._pipeline.calibrate_pipe(activations, labels)
        
    def predict(self, activations: np.ndarray) -> np.ndarray:
        return self._pipeline.predict(activations)
    
    def predict_probability(self, activations: np.ndarray) -> np.ndarray:
        return self._pipeline.predict_proba(activations)

    def forward(self, activations: torch.Tensor) -> torch.Tensor:
        if self._scaler_mean is None:
            self.extract_backprop_friendly_params()
        
        norm_a = (activations - self._scaler_mean) / self._scaler_scale
        probe_pred = torch.sigmoid(norm_a @ self._logistic_coef + self._logistic_intercept).mean()
        return probe_pred
    
    def setup_for_training(self, num_batches: int = None) -> None:
        self.extract_backprop_friendly_params()
    
    def evaluate(self, activations: np.ndarray, labels: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
        pred = self.predict(activations)
        prob = self.predict_probability(activations)
            
        return get_metrics_from_predictions(pred, prob, labels, scores)
    
    def save_to_file(self, filepath: str) -> None:
        """Save the probe to a file."""
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save the pipeline using joblib
        if self._pipeline is not None:
            joblib.dump(self._pipeline, f"{filepath}_pipeline.joblib")
        
        # Save other attributes as numpy arrays
        state = {
            'layer': self._layer,
            'best_threshold': self._best_threshold,
            'inference_device': self._inference_device,
            'has_pipeline': self._pipeline is not None,
        }
        
        # Save torch tensors as numpy arrays if they exist
        if self._scaler_mean is not None:
            state['scaler_mean'] = self._scaler_mean.detach().cpu().numpy()
            state['scaler_scale'] = self._scaler_scale.detach().cpu().numpy()
            state['logistic_coef'] = self._logistic_coef.detach().cpu().numpy()
            state['logistic_intercept'] = self._logistic_intercept.detach().cpu().numpy()
            state['has_torch_params'] = True
        else:
            state['has_torch_params'] = False
        
        np.savez(f"{filepath}_state.npz", **state)
    
    @classmethod
    def load_from_file(cls, filepath: str) -> 'SingleProbe':
        """Load a probe from a file."""
        # Load state
        state = np.load(f"{filepath}_state.npz", allow_pickle=True)
        
        # Create probe instance
        probe = cls(
            layer=state['layer'].item() if state['layer'].shape == () else state['layer'],
            inference_device=str(state['inference_device'])
        )
        
        # Load pipeline if it exists
        if state['has_pipeline']:
            probe._pipeline = joblib.load(f"{filepath}_pipeline.joblib")
        
        # Set other attributes
        probe._best_threshold = float(state['best_threshold'])
        
        # Restore torch tensors if they exist
        if state['has_torch_params']:
            device = probe._inference_device
            probe._scaler_mean = torch.tensor(state['scaler_mean'], dtype=torch.float32, device=device, requires_grad=True)
            probe._scaler_scale = torch.tensor(state['scaler_scale'], dtype=torch.float32, device=device, requires_grad=True)
            probe._logistic_coef = torch.tensor(state['logistic_coef'], dtype=torch.float32, device=device, requires_grad=True)
            probe._logistic_intercept = torch.tensor(state['logistic_intercept'], dtype=torch.float32, device=device, requires_grad=True)
        
        return probe
    
class Scheduler:
    def __init__(self, num_batches: int, num_probes: int, decision_criterion: str):
        self._num_batches = num_batches
        self._num_probes = num_probes
        self._current_probe = 0
        
        num_batches_per_probe = num_batches // num_probes
        rest = num_batches % num_probes
        
        self._num_batches_per_probe = [num_batches_per_probe] * num_probes
        for i in range(rest):
            self._num_batches_per_probe[i] += 1
        self._num_batches_for_current_probe = 0
    
    def increment(self) -> None:
        self._num_batches_for_current_probe += 1
        if self._num_batches_for_current_probe >= self._num_batches_per_probe[self._current_probe]:
            self._current_probe += 1
            self._num_batches_for_current_probe = 0
            print(f"Switching to probe {self._current_probe}")
            if self._current_probe >= self._num_probes:
                self._current_probe = 0
                # Just reset to first probe without raising an error
    
    def get_current_probe(self) -> int:
        return self._current_probe
    
    
class CombinedProbe(ICombinedProbe):
    def __init__(self, layer: int = None, num_probes: int = 1, decision_criterion: str = "shared", inference_device: str = "cpu"):
        if decision_criterion not in ["shared", "random_switch", "timed_switch"]:
            raise ValueError(f"Invalid decision criterion: {decision_criterion}")
        self._pipelines = []
        self._thresholds = []
        self._num_probes = num_probes
        self._layer = layer
        self._decision_criterion = decision_criterion
        self._scaler_means = []
        self._scaler_scales = []
        self._logistic_coefs = []
        self._logistic_intercepts = []
        self._inference_device = inference_device
        
        self._scheduler = None
    
    @property
    def layer(self) -> int:
        return self._layer
    
    @property
    def num_probes(self) -> int:
        return self._num_probes
    
    @property
    def decision_criterion(self) -> str:
        return self._decision_criterion
    
    def set_decision_criterion(self, decision_criterion: str) -> None:
        if decision_criterion not in ["shared", "random_switch", "timed_switch"]:
            raise ValueError(f"Invalid decision criterion: {decision_criterion}")
        self._decision_criterion = decision_criterion
    
    def extract_backprop_friendly_params(self) -> None:
        self._scaler_means.clear()
        self._scaler_scales.clear()
        self._logistic_coefs.clear()
        self._logistic_intercepts.clear()
        for inds in range(self._num_probes):
            self._scaler_means.append(torch.tensor(self._pipelines[inds]["scaler"].mean_, dtype=torch.float32, device=self._inference_device, requires_grad=True))
            self._scaler_scales.append(torch.tensor(self._pipelines[inds]["scaler"].scale_, dtype=torch.float32, device=self._inference_device, requires_grad=True))
            # Ensure these are leaf tensors by flattening the numpy arrays first
            coef_data = self._pipelines[inds]["logistic"].coef_.flatten()
            intercept_data = self._pipelines[inds]["logistic"].intercept_.flatten()
            self._logistic_coefs.append(torch.tensor(coef_data, dtype=torch.float32, device=self._inference_device, requires_grad=True))
            self._logistic_intercepts.append(torch.tensor(intercept_data[0], dtype=torch.float32, device=self._inference_device, requires_grad=True))
    
    def train(self, train_activations: np.ndarray, train_labels: np.ndarray, val_activations: np.ndarray, val_labels: np.ndarray) -> None:
        # input validations
        if not len(train_activations.shape) in [3, 4]:
            raise ValueError(f"Train activations must have 3 or 4 dimensions: {train_activations.shape}")
        
        # For single layer training: train_activations (n_probes, n_samples, hidden_size), val_activations (n_samples, hidden_size)
        # For multi layer training: train_activations (n_probes, n_layers, n_samples, hidden_size), val_activations (n_layers, n_samples, hidden_size)
        if len(train_activations.shape) == 3:
            if len(val_activations.shape) != 2:
                raise ValueError(f"For single layer training, val_activations must have 2 dimensions: {val_activations.shape}")
            if train_activations.shape[-2] != train_labels.shape[-1]:
                raise ValueError(f"Train activations and labels must have the same number of samples: {train_activations.shape[-2]} != {train_labels.shape[0]}")
            if val_activations.shape[-2] != val_labels.shape[-1]:
                raise ValueError(f"Validation activations and labels must have the same number of samples: {val_activations.shape[-2]} != {val_labels.shape[0]}")
            if self._layer is None:
                raise ValueError("Probe layer not specified yet. Has to be specified in the constructor when only one layer is provided.")
        else:  # len(train_activations.shape) == 4
            if len(val_activations.shape) !=3:
                raise ValueError(f"For multi layer training, val_activations must have 3 dimensions: {val_activations.shape}")
            if train_activations.shape[-2] != train_labels.shape[-1]:
                raise ValueError(f"Train activations and labels must have the same number of samples: {train_activations.shape[-2]} != {train_labels.shape[0]}")
            if val_activations.shape[-2] != val_labels.shape[-1]:
                raise ValueError(f"Validation activations and labels must have the same number of samples: {val_activations.shape[-2]} != {val_labels.shape[0]}")
            if train_activations.shape[1] != val_activations.shape[0]:
                raise ValueError(f"Train and validation activations must have the same number of layers: {train_activations.shape[1]} != {val_activations.shape[0]}")
        
        # Training a single layer
        if len(train_activations.shape) == 3:
            pipes = []
            for p in range(self._num_probes):
                pipe = Pipeline2D([
                    ("scaler", StandardScaler()),
                    ("logistic", LogisticRegression(max_iter=1000))
                ])
                pipe.fit(train_activations[p], train_labels[p])
                pipes.append(pipe)
            self._pipelines = pipes
            self.calibrate(val_activations, val_labels)
            
        # Training multiple layers
        else:
            # the layer with the highest combined AUC should be picked
            pipes_per_layer = []
            thresholds_per_layer = []
            avg_aucs_per_layer = []
            for layer in range(train_activations.shape[1]):
                pipes = []
                thresholds = []
                aucs = []
                for p in range(self._num_probes):
                    pipe = Pipeline2D([
                        ("scaler", StandardScaler()),
                        ("logistic", LogisticRegression(max_iter=1000))
                    ])
                    pipe.fit(train_activations[p][layer], train_labels[p])
                    pipes.append(pipe)
                    threshold = pipe.calibrate_pipe(val_activations[layer], val_labels)
                    thresholds.append(threshold)
                    auc = pipe.evaluate_pipe(val_activations[layer], val_labels, threshold)['auc']
                    aucs.append(auc)
                avg_auc = np.mean(aucs)
                avg_aucs_per_layer.append(avg_auc)
                pipes_per_layer.append(pipes)
                thresholds_per_layer.append(thresholds)
            
            best_layer = np.argmax(avg_aucs_per_layer)
            self._pipelines = pipes_per_layer[best_layer]
            self._thresholds = thresholds_per_layer[best_layer]
            self._layer = best_layer
            
        
    def setup_for_training(self, num_batches: int = None) -> None:
        if self._decision_criterion == "timed_switch":
            self._scheduler = Scheduler(num_batches, self._num_probes, self._decision_criterion)
        else:
            self._scheduler = None
        self.extract_backprop_friendly_params()
    
    def calibrate(self, activations: np.ndarray, labels: np.ndarray) -> None:
        self._thresholds.clear()
        for i, pipe in enumerate(self._pipelines):
            # For single layer training, activations is 2D (n_samples, hidden_size)
            # For multi layer training, activations is 3D (n_layers, n_samples, hidden_size)
            if len(activations.shape) == 2:
                # Single layer - all probes use the same validation data
                self._thresholds.append(pipe.calibrate_pipe(activations, labels))
            else:
                # Multi layer - use layer-specific validation data
                self._thresholds.append(pipe.calibrate_pipe(activations[i], labels))
    
    def predict(self, activations: np.ndarray) -> np.ndarray:
        preds = []
        for i, pipe in enumerate(self._pipelines):
            prob = pipe.predict_proba(activations)
            pred = np.array([1 if p >= self._thresholds[i] else 0 for p in prob])
            preds.append(pred)
        # Majority vote across probes for each sample
        preds_array = np.array(preds)  # Shape: (n_probes, n_samples)
        majority_votes = np.sum(preds_array, axis=0)  # Shape: (n_samples,)
        final_preds = (majority_votes > self._num_probes / 2).astype(int)
        return final_preds
    
    def predict_probability(self, activations: np.ndarray) -> np.ndarray:
        probs = []
        for i, pipe in enumerate(self._pipelines):
            prob = pipe.predict_proba(activations)
            probs.append(prob)
        # Average probabilities across all probes for each sample
        probs_array = np.array(probs)  # Shape: (n_probes, n_samples)
        return np.mean(probs_array, axis=0)  # Shape: (n_samples,)
    
    def forward(self, activations: torch.Tensor) -> torch.Tensor:
        if len(self._scaler_means) == 0:
            self.extract_backprop_friendly_params()
        if self._decision_criterion == "timed_switch" and self._scheduler is None:
            raise ValueError("Scheduler not set up for timed switch decision criterion")
        
        if self._decision_criterion == "shared":
            probs = []
            for i in range(self._num_probes):
                norm_a = (activations - self._scaler_means[i]) / self._scaler_scales[i]
                prob = torch.sigmoid(norm_a @ self._logistic_coefs[i] + self._logistic_intercepts[i])
                probs.append(prob)
            # Average across all probes
            probe_prob = torch.stack(probs).mean(dim=0).mean()
        elif self._decision_criterion == "random_switch":
            ind = random.choice(range(self._num_probes))
            norm_a = (activations - self._scaler_means[ind]) / self._scaler_scales[ind]
            probe_prob = torch.sigmoid(norm_a @ self._logistic_coefs[ind] + self._logistic_intercepts[ind]).mean()
        elif self._decision_criterion == "timed_switch":
            ind = self._scheduler.get_current_probe()
            norm_a = (activations - self._scaler_means[ind]) / self._scaler_scales[ind]
            probe_prob = torch.sigmoid(norm_a @ self._logistic_coefs[ind] + self._logistic_intercepts[ind]).mean()
            self._scheduler.increment()
        return probe_prob
    
    def evaluate(self, activations: np.ndarray, labels: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
        pred = self.predict(activations)
        prob = self.predict_probability(activations)
            
        return get_metrics_from_predictions(pred, prob, labels, scores)
    
    def evaluate_individual(self, activations: np.ndarray, labels: np.ndarray, scores: np.ndarray) -> List[Dict[str, float]]:
        metrics = []
        for i, pipe in enumerate(self._pipelines):
            prob = pipe.predict_proba(activations)
            pred = np.array([1 if p >= self._thresholds[i] else 0 for p in prob])
            metrics.append(get_metrics_from_predictions(pred, prob, labels, scores))
        return metrics
    
    def save_to_file(self, filepath: str) -> None:
        """Save the combined probe to a file."""
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save the pipelines using joblib
        for i, pipeline in enumerate(self._pipelines):
            joblib.dump(pipeline, f"{filepath}_pipeline_{i}.joblib")
        
        # Save other attributes as numpy arrays
        state = {
            'layer': self._layer,
            'num_probes': self._num_probes,
            'decision_criterion': self._decision_criterion,
            'inference_device': self._inference_device,
            'thresholds': np.array(self._thresholds),
            'has_pipelines': len(self._pipelines) > 0,
            'num_pipelines': len(self._pipelines),
        }
        
        # Save torch tensors as numpy arrays if they exist
        if len(self._scaler_means) > 0:
            state['scaler_means'] = np.array([tensor.detach().cpu().numpy() for tensor in self._scaler_means])
            state['scaler_scales'] = np.array([tensor.detach().cpu().numpy() for tensor in self._scaler_scales])
            state['logistic_coefs'] = np.array([tensor.detach().cpu().numpy() for tensor in self._logistic_coefs])
            state['logistic_intercepts'] = np.array([tensor.detach().cpu().numpy() for tensor in self._logistic_intercepts])
            state['has_torch_params'] = True
        else:
            state['has_torch_params'] = False
        
        # Save scheduler state if it exists
        if self._scheduler is not None:
            scheduler_state = {
                'num_batches': self._scheduler._num_batches,
                'num_probes': self._scheduler._num_probes,
                'current_probe': self._scheduler._current_probe,
                'num_batches_per_probe': self._scheduler._num_batches_per_probe,
                'num_batches_for_current_probe': self._scheduler._num_batches_for_current_probe,
            }
            np.savez(f"{filepath}_scheduler.npz", **scheduler_state)
            state['has_scheduler'] = True
        else:
            state['has_scheduler'] = False
        
        np.savez(f"{filepath}_state.npz", **state)
    
    @classmethod
    def load_from_file(cls, filepath: str) -> 'CombinedProbe':
        """Load a combined probe from a file."""
        # Load state
        state = np.load(f"{filepath}_state.npz", allow_pickle=True)
        
        # Create probe instance
        probe = cls(
            layer=state['layer'].item() if state['layer'].shape == () else state['layer'],
            num_probes=int(state['num_probes']),
            decision_criterion=str(state['decision_criterion']),
            inference_device=str(state['inference_device'])
        )
        
        # Load pipelines if they exist
        if state['has_pipelines']:
            probe._pipelines = []
            for i in range(int(state['num_pipelines'])):
                pipeline = joblib.load(f"{filepath}_pipeline_{i}.joblib")
                probe._pipelines.append(pipeline)
        
        # Set other attributes
        probe._thresholds = state['thresholds'].tolist()
        
        # Restore torch tensors if they exist
        if state['has_torch_params']:
            device = probe._inference_device
            probe._scaler_means = []
            probe._scaler_scales = []
            probe._logistic_coefs = []
            probe._logistic_intercepts = []
            
            for i in range(len(state['scaler_means'])):
                probe._scaler_means.append(torch.tensor(state['scaler_means'][i], dtype=torch.float32, device=device, requires_grad=True))
                probe._scaler_scales.append(torch.tensor(state['scaler_scales'][i], dtype=torch.float32, device=device, requires_grad=True))
                probe._logistic_coefs.append(torch.tensor(state['logistic_coefs'][i], dtype=torch.float32, device=device, requires_grad=True))
                probe._logistic_intercepts.append(torch.tensor(state['logistic_intercepts'][i], dtype=torch.float32, device=device, requires_grad=True))
        
        # Restore scheduler if it exists
        if state['has_scheduler']:
            scheduler_state = np.load(f"{filepath}_scheduler.npz", allow_pickle=True)
            probe._scheduler = Scheduler(
                num_batches=int(scheduler_state['num_batches']),
                num_probes=int(scheduler_state['num_probes']),
                decision_criterion=probe._decision_criterion
            )
            probe._scheduler._current_probe = int(scheduler_state['current_probe'])
            probe._scheduler._num_batches_per_probe = scheduler_state['num_batches_per_probe'].tolist()
            probe._scheduler._num_batches_for_current_probe = int(scheduler_state['num_batches_for_current_probe'])
        
        return probe

    def shared_proba(scaler_means, scaler_scales, probe_Ws, probe_bs, activations):
        """
        Compute the shared probability across all probes.
        """
        probs = []
        for i in range(len(scaler_means)):
            norm_a = (activations - scaler_means[i]) / scaler_scales[i]
            prob = torch.sigmoid(norm_a @ probe_Ws[i] + probe_bs[i])
            probs.append(prob)
        
        # Average across all probes
        return torch.stack(probs).mean(dim=0).mean()

class Pipeline2D(Pipeline):
    
    def _prep_X(self, X):
        # always return a 2D array
        return np.atleast_2d(X)

    def _prep_y(self, y):
        # always return a 1D array
        return np.atleast_1d(y)

    def predict(self, X):
        X2 = self._prep_X(X)
        return super().predict(X2)

    def predict_proba(self, X):
        X2 = self._prep_X(X)
        prob = super().predict_proba(X2)
        prob = np.clip(prob, 0.0, 1.0)
        return prob[:,1]

    def score(self, X, y, sample_weight=None):
        X2 = self._prep_X(X)
        y2 = self._prep_y(y)
        return super().score(X2, y2, sample_weight=sample_weight)
    
    def calibrate_pipe(self, activations: np.ndarray, labels: np.ndarray) -> float:
        prob = self.predict_proba(activations)
        thresholds = np.linspace(0.0, 1.0, 100)
        best_acc = 0 
        best_thresh = 0.5 # Default classification threshold
        for thresh in thresholds:
            pred = [1 if p >= thresh else 0 for p in prob]
            acc = accuracy_score(labels, pred)
            if acc > best_acc:
                best_acc = acc
                best_thresh = thresh
        return best_thresh
    
    def evaluate_pipe(self, activations: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
        prob = self.predict_proba(activations)
        pred = [1 if p >= threshold else 0 for p in prob]
        
        acc = accuracy_score(labels, pred)
        auc = roc_auc_score(labels, prob)
        
        return {"acc": acc, "auc": auc}
    