"""Topology-Informed Mixed-Precision Quantization (TIMPQ) sensitivity calibration."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
from ripser import ripser
from persim import wasserstein
from sklearn.preprocessing import StandardScaler


class TIMPQCalibrator:
    """Measure topological sensitivity for each linear layer."""

    def __init__(
        self,
        model: torch.nn.Module,
        calibration_data: List[torch.Tensor],
        n_perturbations: int = 5,
        perturbation_scale: float = 0.01,
        max_tda_points: int = 200,
        device: str = "cpu",
        seed: int = 1337,
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.cal_data = calibration_data
        self.n_perturb = n_perturbations
        self.eps = perturbation_scale
        self.max_pts = max_tda_points
        self.device = device
        self.seed = seed
        self._activations: Dict[str, torch.Tensor] = {}

    def _register_hook(self, layer_name: str):
        def hook(_module, _input, output):
            self._activations[layer_name] = output.detach().cpu()

        return hook

    def _get_activations(self, layer_name: str) -> np.ndarray:
        all_acts = []
        with torch.no_grad():
            for batch in self.cal_data:
                _ = self.model(batch.to(self.device))
                acts = self._activations.get(layer_name)
                if acts is None:
                    continue
                if acts.dim() == 3:
                    acts = acts.mean(dim=1)
                all_acts.append(acts.numpy())
        if not all_acts:
            return np.zeros((1, 1))
        return np.vstack(all_acts)

    def _compute_tda(self, activations: np.ndarray) -> List:
        x = activations
        if len(x) > self.max_pts:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(len(x), self.max_pts, replace=False)
            x = x[idx]
        x = StandardScaler().fit_transform(x)
        if x.shape[1] > 50:
            from sklearn.decomposition import PCA

            x = PCA(n_components=50).fit_transform(x)
        result = ripser(x, maxdim=1)
        return result["dgms"]

    def _wasserstein_distance(self, dgms_a: List, dgms_b: List) -> float:
        total = 0.0
        for da, db in zip(dgms_a, dgms_b):
            if len(da) > 0 or len(db) > 0:
                try:
                    total += float(wasserstein(da, db))
                except Exception:
                    continue
        return total

    def calibrate(self) -> Dict[str, float]:
        sensitivities: Dict[str, float] = {}
        linear_layers = {
            name: module
            for name, module in self.model.named_modules()
            if isinstance(module, torch.nn.Linear)
        }

        for layer_name, layer in linear_layers.items():
            handle = layer.register_forward_hook(self._register_hook(layer_name))
            baseline_acts = self._get_activations(layer_name)
            handle.remove()

            if baseline_acts.shape[0] < 10:
                sensitivities[layer_name] = 0.0
                continue

            baseline_dgms = self._compute_tda(baseline_acts)
            pert_distances = []
            with torch.no_grad():
                original_weight = layer.weight.data.clone()
                for _ in range(self.n_perturb):
                    noise = torch.randn_like(layer.weight) * self.eps
                    layer.weight.data.add_(noise)

                    handle = layer.register_forward_hook(self._register_hook(layer_name))
                    pert_acts = self._get_activations(layer_name)
                    handle.remove()

                    if pert_acts.shape[0] >= 10:
                        pert_dgms = self._compute_tda(pert_acts)
                        pert_distances.append(
                            self._wasserstein_distance(baseline_dgms, pert_dgms)
                        )

                    layer.weight.data.copy_(original_weight)

            sensitivity = float(np.mean(pert_distances)) if pert_distances else 0.0
            sensitivities[layer_name] = sensitivity

        return sensitivities
