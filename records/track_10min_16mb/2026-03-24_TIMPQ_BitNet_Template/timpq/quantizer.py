"""TIMPQ mixed-precision quantizer."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch


class TIMPQQuantizer:
    """Assign bit widths based on sensitivity scores and apply quantization."""

    BIT_WIDTHS = [8, 6, 4, 2]
    THRESHOLDS = {
        8: 90,
        6: 70,
        4: 30,
        2: 0,
    }

    def __init__(self, sensitivities: Dict[str, float], thresholds: Dict[int, int] | None = None):
        self.sens = sensitivities
        self.thresh = thresholds or self.THRESHOLDS
        self._compute_percentile_bounds()

    def _compute_percentile_bounds(self) -> None:
        scores = np.array(list(self.sens.values()))
        if scores.size == 0:
            self.bounds = {bits: 0.0 for bits in self.BIT_WIDTHS}
            return
        self.bounds = {bits: np.percentile(scores, pct) for bits, pct in self.thresh.items()}

    def assign_bit_width(self, layer_name: str) -> int:
        s = self.sens.get(layer_name, 0.0)
        if s >= self.bounds[8]:
            return 8
        if s >= self.bounds[6]:
            return 6
        if s >= self.bounds[4]:
            return 4
        return 2

    def get_assignment_summary(self) -> Dict[str, int]:
        counts = {b: 0 for b in self.BIT_WIDTHS}
        assignments = {}
        for name in self.sens:
            bits = self.assign_bit_width(name)
            assignments[name] = bits
            counts[bits] += 1
        return assignments

    def quantize_weight(self, weight: torch.Tensor, bits: int) -> torch.Tensor:
        if bits in (6, 8):
            return self._gptq_lite_quantize(weight, bits)
        return self._symmetric_quantize(weight, bits)

    def _symmetric_quantize(self, weight: torch.Tensor, bits: int) -> torch.Tensor:
        n_levels = 2 ** bits
        scale = weight.abs().max(dim=1, keepdim=True).values / (n_levels // 2 - 1)
        scale = scale.clamp(min=1e-8)
        q = (weight / scale).round().clamp(-n_levels // 2, n_levels // 2 - 1)
        return q * scale

    def _gptq_lite_quantize(self, weight: torch.Tensor, bits: int) -> torch.Tensor:
        percentiles = [0.999, 0.9995, 0.9999, 0.99999, 1.0]
        n_levels = 2 ** bits
        best = weight.clone()
        best_mse = float("inf")

        for pct in percentiles:
            clip_val = weight.abs().quantile(pct, dim=1, keepdim=True)
            w_clipped = weight.clamp(-clip_val, clip_val)
            scale = clip_val / (n_levels // 2 - 1)
            scale = scale.clamp(min=1e-8)
            q = (w_clipped / scale).round().clamp(-n_levels // 2, n_levels // 2 - 1)
            w_hat = q * scale
            mse = ((weight - w_hat) ** 2).mean().item()
            if mse < best_mse:
                best_mse = mse
                best = w_hat

        return best

    def apply(self, model: torch.nn.Module) -> torch.nn.Module:
        assignments = self.get_assignment_summary()
        with torch.no_grad():
            for name, module in model.named_modules():
                if isinstance(module, torch.nn.Linear):
                    bits = assignments.get(name, 6)
                    module.weight.data = self.quantize_weight(module.weight.data, bits)
        return model
