"""Plan Case E's FP32 weight residency independently of its compute device."""

from contextlib import nullcontext

import torch

from .loco.loco_gpa import _workspace
from .loco.loco_residency import available
from .model_adapter import PROJECTIONS


class LayerResidency:
    """Each attempt owns at most one layer's resident weights."""

    def __init__(self, block, config, device, requested, solver, *, fallback=None):
        self.device = device
        self.requested = requested
        self.config = config
        self.cpu_weights = {
            key: [getattr(expert, attr).weight.detach() for expert in block.experts]
            for key, attr in PROJECTIONS.items()
        }
        self.resident = {}
        self.solver = dict(solver)
        self.profile = None
        self.layer_bytes = sum(w.numel() * 4 for weights in self.cpu_weights.values() for w in weights)
        self.projection_bytes = max(sum(w.numel() * 4 for w in weights) for weights in self.cpu_weights.values())
        self.workspace_bytes = max(self._projection_workspace(weights[0].shape) for weights in self.cpu_weights.values())
        self.budget_bytes = available(device, solver["gpu_memory_fraction"])
        self.mode = "group"
        if device.type == "cuda" and requested != "cpu":
            if fallback != "group" and self.workspace_bytes + self.projection_bytes <= self.budget_bytes:
                self.mode = "projection"
            if fallback is None and self.workspace_bytes + self.layer_bytes <= self.budget_bytes:
                self.mode = "layer"
        if device.type == "cpu":
            self.mode = "cpu"

    def _projection_workspace(self, shape):
        rows, cols = shape
        k = self.config["group_size"]
        rank = min(self.config.get("loco", {}).get("rotation_rank", 0), cols)
        width = max(1, round(cols * self.config["qjl_d_factor"]))
        residual_rank = min(self.config["rank"], rows, cols)
        # Original and aligned weights, original/rotated moments, roots,
        # projected geometry, SVD/refinement temporaries and allocator headroom.
        geometry = 4 * (k * (12 * rows * cols + 9 * cols**2 + 4 * cols * width
                             + 4 * (rows + cols) * residual_rank) + 3 * cols * width)
        refine = 4 * min(rows, self.config.get("refine_row_chunk") or rows) * width * 4
        solver = (_workspace(shape, rank, k, min(k - 1, self.solver["expert_chunk_size"]),
                             "resident" if self.solver["memory_mode"] != "staged" else "staged")
                  if rank else 0)
        return max(solver, int(1.25 * (geometry + refine)) + 128 * 1024**2)

    def start(self, measure):
        self.profile = measure
        if self.mode == "layer":
            for key, weights in self.cpu_weights.items():
                self.resident[key] = self._transfer(weights, torch.float32)

    def _transfer(self, weights, dtype=None):
        measure = self.profile if self.device.type == "cuda" else None
        with measure() if measure else nullcontext():
            return [w.to(device=self.device, dtype=dtype or w.dtype) for w in weights]

    def begin_projection(self, key):
        if self.mode == "projection":
            self.resident[key] = self._transfer(self.cpu_weights[key], torch.float32)

    def end_projection(self, key):
        if self.mode == "projection":
            self.resident.pop(key)

    def weight(self, key, expert):
        resident = self.resident.get(key)
        if resident is not None:
            return resident[expert]
        return self._transfer([self.cpu_weights[key][expert]])[0]

    def group(self, key, members):
        resident = self.resident.get(key)
        if resident is not None:
            return [resident[i] for i in members]
        return self._transfer([self.cpu_weights[key][i] for i in members], torch.float32)

    def metrics(self):
        return {"execution_device": str(self.device), "loco_layer_residency_requested": self.requested,
                "loco_layer_residency_used": self.mode, "loco_planned_workspace_bytes": self.workspace_bytes,
                "loco_available_workspace_bytes": self.budget_bytes if self.device.type == "cuda" else 0}
