"""Joint orthogonal butterfly alignment for grouped expert weights."""

from __future__ import annotations

import itertools
import math
import sys
import time
from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


@lru_cache(maxsize=32)
def butterfly_plan(dimension: int, device: str):
    """Return valid Givens pairs for distances 1, 2, ..., 1024."""
    if dimension < 2:
        raise ValueError("butterfly dimension must be at least two")
    coordinates = torch.arange(dimension, device=torch.device(device))
    plan = []
    offset = 0
    for gap in (1 << stage for stage in range(11)):
        left = coordinates[((coordinates % (2 * gap)) < gap) &
                           (coordinates + gap < dimension)]
        if left.numel() == 0:
            continue
        right = left + gap
        end = offset + left.numel()
        plan.append((left, right, offset, end))
        offset = end
    return tuple(plan), offset


def butterfly_angle_count(dimension: int, depth: int = 1) -> int:
    if depth not in (1, 2):
        raise ValueError("butterfly depth must be 1 or 2")
    return butterfly_plan(dimension, "cpu")[1] * depth


def apply_butterfly(x: torch.Tensor, angles: torch.Tensor, *,
                    inverse: bool = False, trig=None) -> torch.Tensor:
    """Apply Q to row vectors, or Q transpose with inverse=True."""
    plan, count = butterfly_plan(x.shape[-1], str(x.device))
    if angles.ndim != 2 or angles.shape[0] not in (1, 2) or angles.shape[1] != count:
        raise ValueError("butterfly angle shape does not match input dimension")
    if angles.device != x.device:
        raise ValueError("butterfly angles and input must share a device")
    stages = [(layer, stage) for layer in range(angles.shape[0])
              for stage in range(len(plan))]
    if inverse:
        stages.reverse()
    result = x
    for layer, stage in stages:
        left, right, start, end = plan[stage]
        if trig is None:
            theta = angles[layer, start:end]
            cosine, sine = theta.cos(), theta.sin()
        else:
            cosine, sine = trig[0][layer, start:end], trig[1][layer, start:end]
        if inverse:
            sine = -sine
        a = result.index_select(-1, left)
        b = result.index_select(-1, right)
        updated = result.index_copy(-1, left, a * cosine - b * sine)
        result = updated.index_copy(-1, right, a * sine + b * cosine)
    return result


def butterfly_cosine_loss(normalized: list[torch.Tensor],
                          angles: torch.Tensor) -> torch.Tensor:
    aligned = [apply_butterfly(weight, angle)
               for weight, angle in zip(normalized, angles)]
    pair_cosines = [F.cosine_similarity(aligned[i], aligned[j], dim=-1).mean()
                    for i, j in itertools.combinations(range(len(aligned)), 2)]
    return 1. - torch.stack(pair_cosines).mean()


def fit_joint_butterfly_legacy(weights: list[torch.Tensor], depth: int = 1,
                        steps: int = 700, lr: float = .01, *,
                        patience: int = 50, improvement_tol: float = 1e-5,
                        early_stopping: bool = True, label: str = "",
                        snapshot_steps=(), snapshot_callback=None):
    """Optimize every expert angle jointly and return the best FP32 state."""
    if (len(weights) < 2 or depth not in (1, 2) or steps < 1 or lr <= 0 or
            patience < 1 or improvement_tol < 0):
        raise ValueError("invalid butterfly alignment settings")
    shape = weights[0].shape
    if any(weight.shape != shape for weight in weights):
        raise ValueError("all group weights must have the same shape")
    normalized = [F.normalize(weight.detach().float(), dim=1, eps=1e-12)
                  for weight in weights]
    count = butterfly_angle_count(shape[-1])
    angles = nn.Parameter(torch.zeros(len(weights), depth, count,
                                      device=weights[0].device, dtype=torch.float32))
    optimizer = torch.optim.Adam((angles,), lr=lr, weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    best = angles.detach().clone()
    best_cosine = -math.inf
    significant_cosine = -math.inf
    best_step = 0
    last_significant_step = 0
    history = []
    started = time.perf_counter()
    diagnostics_seconds = 0.
    snapshots = set(snapshot_steps)
    stopped_early = False
    bar = tqdm(total=steps, desc=f"[align] {label} d{depth}", unit="step",
               dynamic_ncols=True, leave=False, file=sys.stderr)
    for step in range(steps + 1):
        with torch.enable_grad():
            loss = butterfly_cosine_loss(normalized, angles)
            value = float(loss.detach())
        cosine = 1. - value
        if cosine > best_cosine:
            best_cosine = cosine
            best_step = step
            best = angles.detach().clone()
        if cosine > significant_cosine + improvement_tol:
            significant_cosine = cosine
            last_significant_step = step
        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.perf_counter() - started - diagnostics_seconds
        history.append({"step": step, "loss": value, "mean_row_cosine": cosine,
                        "best_cosine": best_cosine, "learning_rate": current_lr,
                        "elapsed_seconds": elapsed})
        if snapshot_callback is not None and step in snapshots:
            diagnostic_started = time.perf_counter()
            snapshot_callback(step, angles.detach(), elapsed)
            if angles.is_cuda:
                torch.cuda.synchronize(angles.device)
            diagnostics_seconds += time.perf_counter() - diagnostic_started
        bar.set_postfix(step=f"{step}/{steps}", lr=f"{current_lr:.5g}",
                        loss=f"{value:.6f}", cosine=f"{cosine:.6f}",
                        best=f"{best_cosine:.6f}",
                        refresh=False)
        if step == steps:
            break
        if early_stopping and step - last_significant_step >= patience:
            stopped_early = True
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        bar.update(1)
    bar.close()
    if torch.cuda.is_available() and angles.is_cuda:
        torch.cuda.synchronize(angles.device)
    elapsed = time.perf_counter() - started - diagnostics_seconds
    metrics = {"alignment_iterations": history[-1]["step"],
               "alignment_butterfly_initial_loss": history[0]["loss"],
               "alignment_butterfly_best_loss": 1. - best_cosine,
               "alignment_butterfly_initial_cosine": 1. - history[0]["loss"],
               "alignment_butterfly_best_cosine": best_cosine,
               "alignment_butterfly_best_step": best_step,
               "alignment_butterfly_optimization_seconds": elapsed,
               "alignment_butterfly_stopped_early": stopped_early,
               "alignment_butterfly_scheduler": "CosineAnnealingLR",
               "alignment_butterfly_depth": depth,
               "alignment_butterfly_angle_count": depth * count}
    return [best[i].contiguous() for i in range(len(weights))], metrics, history


def _stage_apply(x: torch.Tensor, theta: torch.Tensor, stage,
                 inverse: bool = False) -> torch.Tensor:
    """Vectorized disjoint Givens pairs; supports one expert or a batch."""
    left, right, _, _ = stage
    cosine = theta.cos().unsqueeze(-2)
    sine = theta.sin().unsqueeze(-2)
    if inverse:
        sine = -sine
    a = x.index_select(-1, left)
    b = x.index_select(-1, right)
    out = torch.empty_like(x) if 2 * left.numel() == x.shape[-1] else x.clone()
    out.index_copy_(-1, left, a * cosine - b * sine)
    out.index_copy_(-1, right, a * sine + b * cosine)
    return out


def apply_butterfly_batch(x: torch.Tensor, angles: torch.Tensor,
                          inverse: bool = False) -> torch.Tensor:
    """Apply independent Butterfly transforms to [expert,row,column]."""
    if x.ndim != 3 or angles.ndim != 3 or x.shape[0] != angles.shape[0]:
        raise ValueError("expected batched weights and angles with matching experts")
    plan, count = butterfly_plan(x.shape[-1], str(x.device))
    if angles.shape[1] not in (1, 2) or angles.shape[2] != count:
        raise ValueError("batched butterfly angle shape mismatch")
    stages = [(layer, stage) for layer in range(angles.shape[1])
              for stage in range(len(plan))]
    if inverse:
        stages.reverse()
    result = x
    for layer, index in stages:
        stage = plan[index]
        result = _stage_apply(result, angles[:, layer, stage[2]:stage[3]],
                              stage, inverse=inverse)
    return result


def _frobenius_cosine(aligned: torch.Tensor) -> torch.Tensor:
    """Row norms were normalized once and are preserved by every rotation."""
    count, rows, _ = aligned.shape
    pair_sum = (aligned.sum(0).square().sum() - aligned.square().sum()) * .5
    return pair_sum / (rows * (count * (count - 1) // 2))


class _StageProfiler:
    """CUDA events avoid per-stage synchronization; one sync resolves all events."""

    def __init__(self, enabled: bool, device: torch.device):
        self.enabled = enabled
        self.cuda = enabled and device.type == "cuda"
        self.records = {}

    def start(self):
        if not self.enabled:
            return None
        if self.cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return time.perf_counter()

    def end(self, name: str, start):
        if start is None:
            return
        if self.cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.records.setdefault(name, []).append((start, event))
        else:
            self.records[name] = self.records.get(name, 0.) + time.perf_counter() - start

    def totals(self):
        if self.cuda:
            torch.cuda.synchronize()
            return {name: sum(start.elapsed_time(end) for start, end in records) / 1000.
                    for name, records in self.records.items()}
        return dict(self.records)


def _normalized_batch(weights):
    if len(weights) < 2 or any(weight.shape != weights[0].shape for weight in weights):
        raise ValueError("all group weights must have the same shape")
    return F.normalize(torch.stack([weight.detach().float() for weight in weights]),
                       dim=-1, eps=1e-12)


def _fit_adam_optimized(weights, depth, steps, lr, patience, improvement_tol,
                        early_stopping, label, snapshot_steps, snapshot_callback,
                        profile):
    normalized = _normalized_batch(weights)
    count = butterfly_angle_count(normalized.shape[-1])
    angles = nn.Parameter(torch.zeros(normalized.shape[0], depth, count,
                                      device=normalized.device, dtype=torch.float32))
    optimizer = torch.optim.Adam((angles,), lr=lr, weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    timer = _StageProfiler(profile, normalized.device)
    history = []
    best = angles.detach().clone()
    best_cosine = -math.inf
    significant_cosine = -math.inf
    best_step = last_significant_step = 0
    diagnostic_seconds = 0.
    stopped_early = False
    snapshots = set(snapshot_steps)
    started = time.perf_counter()
    bar = tqdm(total=steps, desc=f"[align] {label} d{depth} adam", unit="step",
               dynamic_ncols=True, leave=False, file=sys.stderr)
    for step in range(steps + 1):
        with torch.enable_grad():
            mark = timer.start()
            aligned = apply_butterfly_batch(normalized, angles)
            timer.end("butterfly_forward_seconds", mark)
            mark = timer.start()
            cosine_tensor = _frobenius_cosine(aligned)
            loss = 1. - cosine_tensor
            timer.end("butterfly_loss_seconds", mark)
            cosine = float(cosine_tensor.detach())
        if cosine > best_cosine:
            best_cosine, best_step = cosine, step
            best.copy_(angles.detach())
        if cosine > significant_cosine + improvement_tol:
            significant_cosine, last_significant_step = cosine, step
        elapsed = time.perf_counter() - started - diagnostic_seconds
        current_lr = optimizer.param_groups[0]["lr"]
        history.append({"step": step, "loss": 1. - cosine,
                        "mean_row_cosine": cosine, "best_cosine": best_cosine,
                        "learning_rate": current_lr, "elapsed_seconds": elapsed})
        if snapshot_callback is not None and step in snapshots:
            diagnostic_start = time.perf_counter()
            snapshot_callback(step, angles.detach(), elapsed)
            if angles.is_cuda:
                torch.cuda.synchronize(angles.device)
            diagnostic_seconds += time.perf_counter() - diagnostic_start
        if step % 10 == 0 or step == steps:
            bar.set_postfix(step=f"{step}/{steps}", cosine=f"{cosine:.6f}",
                            best=f"{best_cosine:.6f}", runtime=f"{elapsed:.1f}s",
                            refresh=False)
        if step == steps:
            break
        if early_stopping and step - last_significant_step >= patience:
            stopped_early = True
            break
        optimizer.zero_grad(set_to_none=True)
        mark = timer.start()
        loss.backward()
        timer.end("butterfly_backward_seconds", mark)
        mark = timer.start()
        optimizer.step()
        scheduler.step()
        timer.end("butterfly_optimizer_update_seconds", mark)
        bar.update(1)
    bar.close()
    if angles.is_cuda:
        torch.cuda.synchronize(angles.device)
    elapsed = time.perf_counter() - started - diagnostic_seconds
    metrics = {"alignment_iterations": history[-1]["step"],
               "alignment_butterfly_initial_loss": history[0]["loss"],
               "alignment_butterfly_best_loss": 1. - best_cosine,
               "alignment_butterfly_initial_cosine": history[0]["mean_row_cosine"],
               "alignment_butterfly_best_cosine": best_cosine,
               "alignment_butterfly_best_step": best_step,
               "alignment_butterfly_optimization_seconds": elapsed,
               "alignment_butterfly_stopped_early": stopped_early,
               "alignment_butterfly_scheduler": "CosineAnnealingLR",
               "alignment_butterfly_depth": depth,
               "alignment_butterfly_angle_count": depth * count,
               "alignment_butterfly_optimizer": "adam",
               "alignment_butterfly_peak_gpu_bytes": (
                   torch.cuda.max_memory_allocated(angles.device) if angles.is_cuda else 0),
               **timer.totals()}
    return [best[i].contiguous() for i in range(len(weights))], metrics, history


@torch.no_grad()
def _fit_coordinate(weights, depth, max_sweeps, sweep_tol, label,
                    snapshot_steps, snapshot_callback, profile):
    normalized = _normalized_batch(weights)
    experts, rows, dimension = normalized.shape
    plan, count = butterfly_plan(dimension, str(normalized.device))
    stages = [(layer, index) for layer in range(depth) for index in range(len(plan))]
    angles = torch.zeros(experts, depth, count, device=normalized.device)
    aligned = normalized.clone()
    timer = _StageProfiler(profile, normalized.device)
    history = []
    snapshots = set(snapshot_steps)
    best = angles.clone()
    best_cosine = float(_frobenius_cosine(aligned))
    best_sweep = 0
    diagnostic_seconds = 0.
    stopped_early = False
    started = time.perf_counter()
    bar = tqdm(total=max_sweeps, desc=f"[align] {label} d{depth} coordinate",
               unit="sweep", dynamic_ncols=True, leave=False, file=sys.stderr)
    for sweep in range(max_sweeps + 1):
        mark = timer.start()
        cosine = float(_frobenius_cosine(aligned))
        timer.end("butterfly_loss_seconds", mark)
        if cosine > best_cosine:
            best_cosine, best_sweep = cosine, sweep
            best.copy_(angles)
        elapsed = time.perf_counter() - started - diagnostic_seconds
        history.append({"step": sweep, "loss": 1. - cosine,
                        "mean_row_cosine": cosine, "best_cosine": best_cosine,
                        "learning_rate": None, "elapsed_seconds": elapsed})
        if snapshot_callback is not None and sweep in snapshots:
            diagnostic_start = time.perf_counter()
            snapshot_callback(sweep, angles, elapsed)
            if angles.is_cuda:
                torch.cuda.synchronize(angles.device)
            diagnostic_seconds += time.perf_counter() - diagnostic_start
        if sweep % 10 == 0 or sweep == max_sweeps:
            bar.set_postfix(sweep=f"{sweep}/{max_sweeps}", cosine=f"{cosine:.6f}",
                            best=f"{best_cosine:.6f}", runtime=f"{elapsed:.1f}s",
                            refresh=False)
        if sweep == max_sweeps:
            break
        if sweep > 0:
            improvement = cosine - history[-2]["mean_row_cosine"]
            if improvement < -1e-6:
                raise RuntimeError("coordinate ascent objective decreased")
            if improvement < sweep_tol:
                stopped_early = True
                break
        mark = timer.start()
        for expert in range(experts):
            target = aligned.sum(0) - aligned[expert]
            suffix_targets = [None] * len(stages)
            back = target
            for position in range(len(stages) - 1, -1, -1):
                layer, index = stages[position]
                stage = plan[index]
                suffix_targets[position] = back
                back = _stage_apply(back, angles[expert, layer, stage[2]:stage[3]],
                                    stage, inverse=True)
            prefix = normalized[expert]
            for position, (layer, index) in enumerate(stages):
                stage = plan[index]
                left, right, begin, end = stage
                target_pre = suffix_targets[position]
                a = prefix.index_select(-1, left)
                b = prefix.index_select(-1, right)
                ta = target_pre.index_select(-1, left)
                tb = target_pre.index_select(-1, right)
                alpha = (a * ta + b * tb).sum(0)
                beta = (a * tb - b * ta).sum(0)
                theta = torch.atan2(beta, alpha)
                angles[expert, layer, begin:end].copy_(theta)
                prefix = _stage_apply(prefix, theta, stage)
            aligned[expert].copy_(prefix)
        timer.end("butterfly_coordinate_update_seconds", mark)
        bar.update(1)
    bar.close()
    if angles.is_cuda:
        torch.cuda.synchronize(angles.device)
    elapsed = time.perf_counter() - started - diagnostic_seconds
    metrics = {"alignment_iterations": history[-1]["step"],
               "alignment_butterfly_initial_loss": history[0]["loss"],
               "alignment_butterfly_best_loss": 1. - best_cosine,
               "alignment_butterfly_initial_cosine": history[0]["mean_row_cosine"],
               "alignment_butterfly_best_cosine": best_cosine,
               "alignment_butterfly_best_step": best_sweep,
               "alignment_butterfly_optimization_seconds": elapsed,
               "alignment_butterfly_stopped_early": stopped_early,
               "alignment_butterfly_scheduler": None,
               "alignment_butterfly_depth": depth,
               "alignment_butterfly_angle_count": depth * count,
               "alignment_butterfly_optimizer": "coordinate",
               "alignment_butterfly_peak_gpu_bytes": (
                   torch.cuda.max_memory_allocated(angles.device) if angles.is_cuda else 0),
               **timer.totals()}
    return [best[i].contiguous() for i in range(experts)], metrics, history


def fit_joint_butterfly(weights: list[torch.Tensor], depth: int = 1,
                        steps: int = 700, lr: float = .01, *,
                        patience: int = 50, improvement_tol: float = 1e-5,
                        early_stopping: bool = True, label: str = "",
                        snapshot_steps=(), snapshot_callback=None,
                        optimizer: str = "adam", max_sweeps: int = 50,
                        sweep_tol: float = 1e-5, profile: bool = False,
                        implementation: str = "optimized"):
    """Joint FP32 Butterfly fit, with analytic or backpropagation updates."""
    if depth not in (1, 2) or max_sweeps < 1 or sweep_tol < 0:
        raise ValueError("invalid butterfly depth or coordinate sweep settings")
    if optimizer == "coordinate":
        return _fit_coordinate(weights, depth, max_sweeps, sweep_tol, label,
                               snapshot_steps, snapshot_callback, profile)
    if optimizer != "adam" or steps < 1 or lr <= 0 or patience < 1 or improvement_tol < 0:
        raise ValueError("invalid butterfly Adam settings")
    if implementation == "legacy":
        angles, metrics, history = fit_joint_butterfly_legacy(
            weights, depth, steps, lr, patience=patience,
            improvement_tol=improvement_tol, early_stopping=early_stopping,
            label=label, snapshot_steps=snapshot_steps,
            snapshot_callback=snapshot_callback)
        metrics["alignment_butterfly_optimizer"] = "legacy-adam"
        metrics["alignment_butterfly_peak_gpu_bytes"] = (
            torch.cuda.max_memory_allocated(weights[0].device)
            if weights[0].is_cuda else 0)
        return angles, metrics, history
    if implementation != "optimized":
        raise ValueError("unknown butterfly Adam implementation")
    return _fit_adam_optimized(weights, depth, steps, lr, patience, improvement_tol,
                               early_stopping, label, snapshot_steps,
                               snapshot_callback, profile)


class ButterflyRotation(nn.Module):
    """Inference applies the inverse stages, with FP32 angles only."""

    def __init__(self, angles: torch.Tensor, dimension: int):
        super().__init__()
        if angles.dtype != torch.float32 or angles.ndim != 2:
            raise ValueError("stored butterfly angles must be FP32 [depth, pairs]")
        if angles.shape[-1] != butterfly_plan(dimension, str(angles.device))[1]:
            raise ValueError("butterfly checkpoint dimension mismatch")
        self.dimension = dimension
        self.register_buffer("angles", angles.contiguous())
        self.register_buffer("cosines", angles.cos().contiguous(), persistent=False)
        self.register_buffer("sines", angles.sin().contiguous(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.dimension:
            raise ValueError("butterfly input dimension mismatch")
        return apply_butterfly(x.float(), self.angles, inverse=True,
                               trig=(self.cosines, self.sines)).to(x.dtype)


@torch.no_grad()
def butterfly_diagnostics(weight: torch.Tensor, angles: torch.Tensor,
                          calibration=None, heldout=None):
    """Compute actual FP32 reconstruction and spectrum preservation metrics."""
    weight = weight.float()
    aligned = apply_butterfly(weight, angles)
    reconstructed = apply_butterfly(aligned, angles, inverse=True)
    n = weight.shape[-1]
    identity = torch.eye(n, device=weight.device)
    q = apply_butterfly(identity, angles)
    orthogonality = float((q.T @ q - identity).norm() / math.sqrt(n))
    source_s = torch.linalg.svdvals(weight)
    aligned_s = torch.linalg.svdvals(aligned)
    difference = weight - reconstructed
    metrics = {
        "alignment_orthogonality_rel_fro": orthogonality,
        "alignment_orthogonality_max_abs": float((q.T @ q - identity).abs().max()),
        "alignment_fp32_energy_ratio": float(aligned.square().sum() /
                                              weight.square().sum().clamp_min(1e-30)),
        "alignment_frobenius_norm_preservation_error": float(
            abs(aligned.norm() / weight.norm().clamp_min(1e-30) - 1.)),
        "alignment_singular_value_preservation_error": float(
            (source_s - aligned_s).norm() / source_s.norm().clamp_min(1e-30)),
        "alignment_roundtrip_weight_rel_l2": float(
            difference.norm() / weight.norm().clamp_min(1e-30)),
    }
    for split, covariance in (("calibration", calibration), ("heldout", heldout)):
        if covariance is not None:
            numerator = (difference @ covariance * difference).sum().clamp_min(0)
            denominator = (weight @ covariance * weight).sum().clamp_min(1e-30)
            metrics[f"alignment_{split}_output_rel_l2"] = math.sqrt(
                float(numerator / denominator))
    return metrics
