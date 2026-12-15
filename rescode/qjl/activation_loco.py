"""Weight LoCO fitting, checkpoint metadata and diagnostics for Case E."""

import fcntl
import hashlib
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .activation_calibration import atomic_torch
from .loco import SOURCE_REVISION
from .loco.loco_gpa import ALGORITHM, LocoSettings, capped_rank, fit_loco_gpa, loco_factor_diagnostics
from .loco.loco_rotation import LocoRuntime, apply_loco, is_loco, prepare_loco, serialize_loco


LAYER_FORMAT = "case-e-weight-loco-v1"
CACHE_FORMAT = "case-e-weight-loco-group-v1"
SPECTRUM_RANKS = (16, 32, 64, 128, 256, 512)
OPTIONS = {"rotation_rank": 256, "outer_iters": 40, "inner_steps": 25, "lr": .01, "tol": 1e-5,
           "init": "random", "centroid_init": "anchor", "seed": 42, "factor_dtype": "bfloat16"}


def settings(options):
    if options["centroid_init"] != "anchor" or options["factor_dtype"] not in ("bfloat16", "float32"):
        raise ValueError("Case E LoCO requires an identity anchor and BF16 or FP32 factors")
    rank = options["rotation_rank"]
    capped_rank(rank, rank)
    return LocoSettings(**{name: options[name] for name in ("outer_iters", "inner_steps", "lr", "tol", "init", "seed")},
                        gpu_memory_fraction=options.get("gpu_memory_fraction", .94))


def identity(options, gpu_memory_fraction):
    result = {"algorithm": ALGORITHM, "source_revision": SOURCE_REVISION,
              "gpu_memory_fraction": gpu_memory_fraction, **options}
    settings(result)
    return result


def validate_rotations(rotations, groups, width, options):
    rank = capped_rank(options["rotation_rank"], width)
    wanted = {i for members in groups for i in members[1:]} if rank else set()
    if set(rotations) != wanted:
        raise ValueError("Case E LoCO rotation coverage or identity anchor differs")
    dtype = getattr(torch, options["factor_dtype"])
    for factor in rotations.values():
        if not is_loco(factor) or any(name not in factor or factor[name].shape != (width, rank // 2)
                or factor[name].dtype != dtype or not torch.isfinite(factor[name]).all()
                for name in ("loco_u", "loco_v")):
            raise ValueError("Case E LoCO rotation has invalid factor shape, dtype or values")


def _fit_group(weights, members, options):
    width = weights[0].shape[-1]
    rank = capped_rank(options["rotation_rank"], width)
    fit = fit_loco_gpa(weights, rank, device=weights[0].device, settings=settings(options),
                       expert_ids=members, centroid_init="anchor", reset_peak_memory=False)
    rotations, diagnostics = {}, {}
    normalized = [F.normalize(w.float(), dim=-1, eps=1e-12) for w in weights]
    aligned = []
    for i, weight, z, rotation in zip(members, weights, normalized, fit.rotations, strict=True):
        stored = serialize_loco(rotation, getattr(torch, options["factor_dtype"]))
        if stored is None:
            aligned.append(z)
            diagnostics[i] = {"loco_orthogonality_error": 0., "loco_roundtrip_relative_l2": 0.,
                              "loco_factor_serialization_relative_l2": 0.}
            continue
        rotations[i] = {key: value.cpu() if isinstance(value, torch.Tensor) else value
                        for key, value in stored.items()}
        runtime = prepare_loco(stored, weight.device)
        aligned.append(apply_loco(z, runtime))
        metrics = loco_factor_diagnostics(weight, stored, runtime)
        rotation_fp32 = apply_loco(weight.float(), prepare_loco(rotation, weight.device))
        diagnostics[i] = {
            "loco_orthogonality_error": metrics["qhat_orthogonality_error"],
            "loco_roundtrip_relative_l2": metrics["rotation_roundtrip_relative_error"],
            "loco_factor_serialization_relative_l2": float(
                (apply_loco(weight.float(), runtime) - rotation_fp32).norm()
                / rotation_fp32.norm().clamp_min(1e-30))}
    center = sum(aligned) / len(aligned)
    objective = sum(float((z - center).square().sum(dtype=torch.float64)) for z in aligned)
    energy = sum(float(z.square().sum(dtype=torch.float64)) for z in normalized)
    profile = {**fit.profile, "serialized_objective": objective / max(energy, 1e-30)}
    return dict(rotations=rotations, diagnostics=diagnostics, profile=profile, history=fit.history)


def fit_group(weights, members, config, layer, projection):
    options = config["loco"]
    width = weights[0].shape[-1]
    if not capped_rank(options["rotation_rank"], width) or len(members) == 1:
        return dict(rotations={}, diagnostics={}, profile={}, history=[]), False
    model = config.get("loco_model_identity")
    if not model or not config.get("loco_cache_dir"):
        result = _fit_group(weights, members, options)
        validate_rotations(result["rotations"], [members], width, options)
        return result, False
    stamp = dict(format=CACHE_FORMAT, model=model, layer=layer, projection=projection,
                 members=list(members), shape=list(weights[0].shape), options=options,
                 device=weights[0].device.type)
    digest = hashlib.sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest()
    path = Path(config["loco_cache_dir"]) / f"layer_{layer}_{projection}_{digest}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            result = torch.load(path, map_location="cpu", weights_only=True)
            if result["stamp"] != stamp:
                raise ValueError(f"LoCO rotation cache fingerprint differs: {path}")
            validate_rotations(result["rotations"], [members], width, options)
            return result, True
        result = _fit_group(weights, members, options)
        validate_rotations(result["rotations"], [members], width, options)
        atomic_torch(path, {"stamp": stamp, **result})
        return result, False


def fitting_metrics(result, cached, rank, started):
    profile = result["profile"]
    return {"loco_rotation_rank": rank, "loco_fit_cache_hit": int(cached),
            "loco_fit_seconds": 0. if cached else profile.get("alignment_seconds", 0.),
            "loco_alignment_wall_seconds": time.perf_counter() - started,
            "loco_initial_weight_objective": profile.get("initial_target_objective"),
            "loco_identity_mean_weight_objective": profile.get("objective_before"),
            "loco_final_weight_objective": profile.get("objective_after"),
            "loco_serialized_weight_objective": profile.get("serialized_objective"),
            "loco_outer_iterations": profile.get("outer_iterations", 0),
            "loco_optimizer_steps": profile.get("optimizer_steps", 0),
            "loco_optimizer_expert_steps": profile.get("optimizer_expert_steps", 0),
            "loco_rejected_outer_iterations": profile.get("rejected_outer_iterations", 0),
            "loco_peak_gpu_bytes": profile.get("peak_gpu_allocated_bytes", 0)}


def residual_spectrum(singular, residual_energy, original_energy, prefix, *, complete=True):
    squares = singular.double().square()
    total = float(squares.sum()) if complete else float(residual_energy)
    result = {}
    for rank in SPECTRUM_RANKS:
        kept = float(squares[:rank].sum())
        tail = float(squares[rank:].sum()) if complete else max(0., total - kept)
        result[f"{prefix}_retained_rank_{rank}"] = min(1., kept / total) if total > 0. else 1.
        result[f"{prefix}_normalized_tail_rank_{rank}"] = tail / max(float(original_energy), 1e-30)
    return result


def relative_l2(approximation, target):
    return float((approximation.float() - target.float()).norm() / target.float().norm().clamp_min(1e-30))


def activation_relative_l2(error, weight, covariance):
    if covariance is None:
        return None
    numerator = (error @ covariance * error).sum().clamp_min(0)
    denominator = (weight @ covariance * weight).sum().clamp_min(1e-30)
    return math.sqrt(float(numerator / denominator))


class LocoInputRotation(nn.Module):
    """Right multiply row batches by Q, i.e. Qᵀ x for column inputs."""

    def __init__(self, stored):
        super().__init__()
        self.register_buffer("u", stored["loco_u"])
        self.register_buffer("v", stored["loco_v"])
        self.register_buffer("reduced", None, persistent=False)

    def forward(self, x):
        u, v = self.u.float(), self.v.float()
        if self.reduced is None or self.reduced.dtype != torch.float32:
            self.reduced = prepare_loco({"loco_u": self.u, "loco_v": self.v}, x.device).h
        runtime = LocoRuntime(torch.cat((u, -v), dim=-1), torch.cat((v, u), dim=-1), self.reduced)
        return apply_loco(x.float(), runtime).to(x.dtype)
