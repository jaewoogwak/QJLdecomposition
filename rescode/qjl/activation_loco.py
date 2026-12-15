"""Weight LoCO fitting, checkpoint metadata and diagnostics for Case E."""

from collections import OrderedDict
from functools import lru_cache
from threading import RLock
import weakref

import fcntl
import hashlib
import json
import math
import pickle
import time
from pathlib import Path

import torch
import torch.nn as nn

from .activation_calibration import atomic_torch
from .loco import SOURCE_REVISION
from .loco.loco_gpa import ALGORITHM, LocoSettings, capped_rank, fit_loco_gpa, loco_factor_diagnostics
from .loco.loco_rotation import apply_loco, is_loco, prepare_loco, serialize_loco
from .loco.loco_residency import available


LAYER_FORMAT = "case-e-weight-loco-v1"
CACHE_FORMAT = "case-e-weight-loco-group-v1"
SPECTRUM_RANKS = (16, 32, 64, 128, 256, 512)
OPTIONS = {"rotation_rank": 256, "outer_iters": 40, "inner_steps": 25, "lr": .01, "tol": 1e-5,
           "init": "random", "centroid_init": "anchor", "seed": 42, "factor_dtype": "bfloat16"}


def settings(options, execution=None):
    if options["centroid_init"] != "anchor" or options["factor_dtype"] not in ("bfloat16", "float32"):
        raise ValueError("Case E LoCO requires an identity anchor and BF16 or FP32 factors")
    rank = options["rotation_rank"]
    capped_rank(rank, rank)
    return LocoSettings(**{name: options[name] for name in ("outer_iters", "inner_steps", "lr", "tol", "init", "seed")},
                        **({"gpu_memory_fraction": options.get("gpu_memory_fraction", .94)}
                           | (execution or {})))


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


def _group_workspace(weights, members, rotations, device):
    runtimes = [prepare_loco(rotations[i], device) if i in rotations else None for i in members]
    aligned = [apply_loco(weight, runtime) if runtime is not None else weight
               for weight, runtime in zip(weights, runtimes, strict=True)]
    return runtimes, aligned


def _fit_group(weights, members, options, device, execution):
    rank = capped_rank(options["rotation_rank"], weights[0].shape[-1])
    fit = fit_loco_gpa(weights, rank, device=device, settings=settings(options, execution),
                       expert_ids=members, centroid_init="anchor", reset_peak_memory=False,
                       return_normalized=True)
    dtype = getattr(torch, options["factor_dtype"])
    stored = {i: serialize_loco(rotation, dtype)
              for i, rotation in zip(members, fit.rotations, strict=True) if rotation is not None}
    runtimes, rotated = _group_workspace(weights, members, stored, device)
    diagnostics, aligned = {}, []
    energy = 0.
    for i, weight, z, rotation, runtime, rotated_weight in zip(
            members, weights, fit.normalized_weights, fit.rotations, runtimes, rotated, strict=True):
        z = z.to(device)
        energy += float(z.square().sum(dtype=torch.float64))
        if runtime is None:
            aligned.append(z)
            diagnostics[i] = {"loco_orthogonality_error": 0., "loco_roundtrip_relative_l2": 0.,
                              "loco_factor_serialization_relative_l2": 0.}
            continue
        aligned.append(apply_loco(z, runtime))
        metrics = loco_factor_diagnostics(weight, stored[i], runtime, aligned_weight=rotated_weight)
        rotation_fp32 = apply_loco(weight, prepare_loco(rotation, device))
        diagnostics[i] = {
            "loco_orthogonality_error": metrics["qhat_orthogonality_error"],
            "loco_roundtrip_relative_l2": metrics["rotation_roundtrip_relative_error"],
            "loco_factor_serialization_relative_l2": float(
                (rotated_weight - rotation_fp32).norm() / rotation_fp32.norm().clamp_min(1e-30))}
    center = sum(aligned) / len(aligned)
    objective = sum(float((z - center).square().sum(dtype=torch.float64)) for z in aligned)
    profile = {**fit.profile, "serialized_objective": objective / max(energy, 1e-30)}
    rotations = {i: {key: value.cpu() if isinstance(value, torch.Tensor) else value
                     for key, value in item.items()} for i, item in stored.items()}
    return dict(rotations=rotations, diagnostics=diagnostics, profile=profile, history=fit.history,
                workspace=(runtimes, rotated))


def _rotation_key(stamp):
    return hashlib.sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest()


def _without_memory_budget(stamp):
    return {**stamp, "options": {key: value for key, value in stamp["options"].items()
                                 if key != "gpu_memory_fraction"}}


@lru_cache(maxsize=3)
def _legacy_rotation_index(directory, layer, projection):
    """Discover old custom-memory-budget keys once per active projection."""
    result = {}
    prefix = f"layer_{layer}_{projection}_"
    for path in directory.glob(f"{prefix}*.pt"):
        try:
            stamp = torch.load(path, map_location="cpu", mmap=True, weights_only=True)["stamp"]
            if (stamp.get("format") == CACHE_FORMAT and "gpu_memory_fraction" in stamp["options"]
                    and path.stem == prefix + _rotation_key(stamp)):
                result[_rotation_key(_without_memory_budget(stamp))] = stamp
        except (OSError, RuntimeError, KeyError, ValueError, EOFError, pickle.UnpicklingError):
            continue
    return result


def fit_group(weights, members, config, layer, projection, *, device=None, execution=None):
    options = config["loco"]
    width = weights[0].shape[-1]
    device = torch.device(device if device is not None else weights[0].device)
    weights = [w.to(device, dtype=torch.float32) for w in weights]
    model = config.get("loco_model_identity")
    if not capped_rank(options["rotation_rank"], width) or len(members) == 1:
        return dict(rotations={}, diagnostics={}, profile={}, history=[],
                    workspace=_group_workspace(weights, members, {}, device)), False
    if not model or not config.get("loco_cache_dir"):
        result = _fit_group(weights, members, options, device, execution)
        validate_rotations(result["rotations"], [members], width, options)
        return result, False
    stamp = dict(format=CACHE_FORMAT, model=model, layer=layer, projection=projection,
                 members=list(members), shape=list(weights[0].shape), options=options, device=device.type)
    # Old files include the memory budget in the fingerprint. Probe the
    # original key and the budget-independent key without weakening either.
    canonical = _without_memory_budget(stamp)
    directory = Path(config["loco_cache_dir"])
    directory.mkdir(parents=True, exist_ok=True)

    def cache_path(identity):
        return directory / f"layer_{layer}_{projection}_{_rotation_key(identity)}.pt"

    path = cache_path(canonical)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        budgets = dict.fromkeys((options.get("gpu_memory_fraction", .94), .94))
        legacy = [{**stamp, "options": {**options, "gpu_memory_fraction": fraction}} for fraction in budgets]
        for identity in (canonical, *legacy, None):
            if identity is None:
                identity = _legacy_rotation_index(directory, layer, projection).get(_rotation_key(canonical))
                if identity is None:
                    break
            candidate = cache_path(identity)
            if candidate.is_file():
                result = torch.load(candidate, map_location="cpu", weights_only=True)
                if result["stamp"] != identity:
                    raise ValueError(f"LoCO rotation cache fingerprint differs: {candidate}")
                validate_rotations(result["rotations"], [members], width, options)
                result["workspace"] = _group_workspace(weights, members, result["rotations"], device)
                return result, True
        result = _fit_group(weights, members, options, device, execution)
        validate_rotations(result["rotations"], [members], width, options)
        atomic_torch(path, {"stamp": canonical, **{k: v for k, v in result.items() if k != "workspace"}})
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
            "loco_peak_gpu_bytes": profile.get("peak_gpu_allocated_bytes", 0),
            "loco_peak_gpu_reserved_bytes": profile.get("peak_gpu_reserved_bytes", 0),
            **{f"loco_solver_{key}": None if cached else profile.get(key) for key in (
                "execution_device", "memory_mode_requested", "memory_mode_used", "batch_size_requested",
                "batch_size_used", "estimated_gpu_workspace_bytes", "oom_retry_count")},
            **{f"loco_solver_{key}": 0. if cached else profile.get(key) for key in (
                "optimization_forward_seconds", "optimization_backward_seconds", "adam_seconds",
                "transfer_seconds")}}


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


# Inference across a large MoE model can visit hundreds of rotations.
# Cap structured tensors per device and let rarely routed experts be evicted.
_RUNTIME_LIMIT = 256 * 1024**2
_runtime_lrus = {}
_runtime_lock = RLock()


def _versions(*tensors):
    try:
        return tuple(t._version for t in tensors)
    except RuntimeError:  # inference-mode tensors have no mutation counter
        return None


class LocoInputRotation(nn.Module):
    """Right multiply row batches by Q, i.e. Qᵀ x for column inputs."""

    def __init__(self, stored):
        super().__init__()
        self.register_buffer("u", stored["loco_u"])
        self.register_buffer("v", stored["loco_v"])

    def _evict_runtime(self):
        with _runtime_lock:
            for entries in _runtime_lrus.values():
                entries.pop(id(self), None)

    def _apply(self, fn, recurse=True):
        self._evict_runtime()
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._evict_runtime()
        return super()._load_from_state_dict(*args, **kwargs)

    def _cached_runtime(self, device, input_dtype):
        versions = _versions(self.u, self.v)
        key = (id(self.u), id(self.v), self.u.device, self.u.dtype, self.v.device,
               self.v.dtype, input_dtype, versions)
        with _runtime_lock:
            entries = _runtime_lrus.setdefault(device, OrderedDict())
            cached = entries.pop(id(self), None)
            if versions is not None and cached and cached[0]() is self and cached[1] == key:
                entries[id(self)] = cached
                if cached[4] is not None:
                    stream = torch.cuda.current_stream(device)
                    stream.wait_event(cached[4])
                    for tensor in (cached[2].x, cached[2].y, cached[2].h):
                        tensor.record_stream(stream)
                return cached[2]
            with torch.inference_mode(False):
                runtime = prepare_loco({"loco_u": self.u, "loco_v": self.v}, device)
            size = sum(t.numel() * t.element_size() for t in (runtime.x, runtime.y, runtime.h))
            budget = min(_RUNTIME_LIMIT, max(0, int(available(device, .94) / 4))) if device.type == "cuda" else _RUNTIME_LIMIT
            if versions is not None and size <= budget:
                used = sum(entry[3] for entry in entries.values())
                while used + size > budget:
                    used -= entries.popitem(last=False)[1][3]
                owner_id = id(self)

                def release(owner):
                    with _runtime_lock:
                        entry = entries.get(owner_id)
                        if entry and entry[0] is owner:
                            entries.pop(owner_id)

                ready = None
                if device.type == "cuda":
                    ready = torch.cuda.Event()
                    ready.record(torch.cuda.current_stream(device))
                entries[owner_id] = (weakref.ref(self, release), key, runtime, size, ready)
            return runtime

    def runtime_tensors(self):
        with _runtime_lock:
            return tuple(tensor for entries in _runtime_lrus.values()
                         if (entry := entries.get(id(self))) and entry[0]() is self
                         for tensor in (entry[2].x, entry[2].y, entry[2].h))

    def forward(self, x):
        return apply_loco(x.float(), self._cached_runtime(x.device, x.dtype)).to(x.dtype)
