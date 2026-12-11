#!/usr/bin/env python3
"""Run factorized subspace rotations from cached or selective Global Full GPA."""
from __future__ import annotations

import argparse
import csv
import fcntl
import gc
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from tqdm import tqdm

import run_global_expert_alignment as base_run
from report_direct_gpa import write_report as write_direct_report
from run_base_bundling import load_model
from rescode.evaluation import evaluate_fewshot
from rescode.merging.eval_summary import report_eval_summary
from rescode.qjl.activation_calibration import atomic_torch, get_execution_device
from rescode.qjl.activation_alignment import ALIGNMENT_MAX_ITERATIONS, ALIGNMENT_TOL
from rescode.qjl.direct_gpa import (ALGORITHM as DIRECT_ALGORITHM, DirectGPASettings,
    factor_diagnostics, fit_direct_gpa, identity_objective)
from rescode.qjl.direct_gpa_batched import (ALGORITHM as BATCHED_DIRECT_ALGORITHM,
    BatchedGPAOptions, fit_direct_gpa_batched)
from rescode.qjl.global_expert_alignment import (PROJECTIONS, apply_rotation,
    compressed_expert_output, expert_output, reconstruct_projection, rotation_macs,
    similarity_metrics, storage_bytes, weight_cosine, weighted_base)
from rescode.qjl.gpa_approx import (approximate_rotation, deviation_basis,
                                     rotation_diagnostics)
from rescode.qjl.gpa_approx_weight import (ALGORITHM as WEIGHT_ALGORITHM,
    prepare_weight_rotation, weight_rotation_diagnostics)
from rescode.qjl.model_adapter import model_spec_from_path, validate_model

FORMAT = "global-gpaapprox-v1"
LEGACY = "gpaapprox"
WEIGHT = "gpaapprox_weight"
SELECTIVE = "gpaapprox_weight_selective"
SELECTIVE_FULL = "selective_full_gpa"
DIRECT = "gpa_direct_selective"
DIRECT_BATCHED_ROOT = "gpa_direct_selective_batched"
GROUP_FIRST = (SELECTIVE, DIRECT)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("align", "compress", "eval", "report", "sweep",
                                      "benchmark-forward"), required=True)
    p.add_argument("--source-dir", type=Path, required=True,
                   help="Source experiment containing calibration and groups")
    p.add_argument("--output-dir", type=Path,
                   help="Defaults to <source-dir>/<method>")
    p.add_argument("--model-path", type=Path,
                   help="Defaults to the model recorded in the source manifest")
    p.add_argument("--methods", choices=(LEGACY, WEIGHT, SELECTIVE, DIRECT), default=LEGACY)
    p.add_argument("--layers", default="all")
    p.add_argument("--rotation-ranks", default="0,16,32,64,128,256,512")
    p.add_argument("--ranks", default="0,64,128,256", help="Residual SVD ranks")
    p.add_argument("--eval-ranks", default=None,
                   help="Optional subset of --ranks for evaluation")
    p.add_argument("--svd-driver", choices=("gesvd", "gesvdj"), default="gesvd")
    p.add_argument("--full-gpa-svd-driver", choices=("gesvd", "gesvdj", "auto"),
                   default="gesvd", help="Selective Full GPA SVD driver")
    p.add_argument("--full-gpa-expert-chunk-size", type=int, choices=(1, 4, 8, 16, 64),
                   default=8, help="Selective Full GPA expert chunk size")
    p.add_argument("--direct-outer-iters", type=int, default=20)
    p.add_argument("--direct-inner-iters", type=int, default=5)
    p.add_argument("--direct-tol", type=float, default=1e-5)
    p.add_argument("--direct-lr", type=float, default=.1)
    p.add_argument("--direct-line-search-steps", type=int, default=10)
    p.add_argument("--direct-seed", type=int, default=42)
    p.add_argument("--direct-expert-chunk-size", type=int, default=4)
    p.add_argument("--direct-support-init", choices=("gradient",), default="gradient")
    p.add_argument("--direct-backend", choices=("sequential", "batched"), default="sequential")
    p.add_argument("--direct-memory-mode", choices=("auto", "resident", "staged"), default="auto")
    p.add_argument("--direct-profile", choices=("minimal", "detailed"), default="minimal")
    p.add_argument("--direct-line-search-mode", choices=("compact", "masked"), default="compact")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--heatmap-layers", default="0")
    p.add_argument("--task", default="arc_easy,arc_challenge")
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--eval-limit", type=int, default=0)
    p.add_argument("--gpu-memory-fraction", type=float, default=.94)
    p.add_argument("--benchmark-rotation-rank", type=int, default=64)
    p.add_argument("--benchmark-residual-rank", type=int, default=256)
    p.add_argument("--benchmark-expert", type=int, default=-1,
                   help="-1 selects the first non-singleton expert")
    p.add_argument("--benchmark-repeats", type=int, default=30)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    a = p.parse_args(argv)
    a.source_dir = a.source_dir.expanduser().resolve()
    output_method = (DIRECT_BATCHED_ROOT if a.methods == DIRECT and a.direct_backend == "batched"
                     else a.methods)
    a.output_dir = (a.output_dir.expanduser().resolve() if a.output_dir else
                    a.source_dir / output_method)
    if a.output_dir == a.source_dir or a.source_dir in a.output_dir.parents and \
            a.output_dir.name in ("alignment", "checkpoints", "cache", "evaluation"):
        p.error("output directory must be separate from the source stages")
    legacy_root = a.source_dir / LEGACY
    if a.methods == WEIGHT and (a.output_dir == legacy_root or legacy_root in a.output_dir.parents):
        p.error("weight-aware output must be separate from legacy gpaapprox results")
    if a.methods in GROUP_FIRST:
        a.output_dir = a.output_dir.resolve()
        allowed_root = a.source_dir / output_method
        if a.output_dir == a.source_dir or a.output_dir in a.source_dir.parents or (
                a.source_dir in a.output_dir.parents and
                a.output_dir != allowed_root and allowed_root not in a.output_dir.parents):
            p.error("selective output must use its method directory or a path outside the source")
    if a.methods == DIRECT:
        try:
            a.direct_settings = DirectGPASettings(**{
                name: getattr(a, "direct_" + name) for name in DirectGPASettings.__dataclass_fields__})
            a.direct_execution = BatchedGPAOptions(memory_mode=a.direct_memory_mode,
                gpu_memory_fraction=a.gpu_memory_fraction, profile=a.direct_profile,
                line_search_mode=a.direct_line_search_mode)
            if a.direct_backend == "sequential" and a.direct_memory_mode == "resident":
                p.error("--direct-memory-mode resident requires --direct-backend batched")
        except ValueError as error:
            p.error(str(error))
    try:
        a.rotation_ranks = sorted({int(x) for x in a.rotation_ranks.split(",")})
        a.ranks = sorted({int(x) for x in a.ranks.split(",")})
        a.eval_ranks = (sorted({int(x) for x in a.eval_ranks.split(",")})
                        if a.eval_ranks is not None else a.ranks)
    except ValueError:
        p.error("rotation and residual ranks must be comma-separated integers")
    if (not a.rotation_ranks or min(a.rotation_ranks) < 0 or not a.ranks or
            min(a.ranks) < 0 or a.eval_batch_size < 1 or a.eval_limit < 0 or
            not a.eval_ranks or not set(a.eval_ranks).issubset(a.ranks) or
            a.benchmark_repeats < 1 or not 0 < a.gpu_memory_fraction <= 1):
        p.error("invalid rank or evaluation setting")
    return a


def method_id(rotation_rank, method=LEGACY):
    return f"{method}_r{rotation_rank}"


def _source(a):
    path = a.source_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"source manifest missing: {path}")
    cfg = json.loads(path.read_text())
    if a.methods not in GROUP_FIRST and "gpafull" not in cfg["methods"]:
        raise ValueError("source experiment does not include gpafull")
    model_path = a.model_path.expanduser().resolve() if a.model_path else Path(cfg["model_path"])
    if str(model_path) != cfg["model_path"]:
        raise ValueError("model path differs from the source experiment")
    if base_run._model_identity(model_path) != cfg["model_identity"]:
        raise ValueError("model snapshot fingerprint differs from source")
    if json.loads(json.dumps(model_spec_from_path(model_path))) != cfg["architecture"]:
        raise ValueError("model architecture differs from source")
    a.model_path = model_path
    layers = base_run.select(a.layers, cfg["architecture"]["num_layers"])
    if not set(layers).issubset(cfg["layers"]):
        raise ValueError("selected layers are outside the source experiment")
    a.layers = layers
    a.heatmap_layers = ([] if a.heatmap_layers == "none" else
        base_run.select(a.heatmap_layers, cfg["architecture"]["num_layers"]))
    max_dim = max(shape[1] for shape in cfg["architecture"]["projection_shapes"].values())
    if max(a.rotation_ranks) > max_dim:
        raise ValueError("rotation rank exceeds the largest projection input width")
    if max(a.ranks) > min(min(shape) for shape in
                          cfg["architecture"]["projection_shapes"].values()):
        raise ValueError("residual rank exceeds a projection matrix dimension")
    if a.methods in GROUP_FIRST:
        a.layer_groups = _source_grouping(a, cfg)
        expected = list(range(cfg["architecture"]["num_experts"]))
        for layer in cfg["layers"]:
            groups = a.layer_groups[str(layer)]
            if any(not group for group in groups) or sorted(i for g in groups for i in g) != expected:
                raise ValueError(f"source grouping must partition the experts in layer {layer}")
    return cfg


def _source_rotation(a, cfg, layer, *, load=True):
    marker = a.source_dir / "alignment" / "gpafull" / f"layer_{layer}.complete.json"
    path = a.source_dir / "alignment" / "gpafull" / f"layer_{layer}.pt"
    if not marker.is_file() or not path.is_file():
        raise FileNotFoundError(f"Full GPA rotation cache missing: {path}")
    stamp = json.loads(marker.read_text())
    if not all(Path(name).is_file() and Path(name).stat().st_size == size
               for name, size in stamp.get("files", {}).items()):
        raise ValueError(f"Full GPA cache is incomplete: {marker}")
    transform = torch.load(path, map_location="cpu", weights_only=False, mmap=True) if load else None
    if load and (transform.get("format") != base_run.FORMAT or
            transform.get("calibration_digest") != base_run.digest(cfg) or
            transform.get("method_digest") != stamp["config_digest"] or
            transform.get("method") != "gpafull" or transform.get("layer") != layer):
        raise ValueError(f"Full GPA source fingerprint differs: {path}")
    return transform, {"marker_digest": base_run.digest(stamp),
                       "method_digest": stamp["config_digest"],
                       "rotation_file_size": path.stat().st_size,
                       "rotation_file_mtime_ns": path.stat().st_mtime_ns}


def _source_grouping(a, cfg):
    if not base_run.is_complete(a.source_dir / "groups.complete.json", cfg):
        raise ValueError("source grouping cache is incomplete")
    payload = json.loads((a.source_dir / "groups.json").read_text())
    if payload["calibration_digest"] != base_run.digest(cfg):
        raise ValueError("source grouping fingerprint differs")
    return payload["layers"]


def _active_experts(groups):
    return sorted({i for group in groups if len(group) >= 2 for i in group})


def _selective_gpa_config(a, cfg, layer):
    groups = a.layer_groups[str(layer)]
    return {"format": FORMAT, "method": SELECTIVE, "stage": SELECTIVE_FULL,
            "source_digest": base_run.digest(cfg), "layer": layer,
            "grouping_digest": base_run.digest(groups), "active_experts": _active_experts(groups),
            "gpa": {"solver": cfg.get("gpa_solver", "legacy"),
                    "polar_backend": cfg.get("gpa_polar_backend", "svd"),
                    "svd_driver": a.full_gpa_svd_driver,
                    "expert_chunk_size": a.full_gpa_expert_chunk_size,
                    "device": a.device, "objective": "weight",
                    "max_iterations": ALIGNMENT_MAX_ITERATIONS, "tolerance": ALIGNMENT_TOL}}


def _artifact_stamp(path):
    if not path.is_file():
        return None
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _rotation_source(a, cfg, layer, *, load=True):
    if a.methods == DIRECT:
        groups = a.layer_groups[str(layer)]
        return None, {"grouping_digest": base_run.digest(groups),
                      "active_experts": _active_experts(groups)}
    if a.methods != SELECTIVE:
        return _source_rotation(a, cfg, layer, load=load)
    path = a.output_dir / SELECTIVE_FULL / f"layer_{layer}.pt"
    marker = path.with_suffix(".complete.json")
    config = _selective_gpa_config(a, cfg, layer)
    if not base_run.is_complete(marker, config):
        return None, None
    stamp = {"config_digest": base_run.digest(config), "rotation_file": _artifact_stamp(path)}
    if not load:
        return None, stamp
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if payload["config"] != config:
        raise ValueError(f"Selective Full GPA fingerprint differs: {path}")
    return payload["rotations"], stamp


def _layer_config(a, cfg, layer, rotation_rank, source_stamp):
    result = {"format": FORMAT, "source_digest": base_run.digest(cfg),
            "source_rotation": source_stamp, "layer": layer,
            "rotation_rank": rotation_rank,
            "svd_driver": a.svd_driver, "diagnostics_version": 3}
    if a.methods in (WEIGHT, SELECTIVE):
        result.update(method=a.methods, algorithm=WEIGHT_ALGORITHM, diagnostics_version=1)
    if a.methods == SELECTIVE:
        result["device"] = a.device
    if a.methods == DIRECT:
        result.update(method=DIRECT, algorithm=DIRECT_ALGORITHM, device=a.device,
            model_identity=cfg["model_identity"], projections=cfg["architecture"]["projection_shapes"],
            solver=asdict(a.direct_settings), factor_dtype="float32", anchor_policy="first-active-fixed")
        if a.direct_backend == "batched":
            result.update(backend="batched", algorithm=BATCHED_DIRECT_ALGORITHM,
                          execution=asdict(a.direct_execution))
    return result


def _compression_config(a, cfg, layer, rotation_rank, source_stamp):
    result = {**_layer_config(a, cfg, layer, rotation_rank, source_stamp),
              "residual_ranks": a.ranks}
    if a.methods in GROUP_FIRST:
        path = _variant_root(a, rotation_rank) / "alignment" / f"layer_{layer}.pt"
        cache = a.source_dir / "cache" / "global_calibration"
        result.update(approximation=_artifact_stamp(path), calibration=[
            _artifact_stamp(cache / name) for name in (f"layer_{layer}.pt",
                f"covariance/calibration_layer_{layer}.pt", f"covariance/heldout_layer_{layer}.pt")])
    return result


def _manifest(a, cfg):
    result = {"format": FORMAT, "source_dir": str(a.source_dir),
            "source_digest": base_run.digest(cfg),
            "model_identity": cfg["model_identity"],
            "architecture": cfg["architecture"],
            "algorithm": (WEIGHT_ALGORITHM if a.methods in (WEIGHT, SELECTIVE) else
                          "svd(Q-I)-left-subspace-polar-v1")}
    if a.methods in GROUP_FIRST:
        result["method"] = a.methods
    if a.methods == DIRECT:
        result["backend"] = a.direct_backend
        result["algorithm"] = (BATCHED_DIRECT_ALGORITHM if a.direct_backend == "batched"
                               else DIRECT_ALGORITHM)
        if a.direct_backend == "batched":
            result["execution"] = asdict(a.direct_execution)
    return result


def _variant_root(a, rotation_rank):
    return a.output_dir / method_id(rotation_rank, a.methods)


def _summarize_csv(paths, destination, *, remove_empty=False):
    rows = []
    for path in paths:
        rows.extend(base_run.read_csv(path))
    if rows:
        base_run.save_csv(destination, rows)
    elif remove_empty:
        destination.unlink(missing_ok=True)


def _cached_alignment(a, cfg, layer, rotation_rank, stamp):
    root = _variant_root(a, rotation_rank) / "alignment"
    marker = root / f"layer_{layer}.complete.json"
    if stamp is None or not base_run.is_complete(marker, _layer_config(a, cfg, layer, rotation_rank, stamp)):
        return False
    if a.methods == SELECTIVE:
        spectrum_marker = a.output_dir / "q_minus_i_spectrum" / f"layer_{layer}.complete.json"
        return base_run.is_complete(spectrum_marker, _selective_spectrum_config(a, stamp))
    return True


def _selective_spectrum_config(a, stamp):
    return {"source_rotation": stamp, "method": a.methods,
            "svd_driver": a.svd_driver, "device": a.device}


def _cached_q_spectrum(a, cfg, layer, stamp):
    """Read the legacy spectrum only when its source and completion marker match."""
    legacy = argparse.Namespace(**vars(a))
    legacy.methods, legacy.output_dir = LEGACY, a.source_dir / LEGACY
    path = legacy.output_dir / "q_minus_i_spectrum" / f"layer_{layer}.npz"
    if not path.is_file() or not (legacy.output_dir / "manifest.json").is_file():
        return {}
    if json.loads((legacy.output_dir / "manifest.json").read_text()) != _manifest(legacy, cfg):
        return {}
    ranks = [int(p.name.removeprefix("gpaapprox_r"))
             for p in legacy.output_dir.glob("gpaapprox_r[0-9]*") if p.name.removeprefix("gpaapprox_r").isdigit()]
    for legacy.svd_driver in ("gesvd", "gesvdj"):
        for rank in ranks:
            marker = _variant_root(legacy, rank) / "alignment" / f"layer_{layer}.complete.json"
            if (_cached_alignment(legacy, cfg, layer, rank, stamp)
                    and str(path) in json.loads(marker.read_text())["files"]):
                with np.load(path) as data:
                    return {name: data[name] for name in data.files}
    return {}


def _fit_weight_projection(a, layer, key, device, original, rotations, pending,
                           active, transforms, diagnostics, spectra, weight_spectra,
                           cached_spectra):
    n = original[0].shape[1]
    selected = sorted(active) if a.methods == SELECTIVE else range(len(original))
    prepared = {}
    for i in tqdm(selected, desc=f"[W(Q-I) SVD] {key}", leave=False):
        weight = original[i]
        cached = rotations[i]
        q = None if cached is None else cached.squeeze(0).to(device=device, dtype=torch.float32)
        name = f"{key}_{i}"
        started = time.perf_counter()
        if name in cached_spectra:
            q_singular = torch.from_numpy(cached_spectra[name])
            q_source = "selective_cache" if a.methods == SELECTIVE else "legacy_cache"
        elif q is None:
            q_singular = torch.zeros(n)
            q_source = "identity"
        else:
            delta = q.clone()
            delta.diagonal().sub_(1)
            kwargs = {"driver": a.svd_driver} if q.is_cuda else {}
            q_singular = torch.linalg.svdvals(delta, **kwargs).cpu()
            del delta
            q_source = "computed"
        q_seconds = time.perf_counter() - started if q_source == "computed" else 0.
        spectra[name] = q_singular.numpy()
        fit = prepare_weight_rotation(weight.to(device), q, min(max(pending), n),
                                      svd_driver=a.svd_driver)
        weight_spectra[name] = fit.singular.cpu().numpy()
        weight_spectra[f"{name}_cumulative_energy"] = fit.cumulative.numpy()
        cpu_factors = {}
        for rank in pending:
            started = time.perf_counter()
            factors = fit.factors(min(rank, n))
            base_run.synchronize(device)
            factor_seconds = time.perf_counter() - started
            metrics, _ = weight_rotation_diagnostics(fit, factors, q_singular)
            cpu_factors[rank] = (None if factors is None else
                                 {field: tensor.cpu() for field, tensor in factors.items()})
            if i in active:
                transforms[rank][key][i] = cpu_factors[rank]
            metrics["factor_bytes_if_stored"] = metrics["rotation_storage_bytes"]
            metrics["factor_macs_if_applied"] = metrics["rotation_macs_per_token"]
            if i not in active:
                metrics["rotation_storage_bytes"] = 0
                metrics["rotation_macs_per_token"] = 0
            metrics.update({"layer": layer, "method": method_id(rank, a.methods),
                "rotation_rank_requested": rank, "projection": key, "expert": i,
                "singleton": i not in active, "execution_device": str(device),
                "zero_deviation": not bool(torch.count_nonzero(q_singular)),
                "zero_weight_deviation": fit.energy_total == 0.,
                "q_minus_i_spectrum_source": q_source,
                "q_minus_i_svd_seconds": q_seconds,
                "weight_deviation_svd_seconds": fit.svd_seconds,
                "shared_setup_seconds": fit.setup_seconds,
                "factorization_seconds": factor_seconds,
                "approximation_seconds": factor_seconds})
            if a.methods == SELECTIVE:
                metrics["rank_fit_and_diagnostics_seconds"] = time.perf_counter() - started
            diagnostics[rank].append(metrics)
        prepared[i] = (fit.projected_weight.cpu(), cpu_factors)
        del fit, q, factors
    return prepared


def _weight_aligned_projection(original, prepared, rank, device, rows):
    aligned = list(original)
    for row, (i, (a_max, factors)) in zip(rows, prepared.items()):
        started = time.perf_counter()
        factor = factors[rank]
        if factor is not None:
            p, r = (factor[key].to(device) for key in ("p", "r"))
            a = a_max[:, :p.shape[1]].to(device)
            aligned[i] = (original[i].to(device) + (a @ r - a) @ p.T).cpu()
        row["alignment_seconds"] = time.perf_counter() - started
    return aligned


def _cosine_retention_rows(a, matrix, active, method, rank, layer, key, *, reference=None):
    within = []
    if reference is None:
        root = a.source_dir / "alignment_matrices"
        paths = [root / source / f"layer_{layer}" / key / stage / "matrices.npz"
                 for source, stage in (("original", "before"), ("gpafull", "after"))]
        if not all(path.is_file() for path in paths):
            return []
        with np.load(paths[0]) as none, np.load(paths[1]) as full:
            reference = (none["cosine"], full["cosine"])
    else:
        within = [("within_group", [pair for group in a.layer_groups[str(layer)]
                   for pair in combinations(group, 2)])]
    arrays = (reference[0], matrix["cosine"], reference[1])
    rows = []
    scopes = [("all", combinations(range(len(arrays[0])), 2)),
              ("non_singleton", combinations(sorted(active), 2)), *within]
    for scope, pairs in scopes:
        pairs = list(pairs)
        if not pairs:
            continue
        i, j = np.asarray(pairs).T
        low, approx, high = [float(x[i, j].mean()) for x in arrays]
        rows.append({"method": method, "rotation_rank": rank, "layer": layer,
                     "projection": key, "scope": scope, "expert_pairs": len(pairs),
                     "cosine_none": low, "cosine_approx": approx, "cosine_full": high,
                     "full_gpa_cosine_improvement_retention":
                         (approx - low) / (high - low) if abs(high - low) > 1e-12 else None})
    return rows


def _save_spectrum(path, spectra):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + f".tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **spectra)
    os.replace(tmp, path)


def _fit_selective_full_gpa(a, model, cfg, layer):
    config = _selective_gpa_config(a, cfg, layer)
    active = config["active_experts"]
    settings = config["gpa"]
    fit_args = argparse.Namespace(gpa_solver=settings["solver"],
        gpa_polar_backend=settings["polar_backend"], full_gpa_svd_driver=settings["svd_driver"],
        full_gpa_expert_chunk_size=settings["expert_chunk_size"], full_gpa_device=settings["device"])
    root = a.output_dir / SELECTIVE_FULL
    path = root / f"layer_{layer}.pt"
    marker = path.with_suffix(".complete.json")
    marker.unlink(missing_ok=True)
    rotations, metadata, required = {}, {}, []
    for key in PROJECTIONS:
        original = base_run.read_weights(model, layer, key, cfg)
        full_weights = list(original)
        rotations[key] = [None] * len(original)
        if active:
            qs, weights, gpa, seconds, device = base_run._gpa_fit(
                [original[i] for i in active], fit_args, "gpafull", layer, key)
            for i, q, weight in zip(active, qs, weights, strict=True):
                rotations[key][i] = q
                full_weights[i] = weight
            del qs, weights
        else:
            gpa, seconds, device = {}, 0., "none"
        metadata[key] = {"gpa": gpa, "full_gpa_seconds": seconds, "execution_device": device,
                         "full_gpa_peak_gpu_allocated_bytes": gpa.get("gpu_peak_allocated_bytes", 0)}
        center = sum(original) / len(original)
        before = similarity_metrics(original, reference_center=center, top_k=cfg["singular_top_k"])
        full = (similarity_metrics(full_weights, reference_center=center, top_k=cfg["singular_top_k"])
                if active else before)
        for stage, matrices in (("original", before), ("full", full)):
            metrics = root / f"layer_{layer}_{key}_{stage}.npz"
            _save_spectrum(metrics, matrices)
            required.append(metrics)
        del original, full_weights, center
    meta_path = root / f"layer_{layer}_metadata.json"
    total = cfg["architecture"]["num_experts"]
    base_run.atomic_json(meta_path, {"config": config, "projections": metadata,
        "counts": {"total_expert_count": total, "singleton_expert_count": total - len(active),
                   "non_singleton_expert_count": len(active), "gpa_processed_expert_count": len(active),
                   "skipped_expert_count": total - len(active)}})
    atomic_torch(path, {"config": config, "rotations": rotations})
    base_run.mark_complete(marker, config, [path, meta_path, *required])


@torch.no_grad()
def _direct_projection(a, layer, key, rank, original, active):
    rotations = [None] * len(original)
    rows = [{} for _ in original]
    selected = [original[i] for i in active]
    n = original[0].shape[1]
    width = min(rank, n)
    if width and active:
        m = original[0].shape[0]
        batched = a.direct_backend == "batched"
        chunk = 1 if batched else min(len(active), a.direct_settings.expert_chunk_size)
        sketch = min(n, width + 8)
        workspace = 4 * ((chunk + 11) * m * n + 10 * n * sketch + 10 * sketch**2)
        device = base_run.work_device(
            workspace, requested=a.device, stage=f"Direct GPA layer {layer} {key} rank {rank}")
        try:
            if batched:
                fit = fit_direct_gpa_batched(selected, width, device=device, settings=a.direct_settings,
                                             svd_driver=a.svd_driver, options=a.direct_execution)
            else:
                fit = fit_direct_gpa(selected, width, device=device, settings=a.direct_settings,
                                     svd_driver=a.svd_driver)
        except torch.cuda.OutOfMemoryError as error:
            raise RuntimeError(f"Direct GPA ran out of CUDA memory at layer {layer}, {key}, rank {rank}. "
                               "Reduce --direct-expert-chunk-size.") from error
        for index, factor, row in zip(active, fit.rotations, fit.experts, strict=True):
            rotations[index], rows[index] = factor, row
        profile, history = fit.profile, fit.history
    else:
        device = torch.device("cpu")
        objective = identity_objective(selected)
        profile = {"objective_before": objective, "objective_after": objective,
                   "outer_iterations": 0, "converged": True,
                   "stop_reason": "rank_zero" if active else "no_active_experts",
                   "initialization_seconds": 0., "p_optimization_seconds": 0.,
                   "procrustes_seconds": 0., "alignment_seconds": 0.,
                   "accepted_p_updates": 0, "rejected_p_updates": 0, "rolled_back_p_updates": 0,
                   "execution_device": "none", "peak_gpu_allocated_bytes": 0,
                   "peak_gpu_reserved_bytes": 0, "backend": a.direct_backend,
                   "memory_mode_used": "none", "batch_size_used": 0,
                   "profile_mode": a.direct_profile, "transfer_seconds": 0., "qr_seconds": 0.,
                   "line_search_seconds": 0., "procrustes_calls": 0, "qr_calls": 0,
                   "svd_fallback_count": 0, "oom_retry_count": 0}
        history = [{"outer_iteration": 0, "objective": objective, "relative_improvement": 0.,
                    "elapsed_seconds": 0., "accepted": True}]

    aligned = list(original)
    active_set = set(active)
    common = {"method": method_id(rank, DIRECT), "rotation_rank": rank, "layer": layer,
              "projection": key}
    for i, (weight, factor) in enumerate(zip(original, rotations, strict=True)):
        if factor is not None:
            weight = weight.to(device)
            factor = {name: value.to(device) for name, value in factor.items()}
            aligned[i] = apply_rotation(weight, factor).cpu()
        rows[i].update(common, expert=i, singleton=i not in active_set,
            anchor=bool(active and i == active[0]), rotation_rank_requested=rank,
            **factor_diagnostics(weight, factor, svd_driver=a.svd_driver))
        del weight, factor
    if device.type == "cuda":
        profile["peak_gpu_allocated_bytes"] = max(
            profile["peak_gpu_allocated_bytes"], torch.cuda.max_memory_allocated(device))
        profile["peak_gpu_reserved_bytes"] = max(
            profile["peak_gpu_reserved_bytes"], torch.cuda.max_memory_reserved(device))
        torch.cuda.empty_cache()
    before = weight_cosine(original)
    after = weight_cosine(aligned) if any(factor is not None for factor in rotations) else before
    center = sum(aligned) / len(aligned)
    distances = [base_run._relative(center, weight) for weight in aligned]
    active_center = sum(aligned[i] for i in active) / len(active) if active else None
    active_distances = [base_run._relative(active_center, aligned[i]) for i in active]
    profile.update(common, rotation_rank_capped=width,
                   memory_mode_requested=a.direct_memory_mode,
                   batch_size_requested=a.direct_settings.expert_chunk_size, svd_driver=a.svd_driver,
                   active_expert_count=len(active),
                   total_expert_count=len(original), non_singleton_expert_count=len(active),
                   singleton_expert_count=len(original) - len(active),
                   actual_rotated_experts=sum(factor is not None for factor in rotations),
                   mean_normalized_distance_own_center=float(np.mean(distances)),
                   non_singleton_mean_normalized_distance_own_center=(
                       float(np.mean(active_distances)) if active_distances else None))
    return rotations, rows, profile, [{**common, **row} for row in history], before, after


def _align_direct(a, model, cfg):
    for layer in tqdm(a.layers, desc="[Direct GPA]", unit="layer"):
        _, stamp = _rotation_source(a, cfg, layer, load=False)
        for rank in a.rotation_ranks:
            if a.resume and _cached_alignment(a, cfg, layer, rank, stamp):
                continue
            root = _variant_root(a, rank) / "alignment"
            path = root / f"layer_{layer}.pt"
            marker = path.with_suffix(".complete.json")
            marker.unlink(missing_ok=True)
            rotations, diagnostics, profiles, history, artifacts = {}, [], [], [], []
            for key in PROJECTIONS:
                original = base_run.read_weights(model, layer, key, cfg)
                factors, rows, profile, trace, before, after = _direct_projection(
                    a, layer, key, rank, original, stamp["active_experts"])
                rotations[key] = factors
                diagnostics.extend(rows)
                profiles.append(profile)
                history.extend(trace)
                matrix = root / f"layer_{layer}_{key}" / "matrices.npz"
                _save_spectrum(matrix, {"cosine_none": before, "cosine": after})
                artifacts.append(matrix)
                del original
            config = _layer_config(a, cfg, layer, rank, stamp)
            atomic_torch(path, {"format": FORMAT, "method": method_id(rank, DIRECT),
                "layer": layer, "source_rotation": stamp, "rotation_rank": rank,
                "source_digest": base_run.digest(cfg), "config_digest": base_run.digest(config),
                "rotations": rotations})
            for name, rows in (("rotation_metrics", diagnostics), ("optimization_summary", profiles),
                               ("optimization_history", history)):
                artifact = root / f"layer_{layer}_{name}.csv"
                base_run.save_csv(artifact, rows)
                artifacts.append(artifact)
            base_run.mark_complete(marker, config, [path, *artifacts])


def align(a, model, cfg, groups):
    """Fit a shared basis per expert/projection and write independent rank artifacts."""
    if a.methods == DIRECT:
        _align_direct(a, model, cfg)
        return
    selective = a.methods == SELECTIVE
    weight_aware = a.methods in (WEIGHT, SELECTIVE)
    for layer in tqdm(a.layers, desc="[gpaapprox align]", unit="layer"):
        source, stamp = _rotation_source(a, cfg, layer, load=not selective)
        if stamp is None:
            _fit_selective_full_gpa(a, model, cfg, layer)
            _, stamp = _rotation_source(a, cfg, layer, load=False)
        pending = [rank for rank in a.rotation_ranks
                   if not (a.resume and _cached_alignment(a, cfg, layer, rank, stamp))]
        if not pending:
            continue
        active = set(_active_experts(groups[str(layer)]))
        references = {}
        profiles = {rank: [] for rank in pending}
        if selective:
            source, stamp = _rotation_source(a, cfg, layer)
            full_root = a.output_dir / SELECTIVE_FULL
            full_meta = json.loads((full_root / f"layer_{layer}_metadata.json").read_text())
        transforms = {rank: {key: [None] * cfg["architecture"]["num_experts"]
                             for key in PROJECTIONS} for rank in pending}
        diagnostics = {rank: [] for rank in pending}
        aligned = {rank: {} for rank in pending}
        spectra, weight_spectra = {}, {}
        spectrum_path = a.output_dir / "q_minus_i_spectrum" / f"layer_{layer}.npz"
        weight_spectrum_path = a.output_dir / "weight_deviation_spectrum" / f"layer_{layer}.npz"
        spectrum_marker = spectrum_path.with_suffix(".complete.json")
        spectrum_config = _selective_spectrum_config(a, stamp)
        spectra_ready = selective and base_run.is_complete(spectrum_marker, spectrum_config)
        cached_spectra = _cached_q_spectrum(a, cfg, layer, stamp) if a.methods == WEIGHT else {}
        if spectra_ready:
            with np.load(spectrum_path) as data:
                cached_spectra = dict(data)
        for key in tqdm(PROJECTIONS, desc=f"[gpaapprox] layer {layer}", leave=False):
            original = base_run.read_weights(model, layer, key, cfg)
            n = original[0].shape[1]
            device = (torch.device("cpu") if selective and not active else
                      base_run.work_device(n * n * 24,
                          stage=f"approx layer {layer} {key}", requested=a.device))
            if weight_aware:
                if selective:
                    references[key] = []
                    for stage in ("original", "full"):
                        with np.load(full_root / f"layer_{layer}_{key}_{stage}.npz") as data:
                            references[key].append(dict(data))
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                prepared = _fit_weight_projection(
                    a, layer, key, device, original, source[key], pending, active,
                    transforms, diagnostics, spectra, weight_spectra, cached_spectra)
                center = sum(original) / len(original)
                profile_rows = {}
                for rank in pending:
                    rows = diagnostics[rank][-len(prepared):] if prepared else []
                    weights = _weight_aligned_projection(
                        original, prepared, rank, device, rows)
                    if selective:
                        shared = sum(row["q_minus_i_svd_seconds"] + row["weight_deviation_svd_seconds"] +
                                     row["shared_setup_seconds"] for row in rows)
                        rank_seconds = sum(row["rank_fit_and_diagnostics_seconds"] + row["alignment_seconds"]
                                           for row in rows)
                        profile_rows[rank] = {
                            "method": method_id(rank, a.methods), "rotation_rank": rank,
                            "layer": layer, "projection": key, **full_meta["counts"],
                            "full_gpa_seconds": full_meta["projections"][key]["full_gpa_seconds"],
                            "full_gpa_peak_gpu_allocated_bytes":
                                full_meta["projections"][key]["full_gpa_peak_gpu_allocated_bytes"],
                            "shared_approximation_seconds": shared,
                            "rank_approximation_seconds": rank_seconds,
                            "rotation_approximation_seconds": shared + rank_seconds}
                    aligned[rank][key] = (references[key][0] if selective and (rank == 0 or not active)
                        else similarity_metrics(weights, reference_center=center, top_k=cfg["singular_top_k"]))
                    del weights
                if selective:
                    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
                    for rank, row in profile_rows.items():
                        profiles[rank].append({**row, "approximation_peak_gpu_allocated_bytes": peak})
                del original, prepared, center
                continue
            cached_bases = []
            for i in tqdm(range(len(original)), desc=f"[Q-I SVD] {key}", leave=False):
                cached = source[key][i]
                q = (torch.eye(n, dtype=torch.float32, device=device) if cached is None
                     else cached.squeeze(0).to(device=device, dtype=torch.float32))
                if q.shape != (n, n):
                    raise ValueError(f"Full GPA Q shape differs at layer {layer} {key} expert {i}")
                started = time.perf_counter()
                basis, singular = deviation_basis(q, min(max(pending), n),
                                                   svd_driver=a.svd_driver)
                base_run.synchronize(device)
                svd_seconds = time.perf_counter() - started
                singular_cpu = singular.cpu()
                spectra[f"{key}_{i}"] = singular_cpu.numpy()
                cached_bases.append((basis.cpu(), singular_cpu, svd_seconds))
                del basis, singular, q
            for rank in pending:
                aligned_weights = []
                for i, weight in enumerate(original):
                    cached = source[key][i]
                    q = (torch.eye(n, dtype=torch.float32, device=device) if cached is None
                         else cached.squeeze(0).to(device=device, dtype=torch.float32))
                    basis_cpu, singular_cpu, svd_seconds = cached_bases[i]
                    basis = basis_cpu.to(device)
                    singular = singular_cpu.to(device)
                    started = time.perf_counter()
                    factors = (approximate_rotation(q, basis, min(rank, n))
                               if cached is not None else None)
                    base_run.synchronize(device)
                    elapsed = time.perf_counter() - started
                    if factors is not None and i in active:
                        transforms[rank][key][i] = {name: tensor.cpu()
                            for name, tensor in factors.items()}
                    w = weight.to(device)
                    aligned_weight = apply_rotation(w, factors)
                    metrics = rotation_diagnostics(q, w, factors, singular,
                                                   elapsed_seconds=elapsed)
                    metrics["factor_bytes_if_stored"] = metrics["rotation_storage_bytes"]
                    metrics["factor_macs_if_applied"] = metrics["rotation_macs_per_token"]
                    if i not in active:
                        metrics["rotation_storage_bytes"] = 0
                        metrics["rotation_macs_per_token"] = 0
                    metrics.update({"layer": layer, "method": method_id(rank, a.methods),
                        "rotation_rank_requested": rank, "projection": key,
                        "expert": i, "singleton": i not in active,
                        "zero_deviation": not bool(torch.count_nonzero(singular)),
                        "q_minus_i_svd_seconds": svd_seconds,
                        "execution_device": str(device)})
                    diagnostics[rank].append(metrics)
                    aligned_weights.append(aligned_weight.cpu())
                    del basis, singular, q
                metric = similarity_metrics(aligned_weights, top_k=cfg["singular_top_k"])
                aligned[rank][key] = metric
                del aligned_weights
            del original, cached_bases
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if not spectra_ready:
            _save_spectrum(spectrum_path, spectra)
            if weight_aware:
                _save_spectrum(weight_spectrum_path, weight_spectra)
            if selective:
                base_run.mark_complete(spectrum_marker, spectrum_config,
                                       [spectrum_path, weight_spectrum_path])
        for rank in pending:
            root = _variant_root(a, rank) / "alignment"
            name = method_id(rank, a.methods)
            path = root / f"layer_{layer}.pt"
            marker = path.with_suffix(".complete.json")
            if selective:
                marker.unlink(missing_ok=True)
            payload = {"format": FORMAT, "method": name, "layer": layer,
                       "source_digest": base_run.digest(cfg),
                       "source_rotation": stamp, "rotation_rank": rank,
                       "rotations": transforms[rank]}
            atomic_torch(path, payload)
            metrics_path = root / f"layer_{layer}_rotation_metrics.csv"
            required = [path, spectrum_path]
            if diagnostics[rank]:
                base_run.save_csv(metrics_path, diagnostics[rank])
                required.append(metrics_path)
            elif selective:
                metrics_path.unlink(missing_ok=True)
            if selective:
                profile_path = root / f"layer_{layer}_selective_profile.csv"
                base_run.save_csv(profile_path, profiles[rank])
                required.append(profile_path)
            alignment_rows, retention_rows = [], []
            if weight_aware:
                required.append(weight_spectrum_path)
            for key, matrix in aligned[rank].items():
                directory = root / f"layer_{layer}_{key}"
                directory.mkdir(parents=True, exist_ok=True)
                npz = directory / "matrices.npz"
                tmp = directory / f"matrices.tmp{os.getpid()}.npz"
                np.savez_compressed(tmp, **matrix)
                os.replace(tmp, npz)
                required.append(npz)
                before, full = references.get(key, (None, None))
                cosine_reference = (before["cosine"], full["cosine"]) if selective else None
                if weight_aware:
                    retention_rows.extend(_cosine_retention_rows(
                        a, matrix, active, name, rank, layer, key, reference=cosine_reference))
                stages = [("after", matrix)]
                if selective:
                    stages.extend([("original", before), (SELECTIVE_FULL, full)])
                for stage, matrices in stages:
                    for metric_name, values in matrices.items():
                        selected = (values[np.triu_indices(len(values), k=1)]
                                    if values.ndim == 2 else values)
                        alignment_rows.append({"method": name, "rotation_rank": rank,
                            "layer": layer, "projection": key, "stage": stage,
                            "metric": metric_name, "mean": float(np.mean(selected)) if selected.size else None,
                            "std": float(np.std(selected)) if selected.size else None,
                            **({"fixed_center_reference": "original_expert_mean"}
                               if weight_aware and metric_name == "distance_fixed_center" else {})})
                distances = directory / "center_distances.csv"
                base_run.save_csv(distances, [{"method": name, "rotation_rank": rank,
                    "layer": layer, "projection": key, "expert": i,
                    "distance_own_center": float(matrix["distance_own_center"][i]),
                    "distance_fixed_center": float(matrix["distance_fixed_center"][i])}
                    for i in range(len(matrix["distance_own_center"]))])
                required.append(distances)
                if layer in a.heatmap_layers:
                    base_run._plot_matrices(directory, matrix)
                    required += [directory / f"{name}.png" for name in
                                 ("cosine", "cka", "frobenius", "normalized_frobenius",
                                  "left_topk", "right_topk")]
            alignment_metrics_path = root / f"layer_{layer}_metrics.csv"
            base_run.save_csv(alignment_metrics_path, alignment_rows)
            required.append(alignment_metrics_path)
            if retention_rows:
                retention_path = root / f"layer_{layer}_cosine_retention.csv"
                base_run.save_csv(retention_path, retention_rows)
                required.append(retention_path)
            base_run.mark_complete(marker,
                _layer_config(a, cfg, layer, rank, stamp), required)
        del source, transforms, diagnostics, aligned, spectra
        gc.collect()
    for rank in a.rotation_ranks:
        valid = [layer for layer in cfg["layers"] if _cached_alignment(a, cfg,
            layer, rank, _rotation_source(a, cfg, layer, load=False)[1])]
        for filename, summary in (("rotation_metrics.csv", "rotation_metrics.csv"),
                                  ("metrics.csv", "alignment_summary.csv")):
            paths = [_variant_root(a, rank) / "alignment" /
                     f"layer_{layer}_{filename}" for layer in valid]
            _summarize_csv(paths, _variant_root(a, rank) / summary, remove_empty=selective)


def _compression_complete(a, cfg, layer, rotation_rank, stamp):
    root = _variant_root(a, rotation_rank) / "compression"
    if a.methods in GROUP_FIRST and not _cached_alignment(a, cfg, layer, rotation_rank, stamp):
        return False
    return stamp is not None and base_run.is_complete(root / f"layer_{layer}.complete.json",
        _compression_config(a, cfg, layer, rotation_rank, stamp))


def _load_calibration(a, cfg, layer):
    root = a.source_dir / "cache" / "global_calibration"
    if not base_run.is_complete(root / f"layer_{layer}.complete.json", cfg):
        raise ValueError(f"source calibration is incomplete for layer {layer}")
    info = torch.load(root / f"layer_{layer}.pt", map_location="cpu", weights_only=False)
    cal = torch.load(root / "covariance" / f"calibration_layer_{layer}.pt",
                     map_location="cpu", weights_only=False)
    held = torch.load(root / "covariance" / f"heldout_layer_{layer}.pt",
                      map_location="cpu", weights_only=False)
    return info, cal, held


def _rebuild_compression_summaries(a, cfg):
    for rotation_rank in a.rotation_ranks:
        root = _variant_root(a, rotation_rank)
        files = ("base.csv", "compression.csv", "ffn.csv", "storage.csv")
        names = ("base_summary.csv", "compression_summary.csv",
                 "expert_ffn_summary.csv", "storage_summary.csv")
        for filename, summary in zip(files, names):
            paths = []
            for layer in cfg["layers"]:
                _, stamp = _rotation_source(a, cfg, layer, load=False)
                if _compression_complete(a, cfg, layer, rotation_rank, stamp):
                    paths.append(root / "compression" / f"layer_{layer}" / filename)
            _summarize_csv(paths, root / summary)


def compress(a, model, cfg, groups):
    """Rebuild frequency-weighted bases and exact residual SVDs for each rank."""
    for rotation_rank in tqdm(a.rotation_ranks, desc="[gpaapprox compress]", unit="rotation rank"):
        root = _variant_root(a, rotation_rank)
        method = method_id(rotation_rank, a.methods)
        for layer in tqdm(a.layers, desc=f"[compress] {method}", leave=False):
            _, stamp = _rotation_source(a, cfg, layer, load=False)
            if a.resume and _compression_complete(a, cfg, layer, rotation_rank, stamp):
                continue
            if not _cached_alignment(a, cfg, layer, rotation_rank, stamp):
                raise FileNotFoundError(f"complete approximate alignment required: {method} layer {layer}")
            marker = root / "compression" / f"layer_{layer}.complete.json"
            if a.methods in GROUP_FIRST:
                marker.unlink(missing_ok=True)
            transform = torch.load(root / "alignment" / f"layer_{layer}.pt",
                                   map_location="cpu", weights_only=False)
            if (transform["source_rotation"] != stamp or transform["rotation_rank"] != rotation_rank
                    or transform.get("method") != method):
                raise ValueError("approximate alignment fingerprint differs")
            if a.methods == DIRECT and transform.get("config_digest") != base_run.digest(
                    _layer_config(a, cfg, layer, rotation_rank, stamp)):
                raise ValueError("Direct GPA alignment configuration differs")
            info, cal, held = _load_calibration(a, cfg, layer)
            layer_groups = groups[str(layer)]
            device = base_run.work_device(512 * 1024**2,
                stage=f"compress {method} layer {layer}", requested=a.device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            state = {"format": FORMAT, "layer": layer, "method": method,
                     "rotation_rank": rotation_rank, "source_digest": base_run.digest(cfg),
                     "source_rotation": stamp, "groups": layer_groups,
                     "bases": {}, "experts": {}, "max_rank": max(a.ranks),
                     "compression_device": str(device)}
            base_rows, rows, ffn_rows, storage_rows, spectrum = [], [], [], [], {}
            base_run.synchronize(device); started = time.perf_counter()
            for key in tqdm(PROJECTIONS, desc=f"[compress] layer {layer}", leave=False):
                original = base_run.read_weights(model, layer, key, cfg)
                state["bases"][key] = {}
                for gid, group in enumerate(layer_groups):
                    if len(group) == 1:
                        i = group[0]
                        state["bases"][key][gid] = original[i].to(torch.bfloat16).cpu()
                        state["experts"].setdefault(i, {})[key] = {
                            "group": gid, "singleton": True, "rotation": None,
                            "u": None, "v": None}
                        base_rows.append({"method": method, "rotation_rank": rotation_rank,
                            "layer": layer, "projection": key, "group": gid,
                            "group_size": 1, "expert": i,
                            "base_weight_relative_l2_fp32": 0.0,
                            "base_calibration_l2_fp32": 0.0,
                            "base_heldout_l2_fp32": 0.0})
                        for rank in a.ranks:
                            rows.append({"method": method, "rotation_rank": rotation_rank,
                                "layer": layer, "projection": key, "group": gid,
                                "group_size": 1, "expert": i, "rank": rank,
                                "residual_norm_ratio": 0.0, "energy_retention": 1.0,
                                "svd_truncation_relative_original": 0.0,
                                "theoretical_weight_relative_l2_fp32": 0.0,
                                "theoretical_calibration_l2_fp32": 0.0,
                                "theoretical_heldout_l2_fp32": 0.0})
                        continue
                    selected = [(i, apply_rotation(original[i].to(device),
                        transform["rotations"][key][i])) for i in group]
                    base = weighted_base([w for _, w in selected],
                                         info["frequency"][group])
                    state["bases"][key][gid] = base.to(torch.bfloat16).cpu()
                    for i, w in selected:
                        factors = transform["rotations"][key][i]
                        residual = w - base
                        u, singular, vh = torch.linalg.svd(residual, full_matrices=False)
                        k = min(max(a.ranks), len(singular))
                        state["experts"].setdefault(i, {})[key] = {
                            "group": gid, "singleton": False, "rotation": factors,
                            "u": (u[:, :k] * singular[:k]).to(torch.bfloat16).cpu(),
                            "v": vh[:k].to(torch.bfloat16).cpu()}
                        spectrum[f"{key}_{i}"] = singular.cpu().numpy()
                        b_orig = original[i].to(device)
                        base_effective = apply_rotation(base, factors, transpose=True)
                        base_rows.append({"method": method, "rotation_rank": rotation_rank,
                            "layer": layer, "projection": key, "group": gid,
                            "group_size": len(group), "expert": i,
                            "base_weight_relative_l2_fp32": base_run._relative(base_effective, b_orig),
                            "base_calibration_l2_fp32": base_run._output_error(b_orig, base_effective,
                                cal["experts"][i][key]["covariance"]),
                            "base_heldout_l2_fp32": base_run._output_error(b_orig, base_effective,
                                held["experts"][i][key]["covariance"])})
                        energy = singular.square(); total = energy.sum().clamp_min(1e-30)
                        for rank in a.ranks:
                            r = min(rank, len(singular))
                            theoretical = (base if r == 0 else
                                           base + (u[:, :r] * singular[:r]) @ vh[:r])
                            theoretical = apply_rotation(theoretical, factors, transpose=True)
                            rows.append({"method": method, "rotation_rank": rotation_rank,
                                "layer": layer, "projection": key, "group": gid,
                                "group_size": len(group), "expert": i, "rank": rank,
                                "residual_norm_ratio": float(torch.linalg.vector_norm(residual) /
                                    torch.linalg.vector_norm(b_orig).clamp_min(1e-30)),
                                "energy_retention": float(energy[:r].sum() / total),
                                "svd_truncation_relative_original": float(
                                    torch.sqrt(energy[r:].sum()) /
                                    torch.linalg.vector_norm(b_orig).clamp_min(1e-30)),
                                "theoretical_weight_relative_l2_fp32": base_run._relative(theoretical, b_orig),
                                "theoretical_calibration_l2_fp32": base_run._output_error(
                                    b_orig, theoretical, cal["experts"][i][key]["covariance"]),
                                "theoretical_heldout_l2_fp32": base_run._output_error(
                                    b_orig, theoretical, held["experts"][i][key]["covariance"])})
                    del selected, base
                del original
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            base_run.synchronize(device)
            seconds = time.perf_counter() - started
            state["compression_seconds"] = seconds
            peak = (torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)
            indexed = {(r["projection"], r["expert"], r["rank"]): r for r in rows}
            base_index = {(r["projection"], r["expert"]): r for r in base_rows}
            for key in PROJECTIONS:
                original = base_run.read_weights(model, layer, key, cfg)
                for i, w in enumerate(original):
                    for rank in a.ranks:
                        estimated = reconstruct_projection(state, key, i, rank)
                        record = indexed[(key, i, rank)]
                        record.update({"final_weight_relative_l2_bf16": base_run._relative(estimated, w),
                            "final_calibration_l2_bf16": base_run._output_error(
                                w, estimated, cal["experts"][i][key]["covariance"]),
                            "final_heldout_l2_bf16": base_run._output_error(
                                w, estimated, held["experts"][i][key]["covariance"])})
                        if rank == 0:
                            base_index[(key, i)].update({
                                "base_weight_relative_l2_bf16": record["final_weight_relative_l2_bf16"],
                                "base_calibration_l2_bf16": record["final_calibration_l2_bf16"],
                                "base_heldout_l2_bf16": record["final_heldout_l2_bf16"]})
                del original
            samples = info.get("samples", {})
            if samples:
                originals = [dict(zip(PROJECTIONS, matrices)) for matrices in zip(*(
                    base_run.read_weights(model, layer, key, cfg) for key in PROJECTIONS))]
                for i, original in enumerate(originals):
                    for split, x in samples.items():
                        x = x.float(); y = expert_output(original, x)
                        base_output = compressed_expert_output(state, i, 0, x)
                        for rank in a.ranks:
                            estimated = compressed_expert_output(state, i, rank, x)
                            ffn_rows.append({"method": method, "rotation_rank": rotation_rank,
                                "layer": layer, "group": state["experts"][i]["gate"]["group"],
                                "group_size": len(layer_groups[state["experts"][i]["gate"]["group"]]),
                                "expert": i, "split": split, "rank": rank,
                                "base_ffn_relative_l2": base_run._relative(base_output, y),
                                "final_ffn_relative_l2": base_run._relative(estimated, y)})
                del originals
            path = root / "compression" / f"layer_{layer}.pt"
            atomic_torch(path, state)
            original_count = int(sum(np.prod(shape) for shape in
                cfg["architecture"]["projection_shapes"].values()) *
                cfg["architecture"]["num_experts"])
            macs = sum(rotation_macs(part["rotation"]) for parts in
                       state["experts"].values() for part in parts.values())
            for rank in a.ranks:
                sizes = storage_bytes(state, rank)
                storage_rows.append({"method": method, "rotation_rank": rotation_rank,
                    "layer": layer, "rank": rank, **sizes,
                    "original_routed_bytes": original_count * 2,
                    "effective_bpw": sizes["total_bytes"] * 8 / original_count,
                    "compression_ratio": original_count * 2 / sizes["total_bytes"],
                    "rotation_macs_all_expert_projections": macs,
                    "checkpoint_file_bytes": path.stat().st_size,
                    "compression_seconds": seconds, "peak_gpu_allocated_bytes": peak,
                    "execution_device": str(device)})
            layer_dir = root / "compression" / f"layer_{layer}"
            spectrum_path = layer_dir / "residual_spectrum.npz"
            layer_dir.mkdir(parents=True, exist_ok=True)
            tmp = layer_dir / f"residual_spectrum.tmp{os.getpid()}.npz"
            np.savez_compressed(tmp, **spectrum)
            os.replace(tmp, spectrum_path)
            paths = [path, spectrum_path]
            for filename, records in (("base.csv", base_rows),
                                      ("compression.csv", rows),
                                      ("ffn.csv", ffn_rows),
                                      ("storage.csv", storage_rows)):
                target = layer_dir / filename
                base_run.save_csv(target, records)
                if a.methods != DIRECT or records:
                    paths.append(target)
            base_run.mark_complete(marker, _compression_config(a, cfg, layer, rotation_rank, stamp), paths)
            del state, transform, info, cal, held, spectrum
            gc.collect()
        _rebuild_compression_summaries(a, cfg)


def _install_dense(model, a, cfg, rotation_rank, residual_rank):
    """Dense BF16 eval preserves the native router and Accelerate offloading."""
    from accelerate import cpu_offload
    from accelerate.hooks import remove_hook_from_module
    root = _variant_root(a, rotation_rank)
    for layer in a.layers:
        _, stamp = _rotation_source(a, cfg, layer, load=False)
        if not _compression_complete(a, cfg, layer, rotation_rank, stamp):
            raise FileNotFoundError(f"incomplete compression: {method_id(rotation_rank, a.methods)} layer {layer}")
        state = torch.load(root / "compression" / f"layer_{layer}.pt",
                           map_location="cpu", weights_only=False)
        if (state["source_digest"] != base_run.digest(cfg) or
                state["source_rotation"] != stamp or
                residual_rank > state["max_rank"]):
            raise ValueError("approximate checkpoint fingerprint or rank differs")
        block = model.model.layers[layer].mlp
        for i in range(len(block.experts)):
            old = block.experts[i]
            offloaded = any(p.is_meta for p in old.parameters())
            try:
                device = get_execution_device(old)
            except RuntimeError:
                device = get_execution_device(block)
            tensors = {key: reconstruct_projection(state, key, i, residual_rank,
                dtype=torch.bfloat16, device="cpu" if offloaded else device)
                for key in PROJECTIONS}
            new = base_run.DenseExpert(tensors)
            if offloaded:
                new = cpu_offload(new, execution_device=device)
            remove_hook_from_module(old, recurse=True)
            block.experts[i] = new
        del state
        gc.collect()


def _eval_signature(a, cfg, rotation_rank, residual_rank):
    checkpoint_markers, source_rotations = [], []
    for layer in a.layers:
        _, stamp = _rotation_source(a, cfg, layer, load=False)
        marker = _variant_root(a, rotation_rank) / "compression" / f"layer_{layer}.complete.json"
        if not _compression_complete(a, cfg, layer, rotation_rank, stamp):
            raise FileNotFoundError(f"incomplete compression checkpoint: {marker}")
        provenance = json.loads(marker.read_text())
        if a.methods in GROUP_FIRST:
            provenance["checkpoint"] = _artifact_stamp(marker.with_name(f"layer_{layer}.pt"))
        checkpoint_markers.append(base_run.digest(provenance))
        source_rotations.append(stamp)
    return {"format": FORMAT, "source_digest": base_run.digest(cfg),
            "method": method_id(rotation_rank, a.methods), "rotation_rank": rotation_rank,
            "residual_rank": residual_rank, "layers": a.layers,
            "source_rotations": source_rotations,
            "checkpoint_markers": checkpoint_markers,
            "tasks": a.task, "eval_limit": a.eval_limit,
            "eval_batch_size": a.eval_batch_size, "evaluation": "dense-bf16-v1"}


def evaluate(a, cfg):
    for rotation_rank in tqdm(a.rotation_ranks, desc="[gpaapprox eval]", unit="rotation rank"):
        root = _variant_root(a, rotation_rank)
        rows = {(int(row["rank"])): row for row in
                base_run.read_csv(root / "eval_summary.csv")}
        storage_rows = base_run.read_csv(root / "storage_summary.csv")
        for residual_rank in a.eval_ranks:
            path = root / "evaluation" / f"rank_{residual_rank}" / "eval_metrics.json"
            signature = _eval_signature(a, cfg, rotation_rank, residual_rank)
            if a.resume and path.is_file():
                old = json.loads(path.read_text())
                if old.get("request_signature") == signature:
                    payload = old
                else:
                    payload = None
            else:
                payload = None
            if payload is None:
                model, tokenizer = load_model(a.model_path, a.gpu_memory_fraction)
                _install_dense(model, a, cfg, rotation_rank, residual_rank)
                path.parent.mkdir(parents=True, exist_ok=True)
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                result = evaluate_fewshot(model, tokenizer, a.task, 0,
                    eval_batch_size=a.eval_batch_size,
                    output_path=str(path.parent / "lm_eval.txt"),
                    limit=a.eval_limit or None)
                seconds = time.perf_counter() - started
                summary = report_eval_summary(result, a.task,
                    str(path.parent / "lm_eval.txt"),
                    header=f"Global GPA approximation {method_id(rotation_rank, a.methods)} residual r{residual_rank}")
                subset = [row for row in storage_rows if int(row["rank"]) == residual_rank
                          and int(row["layer"]) in a.layers]
                if len(subset) != len(a.layers):
                    raise ValueError("storage accounting is incomplete for evaluation")
                storage = {key: sum(int(float(row[key])) for row in subset)
                           for key in ("base_bytes", "residual_bytes", "rotation_bytes",
                                       "total_bytes", "original_routed_bytes",
                                       "rotation_macs_all_expert_projections")}
                storage["effective_bpw"] = storage["total_bytes"] * 16 / storage["original_routed_bytes"]
                storage["compression_ratio"] = storage["original_routed_bytes"] / storage["total_bytes"]
                payload = {"format": FORMAT, "request_signature": signature,
                    "method": method_id(rotation_rank, a.methods), "rotation_rank": rotation_rank,
                    "rank": residual_rank, "task_results": result,
                    "task_summary": summary, "storage": storage,
                    "evaluation_seconds": seconds, "dense_evaluation": True,
                    "peak_gpu_allocated_bytes": [torch.cuda.max_memory_allocated(i)
                        for i in range(torch.cuda.device_count())]}
                base_run.atomic_json(path, payload)
                del model, tokenizer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            summary = payload["task_summary"]
            row = {"method": method_id(rotation_rank, a.methods), "rotation_rank": rotation_rank,
                "rank": residual_rank, "average_accuracy": summary["avg"],
                "average_acc_norm": summary["avg_norm"],
                "eval_limit": a.eval_limit, "eval_tasks": a.task,
                "eval_batch_size": a.eval_batch_size,
                "evaluation_seconds": payload["evaluation_seconds"],
                **payload["storage"]}
            for task, acc, norm in summary["tasks"]:
                row[f"{task}_acc"] = acc
                row[f"{task}_acc_norm"] = norm
            rows[residual_rank] = row
            base_run.save_csv(root / "eval_summary.csv", [rows[k] for k in sorted(rows)])


def benchmark_forward(a, cfg):
    """Actual factorized expert FFN timing, separate from dense model eval."""
    rotation_rank = a.benchmark_rotation_rank
    residual_rank = a.benchmark_residual_rank
    layer = a.layers[0]
    if rotation_rank not in a.rotation_ranks or residual_rank not in a.ranks:
        raise ValueError("benchmark ranks must be among configured rotation/residual ranks")
    _, stamp = _rotation_source(a, cfg, layer, load=False)
    if not _compression_complete(a, cfg, layer, rotation_rank, stamp):
        raise FileNotFoundError("complete approximate compression required for benchmark")
    state = torch.load(_variant_root(a, rotation_rank) / "compression" /
                       f"layer_{layer}.pt", map_location="cpu", weights_only=False)
    experts = state["experts"]
    expert = a.benchmark_expert
    if expert < 0:
        expert = next((i for i, parts in experts.items()
                       if parts["gate"]["rotation"] is not None),
                      next((i for i, parts in experts.items()
                            if not parts["gate"]["singleton"]), next(iter(experts))))
    if expert not in experts:
        raise ValueError("benchmark expert is not in the layer")
    info, _, _ = _load_calibration(a, cfg, layer)
    x = info["samples"]["heldout"].to(torch.bfloat16)
    device = base_run.work_device(512 * 1024**2,
        stage="factorized forward benchmark", requested=a.device)
    x = x.to(device)
    # Stage only one expert and its shared bases; no per-call host transfers.
    small = {"bases": {}, "experts": {expert: {}}}
    for key in PROJECTIONS:
        part = experts[expert][key]
        small["experts"][expert][key] = {name: (
            {k: v.to(device) for k, v in value.items()} if isinstance(value, dict)
            else value.to(device) if isinstance(value, torch.Tensor) else value)
            for name, value in part.items()}
        small["bases"][key] = {part["group"]:
            state["bases"][key][part["group"]].to(device)}
    dense = {key: reconstruct_projection(state, key, expert, residual_rank,
             dtype=torch.bfloat16, device=device) for key in PROJECTIONS}
    with torch.inference_mode():
        compact = compressed_expert_output(small, expert, residual_rank, x)
        reference = expert_output(dense, x)
        relative = base_run._relative(compact.float(), reference.float())
        def timed(action):
            for _ in range(3):
                action()
            base_run.synchronize(device)
            start = time.perf_counter()
            for _ in range(a.benchmark_repeats):
                action()
            base_run.synchronize(device)
            return (time.perf_counter() - start) / a.benchmark_repeats
        compact_seconds = timed(lambda: compressed_expert_output(
            small, expert, residual_rank, x))
        dense_seconds = timed(lambda: expert_output(dense, x))
    payload = {"format": FORMAT, "method": method_id(rotation_rank, a.methods),
        "layer": layer, "expert": expert, "residual_rank": residual_rank,
        "tokens": len(x), "device": str(device), "repeats": a.benchmark_repeats,
        "factorized_seconds": compact_seconds, "dense_seconds": dense_seconds,
        "relative_output_error": relative,
        "rotation_macs_per_token": sum(rotation_macs(
            small["experts"][expert][key]["rotation"]) for key in PROJECTIONS),
        "compressed_representation_bytes": storage_bytes(small, residual_rank)["total_bytes"],
        "dense_expert_bytes": sum(w.numel() * w.element_size() for w in dense.values())}
    out = (a.output_dir / "forward_benchmark" /
           f"layer_{layer}_{method_id(rotation_rank, a.methods)}_residual_{residual_rank}.json")
    base_run.atomic_json(out, payload)
    return payload


def _mean(rows, field):
    values = [float(row[field]) for row in rows if row.get(field) not in (None, "", "None")]
    return sum(values) / len(values) if values else None


def _cosine_retention_summary(rows):
    summary = []
    for scope in ("all", "non_singleton", "within_group"):
        for key in (*PROJECTIONS, "all"):
            subset = [row for row in rows if row["scope"] == scope and
                      (key == "all" or row["projection"] == key)]
            pairs = sum(int(row["expert_pairs"]) for row in subset)
            if not pairs:
                continue
            values = {field: sum(float(row[field]) * int(row["expert_pairs"])
                                 for row in subset) / pairs
                      for field in ("cosine_none", "cosine_approx", "cosine_full")}
            improvement = values["cosine_full"] - values["cosine_none"]
            summary.append({"method": subset[0]["method"], "rotation_rank": subset[0]["rotation_rank"],
                "scope": scope, "projection": key, "expert_pairs": pairs, **values,
                "full_gpa_cosine_improvement_retention": (
                    (values["cosine_approx"] - values["cosine_none"]) / improvement
                    if abs(improvement) > 1e-12 else None)})
    return summary


def _legacy_comparison(a, cfg):
    legacy = argparse.Namespace(**vars(a))
    legacy.methods, legacy.output_dir = LEGACY, a.source_dir / LEGACY
    manifest = legacy.output_dir / "manifest.json"
    if not manifest.is_file() or json.loads(manifest.read_text()) != _manifest(legacy, cfg):
        return []
    stamps = {layer: _source_rotation(a, cfg, layer, load=False)[1] for layer in cfg["layers"]}
    rows = []
    for row in base_run.read_csv(legacy.output_dir / "comparison_summary.csv"):
        if not row["method"].startswith("gpaapprox_r") or int(row["residual_rank"]) not in a.ranks:
            continue
        rank, residual = row["rotation_rank"], row["residual_rank"]
        root = legacy.output_dir / row["method"]
        evaluation = root / "evaluation" / f"rank_{residual}" / "eval_metrics.json"
        if not evaluation.is_file():
            continue
        payload = json.loads(evaluation.read_text())
        signature = payload["request_signature"]
        layers = signature["layers"]
        if (layers != cfg["layers"] or signature["source_digest"] != base_run.digest(cfg) or
                signature["source_rotations"] != [stamps[layer] for layer in layers] or
                signature["method"] != row["method"] or signature["rotation_rank"] != int(rank) or
                signature["residual_rank"] != int(residual) or signature["tasks"] != a.task or
                signature["eval_limit"] != 0):
            continue
        markers = [root / "compression" / f"layer_{layer}.complete.json" for layer in layers]
        if not all(path.is_file() for path in markers):
            continue
        marker_data = [json.loads(path.read_text()) for path in markers]
        if (signature["checkpoint_markers"] != [base_run.digest(data) for data in marker_data] or
                not all(Path(name).is_file() and Path(name).stat().st_size == size
                        for data in marker_data for name, size in data["files"].items())):
            continue
        # The legacy runner used the aligned mean as its fixed center.
        row["legacy_distance_to_aligned_mean"] = row.pop("alignment_after_distance_fixed_center", None)
        row["fixed_center_reference"] = "aligned_expert_mean (legacy)"
        row.update(payload["storage"])
        row["average_accuracy"] = payload["task_summary"]["avg"]
        row["average_acc_norm"] = payload["task_summary"]["avg_norm"]
        for task, acc, norm in payload["task_summary"]["tasks"]:
            row[f"{task}_acc"], row[f"{task}_acc_norm"] = acc, norm
        rows.append(row)
    return rows


def report(a, cfg):
    """Comparable source/approximate summaries, per-projection rows and plots."""
    if a.methods == DIRECT:
        runs = []
        for rank in a.rotation_ranks:
            root = _variant_root(a, rank)
            valid, compressed, evaluations = [], [], {}
            for layer in a.layers:
                _, stamp = _rotation_source(a, cfg, layer, load=False)
                if _cached_alignment(a, cfg, layer, rank, stamp):
                    valid.append(layer)
                    if _compression_complete(a, cfg, layer, rank, stamp):
                        compressed.append(layer)
            if compressed == a.layers:
                for residual in a.ranks:
                    path = root / "evaluation" / f"rank_{residual}" / "eval_metrics.json"
                    if path.is_file():
                        payload = json.loads(path.read_text())
                        if payload.get("request_signature") == _eval_signature(a, cfg, rank, residual):
                            evaluations[residual] = payload
            runs.append((method_id(rank, DIRECT), rank, root, valid, compressed, evaluations))
        write_direct_report(a, cfg, runs)
        return
    rotation_rows, projection_rows, compression_projection_rows, comparison = [], [], [], []
    retention_rows, retention_summary, profile_summary = [], [], []
    selective = a.methods == SELECTIVE
    weight_aware = a.methods in (WEIGHT, SELECTIVE)
    for rank in a.rotation_ranks:
        root = _variant_root(a, rank)
        valid_layers, compressed_layers = [], []
        for layer in (a.layers if selective else cfg["layers"]):
            _, stamp = _rotation_source(a, cfg, layer, load=False)
            if _cached_alignment(a, cfg, layer, rank, stamp):
                valid_layers.append(layer)
                if _compression_complete(a, cfg, layer, rank, stamp):
                    compressed_layers.append(layer)
        valid = set(valid_layers)
        compressed = set(compressed_layers)
        retention = [row for layer in valid_layers for row in base_run.read_csv(
            root / "alignment" / f"layer_{layer}_cosine_retention.csv")] if weight_aware else []
        rank_retention = _cosine_retention_summary(retention)
        retention_rows.extend(retention)
        retention_summary.extend(rank_retention)
        profile = [row for layer in valid_layers for row in base_run.read_csv(
            root / "alignment" / f"layer_{layer}_selective_profile.csv")] if selective else []
        profile_summary.extend(profile)
        rotations = ([r for layer in valid_layers for r in base_run.read_csv(
            root / "alignment" / f"layer_{layer}_rotation_metrics.csv")] if selective else
            [r for r in base_run.read_csv(root / "rotation_metrics.csv") if int(r["layer"]) in valid])
        rotation_rows.extend(rotations)
        for key in PROJECTIONS:
            subset = [r for r in rotations if r["projection"] == key]
            if not subset:
                continue
            row = {"method": method_id(rank, a.methods), "rotation_rank": rank,
                   "projection": key, "layers": len(valid_layers),
                   "experts": len(subset),
                   "nonzero_deviation_experts": sum(r.get("zero_deviation") != "True"
                                                    for r in subset)}
            for field in ("deviation_energy_retention", "relative_rotation_error",
                          "relative_deviation_error", "aligned_weight_relative_l2",
                          "qhat_orthogonality_error", "gram_preservation_relative_error",
                          "subspace_leakage_relative", "rotation_storage_bytes",
                          "rotation_macs_per_token", "approximation_seconds",
                          "q_minus_i_svd_seconds"):
                denominator = ([r for r in subset if r.get("zero_deviation") != "True"]
                               if field == "deviation_energy_retention" else subset)
                row[field] = _mean(denominator, field)
            if weight_aware:
                for field in ("q_minus_i_projected_energy_retention",
                              "weight_deviation_energy_retention", "weight_deviation_stable_rank",
                              "weight_deviation_relative_norm", "weight_deviation_truncated_svd_relative_error",
                              "weight_deviation_approximation_relative_error", "p_orthogonality_error",
                              "r_orthogonality_error", "weight_deviation_svd_seconds",
                              "shared_setup_seconds", "factorization_seconds", "alignment_seconds"):
                    selected = ([r for r in subset if r["zero_weight_deviation"] != "True"]
                                if field == "weight_deviation_energy_retention" else subset)
                    row[field] = _mean(selected, field)
            projection_rows.append(row)
        compression = [r for r in base_run.read_csv(root / "compression_summary.csv")
                       if int(r["layer"]) in compressed]
        alignment_metrics = [r for r in base_run.read_csv(root / "alignment_summary.csv")
                             if int(r["layer"]) in valid]
        base_metrics = [r for r in base_run.read_csv(root / "base_summary.csv")
                        if int(r["layer"]) in compressed] if selective else []
        storage = [r for r in base_run.read_csv(root / "storage_summary.csv")
                   if int(r["layer"]) in compressed]
        ffn = [r for r in base_run.read_csv(root / "expert_ffn_summary.csv")
               if int(r["layer"]) in compressed]
        evaluations = {int(r["rank"]): r for r in base_run.read_csv(root / "eval_summary.csv")}
        for residual_rank in a.ranks:
            subset = [r for r in compression if int(r["rank"]) == residual_rank]
            sizes = [r for r in storage if int(r["rank"]) == residual_rank]
            ffn_subset = [r for r in ffn if int(r["rank"]) == residual_rank]
            row = {"method": method_id(rank, a.methods), "rotation_rank": rank,
                   "residual_rank": residual_rank, "completed_layers": len(valid_layers)}
            if weight_aware:
                row["compressed_layers"] = len(compressed_layers)
                row["fixed_center_reference"] = "original_expert_mean"
                for item in rank_retention:
                    prefix = f"{item['scope']}_{item['projection']}"
                    row[f"{prefix}_full_gpa_cosine_improvement_retention"] = item[
                        "full_gpa_cosine_improvement_retention"]
                    if selective:
                        for field in ("cosine_none", "cosine_full", "cosine_approx", "expert_pairs"):
                            row[f"{prefix}_{field}"] = item[field]
            if profile:
                for field in ("total_expert_count", "singleton_expert_count", "non_singleton_expert_count",
                              "gpa_processed_expert_count", "skipped_expert_count"):
                    row[field] = sum(int(r[field]) for r in profile if r["projection"] == PROJECTIONS[0])
                for field in ("full_gpa_seconds", "shared_approximation_seconds",
                              "rank_approximation_seconds", "rotation_approximation_seconds"):
                    row[field] = sum(float(r[field]) for r in profile)
                for field in ("full_gpa_peak_gpu_allocated_bytes", "approximation_peak_gpu_allocated_bytes"):
                    row[field] = max(int(r[field]) for r in profile)
            if base_metrics:
                for field in ("base_weight_relative_l2_fp32", "base_calibration_l2_fp32", "base_heldout_l2_fp32"):
                    row[field] = _mean(base_metrics, field)
            for field in ("residual_norm_ratio", "energy_retention",
                          "final_weight_relative_l2_bf16", "final_calibration_l2_bf16",
                          "final_heldout_l2_bf16", "theoretical_weight_relative_l2_fp32"):
                row[field] = _mean(subset, field)
                for key in PROJECTIONS:
                    projection_subset = [r for r in subset if r["projection"] == key]
                    if projection_subset:
                        row[f"{key}_{field}"] = _mean(projection_subset, field)
            for key in PROJECTIONS:
                projection_subset = [r for r in subset if r["projection"] == key]
                if projection_subset:
                    compression_projection_rows.append({"method": method_id(rank, a.methods),
                        "rotation_rank": rank, "residual_rank": residual_rank,
                        "projection": key, "expert_rows": len(projection_subset),
                        **{field: _mean(projection_subset, field) for field in
                            ("residual_norm_ratio", "energy_retention",
                             "final_weight_relative_l2_bf16", "final_calibration_l2_bf16",
                             "final_heldout_l2_bf16")}})
            stages = ("after", "original", SELECTIVE_FULL) if selective else ("after",)
            for stage in stages:
                for metric in ("cosine", "cka", "frobenius", "normalized_frobenius",
                               "left_topk", "right_topk", "distance_fixed_center", "distance_own_center"):
                    row[f"alignment_{stage}_{metric}"] = _mean([r for r in alignment_metrics
                        if r["stage"] == stage and r["metric"] == metric], "mean")
            row["calibration_ffn_relative_l2"] = _mean(
                [r for r in ffn_subset if r["split"] == "calibration"],
                "final_ffn_relative_l2")
            row["heldout_ffn_relative_l2"] = _mean(
                [r for r in ffn_subset if r["split"] == "heldout"],
                "final_ffn_relative_l2")
            if sizes:
                for field in ("base_bytes", "residual_bytes", "rotation_bytes",
                              "total_bytes", "original_routed_bytes",
                              "rotation_macs_all_expert_projections"):
                    row[field] = sum(int(float(r[field])) for r in sizes)
                row["effective_bpw"] = row["total_bytes"] * 16 / row["original_routed_bytes"]
                row["compression_ratio"] = row["original_routed_bytes"] / row["total_bytes"]
                row["compression_seconds"] = sum(float(r["compression_seconds"]) for r in sizes)
            if residual_rank in evaluations and set(a.layers).issubset(compressed):
                path = root / "evaluation" / f"rank_{residual_rank}" / "eval_metrics.json"
                if path.is_file():
                    payload = json.loads(path.read_text())
                    if payload.get("request_signature") == _eval_signature(a, cfg, rank, residual_rank):
                        observed = {k: v for k, v in evaluations[residual_rank].items()
                                    if k.endswith("_acc") or k.endswith("_acc_norm") or
                                    k in ("average_accuracy", "average_acc_norm", "evaluation_seconds")}
                        if a.eval_limit:
                            row["smoke_eval_limit"] = a.eval_limit
                            row["smoke_average_accuracy"] = observed.get("average_accuracy")
                        elif not weight_aware or a.layers == cfg["layers"]:
                            row.update(observed)
            comparison.append(row)
    base_run.save_csv(a.output_dir / "rotation_metrics.csv", rotation_rows)
    base_run.save_csv(a.output_dir / "rotation_summary_by_projection.csv", projection_rows)
    base_run.save_csv(a.output_dir / "compression_summary_by_projection.csv",
                      compression_projection_rows)
    if weight_aware:
        base_run.save_csv(a.output_dir / "cosine_retention_by_layer.csv", retention_rows)
        base_run.save_csv(a.output_dir / "cosine_retention_summary.csv", retention_summary)
    if selective:
        base_run.save_csv(a.output_dir / "selective_alignment_profile.csv", profile_summary)
    elif weight_aware:
        comparison.extend(_legacy_comparison(a, cfg))
    source_rows = base_run.read_csv(a.source_dir / "summary.csv")
    for row in source_rows:
        if weight_aware:
            if row["method"] != "original" and int(row["rank"]) not in a.ranks:
                continue
            row["fixed_center_reference"] = "original_expert_mean"
        comparison.append({"method": row["method"], "rotation_rank": "dense" if
            row["method"] == "gpafull" else "", "residual_rank": row["rank"],
            "completed_layers": len(cfg["layers"]), **row})
    base_run.save_csv(a.output_dir / "comparison_summary.csv", comparison)
    _plots(a, comparison, projection_rows, cfg)
    header = ("| Method | Rotation rank | Residual rank | Layers | BPW | "
              "Held-out L2 | ARC-E | ARC-C |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    lines = ["# Approximate Full GPA", "", "Source: `" + str(a.source_dir) + "`", "",
             "Dense BF16 reconstruction is used for downstream evaluation. "
             "Rotation storage and MACs describe factorized inference.", "", header]
    if weight_aware:
        lines[0] = "# Weight-aware Approximate Full GPA"
        lines[6:6] = ["Fixed-center distances use the original expert-weight mean. "
                      "Legacy approximate GPA distances to the aligned mean are labeled separately.", ""]
    if selective:
        lines[0] = "# Weight-aware Approximate Selective Full GPA"
        lines[6:8] = ["Full GPA fits one center per layer and projection across all non-singleton experts. "
                      "Cosine retention uses this selective Full GPA reference. Singleton weights enter "
                      "all-expert metrics in their original coordinates.", "",
                      "See `selective_alignment_profile.csv` for expert counts and timings. "
                      "Full GPA and shared approximation timings are reused across rank rows.", ""]
    for row in comparison:
        def fmt(field):
            value = row.get(field)
            if value in (None, "", "None"):
                return "pending"
            return f"{float(value):.4f}" if field != "completed_layers" else str(value)
        lines.append("| " + " | ".join((str(row["method"]),
            str(row.get("rotation_rank", "")), str(row.get("residual_rank", row.get("rank", ""))),
            fmt("completed_layers"), fmt("effective_bpw"),
            fmt("final_heldout_l2_bf16"), fmt("arc_easy_acc"),
            fmt("arc_challenge_acc"))) + " |")
    (a.output_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def _plots(a, comparison, projection_rows, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = a.output_dir / "plots"
    out.mkdir(parents=True, exist_ok=True)
    metrics = [("deviation_energy_retention", "Q-I spectral energy retained"),
               ("aligned_weight_relative_l2", "Aligned weight relative L2"),
               ("rotation_storage_bytes", "Rotation bytes per expert projection")]
    if a.methods in (WEIGHT, SELECTIVE):
        metrics += [("weight_deviation_energy_retention", "W(Q-I) spectral energy retained"),
                    ("q_minus_i_projected_energy_retention", "Q-I energy in the weight-aware subspace")]
    for field, ylabel in metrics:
        fig, ax = plt.subplots(figsize=(6, 4))
        for key in PROJECTIONS:
            rows = sorted((r for r in projection_rows if r["projection"] == key),
                          key=lambda r: int(r["rotation_rank"]))
            if rows:
                ax.plot([r["rotation_rank"] for r in rows], [r[field] for r in rows],
                        marker="o", label=key)
        ax.set(xlabel="Rotation rank", ylabel=ylabel)
        if ax.lines:
            ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"{field}.png", dpi=300)
        fig.savefig(out / f"{field}.pdf")
        plt.close(fig)
    spectra = {key: [] for key in PROJECTIONS}
    for path in sorted((a.output_dir / "q_minus_i_spectrum").glob("layer_*.npz")):
        if not path.is_file():
            continue
        with np.load(path) as data:
            for name in data.files:
                key = name.split("_")[0]
                if key in spectra and np.any(data[name]):
                    spectra[key].append(data[name])
    for key, arrays in spectra.items():
        if not arrays:
            continue
        mean = np.stack(arrays).mean(0)
        energy = np.stack([np.cumsum(values**2) /
            max(float(np.sum(values**2)), 1e-30) for values in arrays]).mean(0)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(np.arange(1, len(mean) + 1), mean)
        axes[0].set(xlabel="Singular index", ylabel="Mean singular value", title=key)
        axes[1].plot(np.arange(1, len(mean) + 1), energy)
        axes[1].set(xlabel="Rank", ylabel="Cumulative energy", ylim=(0, 1.02))
        fig.tight_layout()
        fig.savefig(out / f"q_minus_i_spectrum_{key}.png", dpi=300)
        fig.savefig(out / f"q_minus_i_spectrum_{key}.pdf")
        plt.close(fig)
    if a.methods in (WEIGHT, SELECTIVE):
        _plot_weight_comparisons(a, cfg, comparison, out, plt)
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    for row in comparison:
        if row.get("effective_bpw") not in (None, "", "None") and \
                row.get("average_accuracy") not in (None, "", "None"):
            ax.scatter(float(row["effective_bpw"]), float(row["average_accuracy"]),
                       label=f"{row['method']} res{row.get('residual_rank', row.get('rank'))}")
    ax.set(xlabel="Effective BPW", ylabel="ARC average accuracy")
    if ax.collections:
        ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "accuracy_vs_bpw.png", dpi=300)
    fig.savefig(out / "accuracy_vs_bpw.pdf")
    plt.close(fig)


def _plot_weight_comparisons(a, cfg, comparison, out, plt):
    fig, axes = plt.subplots(2, len(PROJECTIONS), figsize=(13, 7))
    for directory, label in (("q_minus_i_spectrum", "Q − I"),
                             ("weight_deviation_spectrum", "W(Q − I)")):
        spectra = {key: [] for key in PROJECTIONS}
        for layer in (a.layers if a.methods == SELECTIVE else cfg["layers"]):
            _, stamp = _rotation_source(a, cfg, layer, load=False)
            if not any(_cached_alignment(a, cfg, layer, rank, stamp) for rank in a.rotation_ranks):
                continue
            with np.load(a.output_dir / directory / f"layer_{layer}.npz") as data:
                for name in data.files:
                    key, expert = name.split("_", 1)
                    if expert.isdigit() and np.any(data[name]):
                        spectra[key].append(data[name].astype(np.float64))
        for col, key in enumerate(PROJECTIONS):
            if spectra[key]:
                values = np.stack(spectra[key])
                energy = np.cumsum(values ** 2, axis=1)
                axes[0, col].plot(np.arange(1, values.shape[1] + 1), values.mean(0), label=label)
                axes[1, col].plot(np.arange(1, values.shape[1] + 1),
                                  (energy / energy[:, -1:]).mean(0), label=label)
            axes[0, col].set(title=key, xlabel="Singular index", ylabel="Mean singular value")
            axes[1, col].set(xlabel="Rank", ylabel="Cumulative energy", ylim=(0, 1.02))
            if axes[0, col].lines:
                axes[0, col].legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"rotation_deviation_spectrum_comparison.{ext}", dpi=300)
    plt.close(fig)

    for residual in a.ranks:
        fig, ax = plt.subplots(figsize=(7, 5))
        rows = [row for row in comparison if str(row.get("residual_rank")) == str(residual)
                and row.get("effective_bpw") not in (None, "")
                and row.get("average_accuracy") not in (None, "")]
        for prefix, label in ((LEGACY, "Approximate GPA"), (WEIGHT, "Weight-aware GPA"),
                              (SELECTIVE, "Weight-aware Selective GPA")):
            variants = sorted((row for row in rows if row["method"].startswith(prefix + "_r")),
                              key=lambda row: int(row["rotation_rank"]))
            if variants:
                x = [float(row["effective_bpw"]) for row in variants]
                y = [100 * float(row["average_accuracy"]) for row in variants]
                ax.plot(x, y, "o-", label=label)
                for point_x, point_y, row in zip(x, y, variants):
                    ax.annotate(str(row["rotation_rank"]), (point_x, point_y), xytext=(4, 4),
                                textcoords="offset points", fontsize=7)
        for method, label in (("none", "None"), ("permutation", "Permutation"),
                              ("gpa256", "GPA 256"), ("gpafull", "Full GPA")):
            for row in rows:
                if row["method"] == method:
                    ax.scatter(float(row["effective_bpw"]), 100 * float(row["average_accuracy"]),
                               marker="D", label=label)
        ax.set(title=f"Residual rank {residual}", xlabel="Effective BPW", ylabel="ARC average accuracy (%)")
        if rows:
            ax.legend(fontsize=8)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"accuracy_vs_bpw_residual_{residual}.{ext}", dpi=300)
        plt.close(fig)


def _run(a, cfg):
    manifest_path = a.output_dir / "manifest.json"
    manifest = _manifest(a, cfg)
    if a.methods == DIRECT and a.direct_backend == "sequential" and manifest_path.is_file():
        legacy = {key: value for key, value in manifest.items() if key != "backend"}
        if json.loads(manifest_path.read_text()) == legacy:
            manifest = legacy
    base_run.check_manifest(manifest_path, manifest, a.resume)
    if a.mode == "report":
        report(a, cfg)
        return
    if a.mode == "benchmark-forward":
        print(benchmark_forward(a, cfg))
        return
    groups = None
    if a.mode in ("align", "compress", "sweep"):
        groups = a.layer_groups if a.methods in GROUP_FIRST else _source_grouping(a, cfg)
    model = None
    needs_model = a.mode in ("align", "compress", "sweep")
    if needs_model and a.methods in (WEIGHT, *GROUP_FIRST) and a.resume:
        stages = {"align": (_cached_alignment,), "compress": (_compression_complete,),
                  "sweep": (_cached_alignment, _compression_complete)}[a.mode]
        stamps = {layer: _rotation_source(a, cfg, layer, load=False)[1] for layer in a.layers}
        needs_model = any(not complete(a, cfg, layer, rank, stamps[layer])
                          for complete in stages for layer in a.layers for rank in a.rotation_ranks)
    if needs_model:
        model = base_run.load_staging_model(a.model_path)
        if json.loads(json.dumps(validate_model(model))) != cfg["architecture"]:
            raise ValueError("loaded model architecture differs from source")
    if a.mode in ("align", "sweep"):
        align(a, model, cfg, groups)
        report(a, cfg)
    if a.mode in ("compress", "sweep"):
        compress(a, model, cfg, groups)
        report(a, cfg)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if a.mode == "eval" or (a.mode == "sweep" and not a.skip_eval):
        evaluate(a, cfg)
        report(a, cfg)


def main(argv=None):
    a = arguments(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    cfg = _source(a)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    if a.methods in GROUP_FIRST:
        with (a.output_dir / ".experiment.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _run(a, cfg)
    else:
        _run(a, cfg)


if __name__ == "__main__":
    main()
