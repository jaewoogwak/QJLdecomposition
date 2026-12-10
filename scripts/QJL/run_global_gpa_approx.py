#!/usr/bin/env python3
"""Extend an existing Global Full GPA run with factorized subspace rotations."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from tqdm import tqdm

import run_global_expert_alignment as base_run
from run_base_bundling import load_model
from rescode.evaluation import evaluate_fewshot
from rescode.merging.eval_summary import report_eval_summary
from rescode.qjl.activation_calibration import atomic_torch, get_execution_device
from rescode.qjl.global_expert_alignment import (PROJECTIONS, apply_rotation,
    compressed_expert_output, expert_output, reconstruct_projection, rotation_macs,
    similarity_metrics, storage_bytes, weighted_base)
from rescode.qjl.gpa_approx import (approximate_rotation, deviation_basis,
                                     rotation_diagnostics)
from rescode.qjl.model_adapter import model_spec_from_path, validate_model

FORMAT = "global-gpaapprox-v1"


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("align", "compress", "eval", "report", "sweep",
                                      "benchmark-forward"), required=True)
    p.add_argument("--source-dir", type=Path, required=True,
                   help="Existing Global Full GPA experiment directory")
    p.add_argument("--output-dir", type=Path,
                   help="Defaults to <source-dir>/gpaapprox; never writes to source stages")
    p.add_argument("--model-path", type=Path,
                   help="Defaults to the model recorded in the source manifest")
    p.add_argument("--methods", default="gpaapprox")
    p.add_argument("--layers", default="all")
    p.add_argument("--rotation-ranks", default="0,16,32,64,128,256,512")
    p.add_argument("--ranks", default="0,64,128,256", help="Residual SVD ranks")
    p.add_argument("--eval-ranks", default=None,
                   help="Optional subset of --ranks for evaluation")
    p.add_argument("--svd-driver", choices=("gesvd", "gesvdj"), default="gesvd")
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
    a.output_dir = (a.output_dir.expanduser().resolve() if a.output_dir else
                    a.source_dir / "gpaapprox")
    if a.output_dir == a.source_dir or a.source_dir in a.output_dir.parents and \
            a.output_dir.name in ("alignment", "checkpoints", "cache", "evaluation"):
        p.error("output directory must be separate from the source stages")
    if a.methods != "gpaapprox":
        p.error("this extension supports --methods gpaapprox only")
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


def method_id(rotation_rank):
    return f"gpaapprox_r{rotation_rank}"


def _source(a):
    path = a.source_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"source manifest missing: {path}")
    cfg = json.loads(path.read_text())
    if "gpafull" not in cfg["methods"]:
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


def _layer_config(a, cfg, layer, rotation_rank, source_stamp):
    return {"format": FORMAT, "source_digest": base_run.digest(cfg),
            "source_rotation": source_stamp, "layer": layer,
            "rotation_rank": rotation_rank,
            "svd_driver": a.svd_driver, "diagnostics_version": 3}


def _compression_config(a, cfg, layer, rotation_rank, source_stamp):
    return {**_layer_config(a, cfg, layer, rotation_rank, source_stamp),
            "residual_ranks": a.ranks}


def _manifest(a, cfg):
    return {"format": FORMAT, "source_dir": str(a.source_dir),
            "source_digest": base_run.digest(cfg),
            "model_identity": cfg["model_identity"],
            "architecture": cfg["architecture"],
            "algorithm": "svd(Q-I)-left-subspace-polar-v1"}


def _variant_root(a, rotation_rank):
    return a.output_dir / method_id(rotation_rank)


def _summarize_csv(paths, destination):
    rows = []
    for path in paths:
        rows.extend(base_run.read_csv(path))
    if rows:
        base_run.save_csv(destination, rows)


def _cached_alignment(a, cfg, layer, rotation_rank, stamp):
    root = _variant_root(a, rotation_rank) / "alignment"
    marker = root / f"layer_{layer}.complete.json"
    return base_run.is_complete(marker, _layer_config(a, cfg, layer, rotation_rank, stamp))


def align(a, model, cfg, groups):
    """One Q-I SVD per expert/projection; create independent rank artifacts."""
    for layer in tqdm(a.layers, desc="[gpaapprox align]", unit="layer"):
        source, stamp = _source_rotation(a, cfg, layer)
        pending = [rank for rank in a.rotation_ranks
                   if not (a.resume and _cached_alignment(a, cfg, layer, rank, stamp))]
        if not pending:
            continue
        active = {i for group in groups[str(layer)] if len(group) > 1 for i in group}
        transforms = {rank: {key: [None] * cfg["architecture"]["num_experts"]
                             for key in PROJECTIONS} for rank in pending}
        diagnostics = {rank: [] for rank in pending}
        aligned = {rank: {} for rank in pending}
        spectra = {}
        for key in tqdm(PROJECTIONS, desc=f"[gpaapprox] layer {layer}", leave=False):
            original = base_run.read_weights(model, layer, key, cfg)
            n = original[0].shape[1]
            device = base_run.work_device(n * n * 24,
                stage=f"approx layer {layer} {key}", requested=a.device)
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
                    metrics.update({"layer": layer, "method": method_id(rank),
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
        spectrum_path = a.output_dir / "q_minus_i_spectrum" / f"layer_{layer}.npz"
        spectrum_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = spectrum_path.with_name(spectrum_path.stem + f".tmp{os.getpid()}.npz")
        np.savez_compressed(tmp, **spectra)
        os.replace(tmp, spectrum_path)
        for rank in pending:
            root = _variant_root(a, rank) / "alignment"
            name = method_id(rank)
            path = root / f"layer_{layer}.pt"
            payload = {"format": FORMAT, "method": name, "layer": layer,
                       "source_digest": base_run.digest(cfg),
                       "source_rotation": stamp, "rotation_rank": rank,
                       "rotations": transforms[rank]}
            atomic_torch(path, payload)
            metrics_path = root / f"layer_{layer}_rotation_metrics.csv"
            base_run.save_csv(metrics_path, diagnostics[rank])
            required = [path, metrics_path, spectrum_path]
            alignment_rows = []
            for key, matrix in aligned[rank].items():
                directory = root / f"layer_{layer}_{key}"
                directory.mkdir(parents=True, exist_ok=True)
                npz = directory / "matrices.npz"
                tmp = directory / f"matrices.tmp{os.getpid()}.npz"
                np.savez_compressed(tmp, **matrix)
                os.replace(tmp, npz)
                required.append(npz)
                for metric_name, values in matrix.items():
                    selected = (values[np.triu_indices(len(values), k=1)]
                                if values.ndim == 2 else values)
                    alignment_rows.append({"method": name, "rotation_rank": rank,
                        "layer": layer, "projection": key, "stage": "after",
                        "metric": metric_name, "mean": float(np.mean(selected)),
                        "std": float(np.std(selected))})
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
            base_run.mark_complete(root / f"layer_{layer}.complete.json",
                _layer_config(a, cfg, layer, rank, stamp), required)
        del source, transforms, diagnostics, aligned, spectra
        gc.collect()
    for rank in a.rotation_ranks:
        valid = [layer for layer in cfg["layers"] if _cached_alignment(a, cfg,
            layer, rank, _source_rotation(a, cfg, layer, load=False)[1])]
        for filename, summary in (("rotation_metrics.csv", "rotation_metrics.csv"),
                                  ("metrics.csv", "alignment_summary.csv")):
            paths = [_variant_root(a, rank) / "alignment" /
                     f"layer_{layer}_{filename}" for layer in valid]
            _summarize_csv(paths, _variant_root(a, rank) / summary)


def _compression_complete(a, cfg, layer, rotation_rank, stamp):
    root = _variant_root(a, rotation_rank) / "compression"
    return base_run.is_complete(root / f"layer_{layer}.complete.json",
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
                _, stamp = _source_rotation(a, cfg, layer, load=False)
                if _compression_complete(a, cfg, layer, rotation_rank, stamp):
                    paths.append(root / "compression" / f"layer_{layer}" / filename)
            _summarize_csv(paths, root / summary)


def compress(a, model, cfg, groups):
    """Rebuild frequency-weighted bases and exact residual SVDs for each rank."""
    for rotation_rank in tqdm(a.rotation_ranks, desc="[gpaapprox compress]", unit="rotation rank"):
        root = _variant_root(a, rotation_rank)
        method = method_id(rotation_rank)
        for layer in tqdm(a.layers, desc=f"[compress] {method}", leave=False):
            _, stamp = _source_rotation(a, cfg, layer, load=False)
            if a.resume and _compression_complete(a, cfg, layer, rotation_rank, stamp):
                continue
            if not _cached_alignment(a, cfg, layer, rotation_rank, stamp):
                raise FileNotFoundError(f"complete approximate alignment required: {method} layer {layer}")
            transform = torch.load(root / "alignment" / f"layer_{layer}.pt",
                                   map_location="cpu", weights_only=False)
            if transform["source_rotation"] != stamp or transform["rotation_rank"] != rotation_rank:
                raise ValueError("approximate alignment fingerprint differs")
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
                paths.append(target)
            base_run.mark_complete(root / "compression" / f"layer_{layer}.complete.json",
                _compression_config(a, cfg, layer, rotation_rank, stamp), paths)
            del state, transform, info, cal, held, spectrum
            gc.collect()
        _rebuild_compression_summaries(a, cfg)


def _install_dense(model, a, cfg, rotation_rank, residual_rank):
    """Dense BF16 eval preserves the native router and Accelerate offloading."""
    from accelerate import cpu_offload
    from accelerate.hooks import remove_hook_from_module
    root = _variant_root(a, rotation_rank)
    for layer in a.layers:
        _, stamp = _source_rotation(a, cfg, layer, load=False)
        if not _compression_complete(a, cfg, layer, rotation_rank, stamp):
            raise FileNotFoundError(f"incomplete compression: {method_id(rotation_rank)} layer {layer}")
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
    checkpoint_markers = []
    for layer in a.layers:
        _, stamp = _source_rotation(a, cfg, layer, load=False)
        marker = _variant_root(a, rotation_rank) / "compression" / f"layer_{layer}.complete.json"
        if not _compression_complete(a, cfg, layer, rotation_rank, stamp):
            raise FileNotFoundError(f"incomplete compression checkpoint: {marker}")
        checkpoint_markers.append(base_run.digest(json.loads(marker.read_text())))
    return {"format": FORMAT, "source_digest": base_run.digest(cfg),
            "method": method_id(rotation_rank), "rotation_rank": rotation_rank,
            "residual_rank": residual_rank, "layers": a.layers,
            "source_rotations": [_source_rotation(a, cfg, layer, load=False)[1]
                                 for layer in a.layers],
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
                    header=f"Global GPA approximation {method_id(rotation_rank)} residual r{residual_rank}")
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
                    "method": method_id(rotation_rank), "rotation_rank": rotation_rank,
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
            row = {"method": method_id(rotation_rank), "rotation_rank": rotation_rank,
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
    _, stamp = _source_rotation(a, cfg, layer, load=False)
    if not _compression_complete(a, cfg, layer, rotation_rank, stamp):
        raise FileNotFoundError("complete approximate compression required for benchmark")
    state = torch.load(_variant_root(a, rotation_rank) / "compression" /
                       f"layer_{layer}.pt", map_location="cpu", weights_only=False)
    experts = state["experts"]
    expert = a.benchmark_expert
    if expert < 0:
        expert = next((i for i, parts in experts.items()
                       if parts["gate"]["rotation"] is not None),
                      next(i for i, parts in experts.items()
                           if not parts["gate"]["singleton"]))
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
    payload = {"format": FORMAT, "method": method_id(rotation_rank),
        "layer": layer, "expert": expert, "residual_rank": residual_rank,
        "tokens": len(x), "device": str(device), "repeats": a.benchmark_repeats,
        "factorized_seconds": compact_seconds, "dense_seconds": dense_seconds,
        "relative_output_error": relative,
        "rotation_macs_per_token": sum(rotation_macs(
            small["experts"][expert][key]["rotation"]) for key in PROJECTIONS),
        "compressed_representation_bytes": storage_bytes(small, residual_rank)["total_bytes"],
        "dense_expert_bytes": sum(w.numel() * w.element_size() for w in dense.values())}
    out = (a.output_dir / "forward_benchmark" /
           f"layer_{layer}_{method_id(rotation_rank)}_residual_{residual_rank}.json")
    base_run.atomic_json(out, payload)
    return payload


def _mean(rows, field):
    values = [float(row[field]) for row in rows if row.get(field) not in (None, "", "None")]
    return sum(values) / len(values) if values else None


def report(a, cfg):
    """Comparable source/approximate summaries, per-projection rows and plots."""
    rotation_rows, projection_rows, compression_projection_rows, comparison = [], [], [], []
    for rank in a.rotation_ranks:
        root = _variant_root(a, rank)
        valid_layers = []
        for layer in cfg["layers"]:
            _, stamp = _source_rotation(a, cfg, layer, load=False)
            if _cached_alignment(a, cfg, layer, rank, stamp):
                valid_layers.append(layer)
        valid = set(valid_layers)
        rotations = [r for r in base_run.read_csv(root / "rotation_metrics.csv")
                     if int(r["layer"]) in valid]
        rotation_rows.extend(rotations)
        for key in PROJECTIONS:
            subset = [r for r in rotations if r["projection"] == key]
            if not subset:
                continue
            row = {"method": method_id(rank), "rotation_rank": rank,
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
            projection_rows.append(row)
        compression = [r for r in base_run.read_csv(root / "compression_summary.csv")
                       if int(r["layer"]) in valid]
        alignment_metrics = [r for r in base_run.read_csv(root / "alignment_summary.csv")
                             if int(r["layer"]) in valid]
        storage = [r for r in base_run.read_csv(root / "storage_summary.csv")
                   if int(r["layer"]) in valid]
        ffn = [r for r in base_run.read_csv(root / "expert_ffn_summary.csv")
               if int(r["layer"]) in valid]
        evaluations = {int(r["rank"]): r for r in base_run.read_csv(root / "eval_summary.csv")}
        for residual_rank in a.ranks:
            subset = [r for r in compression if int(r["rank"]) == residual_rank]
            sizes = [r for r in storage if int(r["rank"]) == residual_rank]
            ffn_subset = [r for r in ffn if int(r["rank"]) == residual_rank]
            row = {"method": method_id(rank), "rotation_rank": rank,
                   "residual_rank": residual_rank, "completed_layers": len(valid_layers)}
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
                    compression_projection_rows.append({"method": method_id(rank),
                        "rotation_rank": rank, "residual_rank": residual_rank,
                        "projection": key, "expert_rows": len(projection_subset),
                        **{field: _mean(projection_subset, field) for field in
                            ("residual_norm_ratio", "energy_retention",
                             "final_weight_relative_l2_bf16", "final_calibration_l2_bf16",
                             "final_heldout_l2_bf16")}})
            for metric in ("cosine", "cka", "frobenius", "normalized_frobenius",
                           "left_topk", "right_topk", "distance_fixed_center",
                           "distance_own_center"):
                row[f"alignment_after_{metric}"] = _mean(
                    [r for r in alignment_metrics if r["metric"] == metric], "mean")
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
            if residual_rank in evaluations:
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
                        else:
                            row.update(observed)
            comparison.append(row)
    base_run.save_csv(a.output_dir / "rotation_metrics.csv", rotation_rows)
    base_run.save_csv(a.output_dir / "rotation_summary_by_projection.csv", projection_rows)
    base_run.save_csv(a.output_dir / "compression_summary_by_projection.csv",
                      compression_projection_rows)
    source_rows = base_run.read_csv(a.source_dir / "summary.csv")
    for row in source_rows:
        comparison.append({"method": row["method"], "rotation_rank": "dense" if
            row["method"] == "gpafull" else "", "residual_rank": row["rank"],
            "completed_layers": len(cfg["layers"]), **row})
    base_run.save_csv(a.output_dir / "comparison_summary.csv", comparison)
    _plots(a, comparison, projection_rows)
    header = ("| Method | Rotation rank | Residual rank | Layers | BPW | "
              "Held-out L2 | ARC-E | ARC-C |\n|---|---:|---:|---:|---:|---:|---:|---:|")
    lines = ["# Approximate Full GPA", "", "Source: `" + str(a.source_dir) + "`", "",
             "Dense BF16 reconstruction is used for downstream evaluation. "
             "Rotation storage and MACs describe factorized inference.", "", header]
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


def _plots(a, comparison, projection_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = a.output_dir / "plots"
    out.mkdir(parents=True, exist_ok=True)
    for field, ylabel in (("deviation_energy_retention", "Q-I energy retained"),
                           ("aligned_weight_relative_l2", "Aligned weight relative L2"),
                           ("rotation_storage_bytes", "Rotation bytes per expert projection")):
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


def main(argv=None):
    a = arguments(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    cfg = _source(a)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    base_run.check_manifest(a.output_dir / "manifest.json", _manifest(a, cfg), a.resume)
    if a.mode == "report":
        report(a, cfg)
        return
    if a.mode == "benchmark-forward":
        print(benchmark_forward(a, cfg))
        return
    groups = _source_grouping(a, cfg) if a.mode in ("align", "compress", "sweep") else None
    model = None
    if a.mode in ("align", "compress", "sweep"):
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


if __name__ == "__main__":
    main()
