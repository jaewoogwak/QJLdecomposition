#!/usr/bin/env python3
"""Benchmark legacy Global Full GPA on real projection weights without calibration/eval."""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from tqdm import tqdm

from run_base_bundling import ensure_model_snapshot, load_model
from run_global_expert_alignment import (cuda_memory_state, model_load_fraction,
                                         read_weights, save_csv, work_device)
from rescode.qjl.activation_alignment import block_gpa, right_rotate
from rescode.qjl.model_adapter import validate_model


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--projection", choices=("gate", "up", "down"), default="gate")
    p.add_argument("--drivers", default="gesvdj,gesvd,auto")
    p.add_argument("--chunk-sizes", default="1,4,8,16,64")
    p.add_argument("--iterations", type=int, default=2)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    p.add_argument("--workspace-gpu-gib", type=float, default=10.0)
    p.add_argument("--gpu-memory-fraction", type=float, default=.94)
    p.add_argument("--output-dir", type=Path,
                   default=Path("results/global_gpa_benchmark/olmoe_layer0_gate"))
    a = p.parse_args(argv)
    a.model_path = a.model_path.expanduser().resolve()
    a.drivers = [x.strip() for x in a.drivers.split(",")]
    a.chunk_sizes = [int(x) for x in a.chunk_sizes.split(",")]
    if (not a.drivers or any(x not in ("gesvdj", "gesvd", "auto") for x in a.drivers)
            or not a.chunk_sizes or any(x not in (1, 4, 8, 16, 64) for x in a.chunk_sizes)
            or a.iterations < 1 or a.workspace_gpu_gib < 0):
        p.error("invalid driver, chunk size, iteration, or workspace setting")
    return a


def compare_alignment(weights, rotations, reference):
    similarities, errors = [], []
    for w, q, target in zip(weights, rotations, reference):
        aligned = right_rotate(w, q)
        similarities.append(float(torch.nn.functional.cosine_similarity(
            aligned.reshape(-1), target.to(aligned.device).reshape(-1), dim=0)))
        errors.append(float((aligned - target.to(aligned.device)).norm() /
                            target.norm().clamp_min(1e-30)))
    return sum(similarities) / len(similarities), max(errors)


def run(a):
    ensure_model_snapshot(a.model_path)
    model, _ = load_model(a.model_path, model_load_fraction(a))
    spec = validate_model(model)
    if not 0 <= a.layer < spec["num_layers"]:
        raise ValueError("layer outside model")
    cfg = {"model_path": str(a.model_path)}
    originals = read_weights(model, a.layer, a.projection, cfg)
    shape = tuple(originals[0].shape)
    print(f"[benchmark] {spec['model_type']} layer {a.layer} {a.projection} "
          f"experts={len(originals)} shape={shape}", flush=True)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    reference = None
    summaries, iterations = [], []
    cases = [(driver, chunk) for driver in a.drivers for chunk in a.chunk_sizes]
    # The established batch-64 Jacobi path is the comparison reference.
    if ("gesvdj", 64) in cases:
        cases.remove(("gesvdj", 64))
        cases.insert(0, ("gesvdj", 64))
    for driver, chunk in tqdm(cases, desc="[GPA benchmark]", unit="configuration"):
        stage = f"benchmark {a.projection} {driver} chunk{chunk}"
        matrix_bytes = len(originals) * originals[0].numel() * 4
        q_bytes = len(originals) * shape[1] * shape[1] * 4
        staged = rotations = identity = None
        try:
            device = work_device(matrix_bytes * 2 + q_bytes * 2,
                                 stage=stage, requested=a.device)
            memory_before = cuda_memory_state()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            staged = [w.to(device) for w in originals]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            rotations, metrics = block_gpa(staged, shape[1],
                max_iterations=a.iterations, solver="legacy", polar_backend="svd",
                svd_driver=driver, expert_chunk_size=chunk, profile_iterations=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            if reference is None:
                reference = [right_rotate(w, q).cpu() for w, q in zip(staged, rotations)]
                reference_name = f"{driver}/chunk{chunk}"
            cosine, max_error = compare_alignment(staged, rotations, reference)
            identity = torch.eye(shape[1], device=device)
            chosen = sorted(set((min(1, len(rotations) - 1), len(rotations) - 1)))
            orthogonality = max(float((q.transpose(-1, -2) @ q - identity).norm() /
                                      shape[1] ** .5)
                                for i in chosen for q in rotations[i])
            peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
            summaries.append({"driver": driver, "chunk_size": chunk,
                "device": str(device), "reference": reference_name,
                "driver_used": metrics["gpa_svd_driver_used"],
                "driver_reason": metrics.get("gpa_svd_driver_reason", "selected"),
                "experts": len(originals), "rows": shape[0], "columns": shape[1],
                "seconds": elapsed, "mean_iteration_seconds": sum(
                    item["seconds"] for item in metrics["alignment_iteration_profile"]) /
                    max(len(metrics["alignment_iteration_profile"]), 1),
                "peak_gpu_allocated_bytes": peak,
                "peak_gpu_reserved_bytes": (torch.cuda.max_memory_reserved(device)
                                            if device.type == "cuda" else 0),
                "gpu_allocated_before_bytes": memory_before["allocated_bytes"],
                "gpu_reserved_before_bytes": memory_before["reserved_bytes"],
                "gpu_free_before_bytes": memory_before["free_bytes"],
                "objective_loss": metrics["alignment_gpa_loss"],
                "orthogonality_sample_max": orthogonality,
                "aligned_weight_mean_cosine_vs_reference": cosine,
                "aligned_weight_max_relative_l2_vs_reference": max_error})
            iterations.extend({"driver": driver, "chunk_size": chunk, **entry}
                              for entry in metrics["alignment_iteration_profile"])
        except (RuntimeError, MemoryError) as error:
            summaries.append({"driver": driver, "chunk_size": chunk,
                              "device": a.device, "error": str(error)})
            print(f"[{stage}] failed: {error}", flush=True)
        finally:
            del staged, rotations, identity
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            save_csv(a.output_dir / "summary.csv", summaries)
            save_csv(a.output_dir / "iterations.csv", iterations)
    return summaries


if __name__ == "__main__":
    run(arguments())
