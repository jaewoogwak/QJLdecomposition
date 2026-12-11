#!/usr/bin/env python3
"""Compare Direct GPA execution backends on saved grouping and real weights."""
import argparse
from dataclasses import asdict, replace
from itertools import combinations
import statistics
from pathlib import Path

import numpy as np
import torch

import run_global_gpa_approx as runner
import run_global_expert_alignment as base
from rescode.qjl.direct_gpa import DirectGPASettings, factor_diagnostics, fit_direct_gpa
from rescode.qjl.direct_gpa_batched import BatchedGPAOptions, fit_direct_gpa_batched
from rescode.qjl.global_expert_alignment import (PROJECTIONS, apply_rotation,
    rotation_storage_bytes, weight_cosine, weighted_base)


def _scenario(value):
    if value == "sequential":
        return ("sequential", 4, "staged", "gesvd", "compact")
    parts = value.split(":")
    if len(parts) not in (3, 4, 5) or parts[0] != "batched":
        raise argparse.ArgumentTypeError("use sequential or batched:SIZE:MODE[:DRIVER[:SEARCH]]")
    backend, batch, memory = parts[:3]
    driver = parts[3] if len(parts) >= 4 else "gesvd"
    search = parts[4] if len(parts) == 5 else "compact"
    if (not batch.isdigit() or int(batch) < 1 or memory not in ("auto", "staged", "resident")
            or driver not in ("gesvd", "gesvdj") or search not in ("compact", "masked")):
        raise argparse.ArgumentTypeError(f"invalid scenario {value}")
    return backend, int(batch), memory, driver, search


def _arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--projections", nargs="+", choices=PROJECTIONS, default=PROJECTIONS)
    p.add_argument("--ranks", type=int, nargs="+", default=[256])
    p.add_argument("--scenarios", type=_scenario, nargs="+",
                   default=[_scenario(x) for x in ("sequential", "batched:8:resident", "batched:32:resident")])
    p.add_argument("--outer-iters", type=int, default=20)
    p.add_argument("--inner-iters", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--residual-rank", type=int, help="Measure BF16 compressed-weight L2 outside fit timing")
    p.add_argument("--gpu-memory-fraction", type=float, default=.94)
    p.add_argument("--profile", choices=("minimal", "detailed"), default="minimal")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    if min(a.ranks) < 1 or a.repeats < 1 or a.warmups < 0 or not 0 < a.gpu_memory_fraction <= 1:
        p.error("invalid ranks, repetitions, or GPU budget")
    if a.residual_rank is not None and a.residual_rank < 0:
        p.error("--residual-rank must be nonnegative")
    if a.scenarios[0][0] != "sequential":
        p.error("put sequential first as the numerical and speed reference")
    return a


def _quality(weights, rotations, device, positions, groups, reference, residual_rank, frequency):
    aligned, diagnostics = [], []
    max_relative = 0.
    for i, (weight, factor) in enumerate(zip(weights, rotations, strict=True)):
        if factor is None:
            aligned.append(weight)
        else:
            rotated = apply_rotation(weight.to(device), factor)
            aligned.append(rotated.cpu())
            diagnostics.append(factor_diagnostics(weight.to(device), factor))
        if reference is not None:
            max_relative = max(max_relative, base._relative(aligned[-1], reference[i]))
    cosine = weight_cosine(aligned)
    within = [pair for group in groups for pair in combinations(
        (positions[i] for i in group if i in positions), 2)]
    row = {"non_singleton_cosine": float(cosine[np.triu_indices(len(weights), k=1)].mean()),
           "within_group_cosine": float(cosine[tuple(np.array(within).T)].mean()) if within else None,
           "rotation_bytes": sum(rotation_storage_bytes(f) for f in rotations),
           "max_aligned_weight_l2_vs_sequential": max_relative}
    for field in ("p_orthogonality_error", "r_orthogonality_error", "qhat_orthogonality_error",
                  "gram_preservation_relative_error", "rotation_roundtrip_relative_error"):
        row["max_" + field] = max((x[field] for x in diagnostics), default=0.)
    if residual_rank is not None:
        errors = []
        for group in groups:
            if len(group) < 2:
                continue
            ids = [positions[i] for i in group]
            rotated = [aligned[i].to(device) for i in ids]
            shared = weighted_base(rotated, frequency[group])
            stored_base = shared.bfloat16().float()
            for i, w in zip(ids, rotated, strict=True):
                reconstructed = stored_base.clone()
                if residual_rank:
                    u, s, vh = torch.linalg.svd(w - shared, full_matrices=False)
                    k = min(residual_rank, len(s))
                    reconstructed.addmm_((u[:, :k] * s[:k]).bfloat16().float(),
                                         vh[:k].bfloat16().float())
                reconstructed = apply_rotation(reconstructed, rotations[i], transpose=True)
                errors.append(base._relative(reconstructed, weights[i].to(device)))
        row["residual_rank"] = residual_rank
        row["non_singleton_final_weight_relative_l2_bf16"] = statistics.mean(errors)
    return row, aligned


@torch.no_grad()
def main():
    a = _arguments()
    a.output_dir = a.output_dir.resolve()
    source = a.source_dir.expanduser().resolve()
    if a.output_dir == source or a.output_dir.is_relative_to(source):
        raise ValueError("use a separate benchmark output directory outside the source")
    config_args = runner.arguments(["--mode", "report", "--source-dir", str(source),
        "--methods", runner.DIRECT, "--layers", str(a.layer), "--ranks", "0",
        "--rotation-ranks", ",".join(map(str, a.ranks))])
    cfg = runner._source(config_args)
    settings = DirectGPASettings(outer_iters=a.outer_iters, inner_iters=a.inner_iters, seed=a.seed)
    groups = config_args.layer_groups[str(a.layer)]
    active = runner._active_experts(groups)
    if not active:
        raise ValueError("benchmark layer has no active experts")
    positions = {i: j for j, i in enumerate(active)}
    frequency = None
    if a.residual_rank is not None:
        path = source / "cache" / "global_calibration" / f"layer_{a.layer}.pt"
        frequency = torch.load(path, map_location="cpu", weights_only=False)["frequency"]
    device = torch.device(a.device)
    model = base.load_staging_model(config_args.model_path)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    base.atomic_json(a.output_dir / "benchmark_manifest.json", {
        "source_dir": str(source), "source_digest": base.digest(cfg), "layer": a.layer,
        "active_experts": active, "grouping_digest": base.digest(groups), "solver": asdict(settings),
        "warmups": a.warmups, "repeats": a.repeats, "device": a.device,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__, "gpu_memory_fraction": a.gpu_memory_fraction,
        "profile": a.profile, "projections": list(a.projections), "ranks": a.ranks,
        "residual_rank": a.residual_rank,
        "scenarios": [list(sc) for sc in a.scenarios]})
    samples, summary = [], []
    for key in a.projections:
        originals = base.read_weights(model, a.layer, key, cfg)
        weights = [originals[i] for i in active]
        del originals
        for requested_rank in a.ranks:
            rank = min(requested_rank, weights[0].shape[1])
            reference, baseline_time = None, None
            for backend, batch, memory, driver, search in a.scenarios:
                case_settings = replace(settings, expert_chunk_size=batch)
                desc = {"layer": a.layer, "projection": key, "rotation_rank": requested_rank,
                        "rotation_rank_capped": rank, "backend": backend, "batch_size_requested": batch,
                        "memory_mode_requested": memory, "svd_driver": driver, "line_search_mode": search}

                def fit():
                    if backend == "sequential":
                        return fit_direct_gpa(weights, rank, device=device, settings=case_settings,
                                              svd_driver=driver)
                    options = BatchedGPAOptions(memory_mode=memory, gpu_memory_fraction=a.gpu_memory_fraction,
                                                profile=a.profile, line_search_mode=search)
                    return fit_direct_gpa_batched(weights, rank, device=device, settings=case_settings,
                                                  svd_driver=driver, options=options)

                for _ in range(a.warmups):
                    fit()
                timings = []
                for repeat in range(a.repeats):
                    result = fit()
                    duration = result.profile["alignment_seconds"]
                    timings.append(duration)
                    samples.append({**result.profile, **desc, "repeat": repeat + 1})
                    base.save_csv(a.output_dir / "benchmark_repeats.csv", samples)
                    print(f"{key} r{rank} {backend} b{batch} {memory} {driver} {search} "
                          f"rep{repeat + 1} {duration:.2f}s objective "
                          f"{result.profile['objective_after']:.8f}", flush=True)
                quality, aligned = _quality(weights, result.rotations, device, positions, groups,
                                            reference, a.residual_rank, frequency)
                median = statistics.median(timings)
                if baseline_time is None:
                    baseline_time, reference = median, aligned
                del aligned
                summary.append({**result.profile, **desc, **quality,
                    "median_alignment_seconds": median, "speedup_vs_sequential": baseline_time / median})
                base.save_csv(a.output_dir / "benchmark_summary.csv", summary)
                del result
                if device.type == "cuda":
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
