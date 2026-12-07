#!/usr/bin/env python3
"""Benchmark GPA SVD drivers and solvers on actual Qwen expert weights."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from rescode.qjl.activation_alignment import block_gpa, right_rotate
from rescode.qjl.gpa_solvers import svd_polar
from run_base_bundling import DEFAULT_MODEL_PATH, load_model


def timed(action):
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    wall = time.perf_counter()
    start.record()
    result = action()
    end.record()
    end.synchronize()
    return result, {"wall_seconds": time.perf_counter() - wall,
                    "cuda_seconds": start.elapsed_time(end) / 1000.}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--layers", default="0,12,23")
    parser.add_argument("--projection", choices=("gate", "up", "down"), default="gate")
    parser.add_argument("--experts", default="0,1,2")
    parser.add_argument("--block-sizes", default="128,256,1408,2048")
    parser.add_argument("--gpa-svd-driver", choices=("auto", "gesvdj", "gesvd"), default="auto")
    parser.add_argument("--gpa-solver", choices=("legacy", "qr-reduced", "auto"), default="auto")
    parser.add_argument("--gpa-polar-backend", choices=("svd", "qdwh"), default="svd")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    model, _ = load_model(args.model_path, .94)
    projection = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}[args.projection]
    records = []
    for layer in (int(s) for s in args.layers.split(",")):
        weights = [getattr(model.model.layers[layer].mlp.experts[int(i)], projection).weight.detach().float()
                   for i in args.experts.split(",")]
        rows, cols = weights[0].shape
        normalized = torch.stack([F.normalize(w, dim=1) for w in weights])
        for size in (int(s) for s in args.block_sizes.split(",")):
            if size > cols:
                continue
            block = normalized[..., :size]
            cross = block.transpose(-1, -2) @ block[0]
            for driver in ("gesvdj", "gesvd"):
                try:
                    factors, duration = timed(lambda: svd_polar(cross, driver))
                    identity = torch.eye(size, device=factors.device)
                    records.append({"layer": layer, "projection": args.projection,
                                    "shape": [rows, cols], "block_size": size,
                                    "stage": "single_polar", "driver": driver,
                                    "orthogonality": float((factors.transpose(-1, -2) @ factors - identity).norm()),
                                    "objective": float((cross * factors).sum()), **duration})
                except RuntimeError as error:
                    records.append({"layer": layer, "projection": args.projection,
                                    "block_size": size, "stage": "single_polar", "driver": driver,
                                    "error": str(error)})
            solvers = (("legacy", "qr-reduced") if args.gpa_solver == "auto" and
                       size == cols and rows < cols else
                       ("legacy",) if args.gpa_solver == "auto" else (args.gpa_solver,))
            for solver in solvers:
                try:
                    (rotations, metrics), duration = timed(lambda: block_gpa(
                        weights, size, solver=solver, svd_driver=args.gpa_svd_driver,
                        polar_backend=args.gpa_polar_backend))
                    aligned = [right_rotate(w, q) for w, q in zip(weights, rotations)]
                    records.append({"layer": layer, "projection": args.projection,
                                    "shape": [rows, cols], "block_size": size,
                                    "stage": "full_gpa", "solver": solver,
                                    "aligned_gram": float(torch.stack(aligned).mean(0).square().sum()),
                                    **metrics, **duration})
                except RuntimeError as error:
                    records.append({"layer": layer, "projection": args.projection,
                                    "block_size": size, "stage": "full_gpa", "solver": solver,
                                    "error": str(error)})
        print(json.dumps(records, indent=2), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
