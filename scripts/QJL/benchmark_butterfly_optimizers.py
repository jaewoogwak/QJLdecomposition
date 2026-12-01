#!/usr/bin/env python3
"""Small synthetic, same-shape timing check for the Butterfly optimizers."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from rescode.qjl.activation_butterfly import fit_joint_butterfly


def loss_microbenchmark(rows, dimension, device):
    aligned = torch.randn(3, rows, dimension, device=device, requires_grad=True)
    def gram():
        flat = aligned.reshape(3, -1)
        return (flat @ flat.T).triu(diagonal=1).sum() / (3 * rows)
    def sum_square():
        return (aligned.sum(0).square().sum() - aligned.square().sum()) / (6 * rows)
    def explicit():
        return (aligned[0] * aligned[1] + aligned[0] * aligned[2] +
                aligned[1] * aligned[2]).sum() / (3 * rows)
    records = {}
    for name, fn in (("gram", gram), ("sum_square", sum_square), ("explicit", explicit)):
        for _ in range(5):
            fn().backward(retain_graph=True)
            aligned.grad = None
        if device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(50):
            fn().backward(retain_graph=True)
            aligned.grad = None
        if device == "cuda":
            torch.cuda.synchronize()
        records[name] = (time.perf_counter() - started) / 50
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1408)
    parser.add_argument("--dimension", type=int, default=2048)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--adam-steps", type=int, default=20)
    parser.add_argument("--coordinate-sweeps", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(1234)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = [torch.randn(args.rows, args.dimension, device=device, dtype=torch.float32)
               for _ in range(3)]
    records = []
    for method in ("legacy-adam", "adam", "coordinate"):
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        _, metrics, history = fit_joint_butterfly(
            weights, depth=args.depth, steps=args.adam_steps, lr=.01,
            early_stopping=False, optimizer="coordinate" if method == "coordinate" else "adam",
            implementation="legacy" if method == "legacy-adam" else "optimized",
            max_sweeps=args.coordinate_sweeps, sweep_tol=0., profile=True,
            label=f"benchmark {method}")
        records.append({"method": method, "steps_or_sweeps": history[-1]["step"],
                        "initial_cosine": history[0]["mean_row_cosine"],
                        "best_cosine": metrics["alignment_butterfly_best_cosine"],
                        "runtime_seconds": metrics["alignment_butterfly_optimization_seconds"],
                        "peak_gpu_allocated_bytes": (torch.cuda.max_memory_allocated()
                                                     if device == "cuda" else 0),
                        **{key: value for key, value in metrics.items()
                           if key.startswith("butterfly_") and key.endswith("_seconds")}})
    output = {"device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
              "rows": args.rows, "dimension": args.dimension, "depth": args.depth,
              "adam_steps": args.adam_steps,
              "coordinate_sweeps": args.coordinate_sweeps, "results": records,
              "loss_forward_backward_seconds": loss_microbenchmark(
                  args.rows, args.dimension, device)}
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
