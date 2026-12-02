#!/usr/bin/env python3
"""Benchmark one Case E layer against a fixed covariance cache."""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from rescode.qjl.activation_bundle_model import compress_layer
from run_activation_bundle import arguments, _config
from run_base_bundling import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path,
                        default=Path("/home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat"))
    parser.add_argument("--cache-dir", type=Path,
                        default=Path("results/activation_bundle/shared_cache_v2"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=12)
    parser.add_argument("--diagnostics", choices=("full", "minimal"), default="full")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runner_args = ["--mode", "compress", "--model-path", str(args.model_path),
                   "--cache-dir", str(args.cache_dir), "--layers", str(args.layer),
                   "--cases", "E", "--group-size", "3", "--pairing", "similarity",
                   "--qjl-d-factor", "2", "--rank", "256", "--svd-method", "exact",
                   "--alignment", "True", "--alignment-block-size", "256"]
    config = _config(arguments(runner_args), [args.layer])
    config["diagnostics"] = args.diagnostics
    model, _ = load_model(args.model_path, .94)
    block = model.model.layers[args.layer].mlp
    calibration = torch.load(args.cache_dir / f"calibration_layer_{args.layer}.pt",
                             map_location="cpu", weights_only=False)
    heldout = torch.load(args.cache_dir / f"heldout_layer_{args.layer}.pt",
                         map_location="cpu", weights_only=False)
    profile = {} if args.profile else None
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    def progress(layer, projection, group_id, group_count):
        if group_id >= 0 and ((group_id + 1) % 5 == 0 or group_id + 1 == group_count):
            print(f"[benchmark] layer {layer} {projection} group "
                  f"{group_id + 1}/{group_count} elapsed {time.perf_counter() - started:.1f}s",
                  flush=True)
    _, factors, refined, records, spectra = compress_layer(
        block, args.layer, calibration, config, {}, heldout,
        profile=profile, progress=progress)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    torch.save(refined[256], args.output_dir / "base_E_r256.pt")
    torch.save(factors["E"][256], args.output_dir / "factor_E_r256.pt")
    fields = ("layer", "projection", "expert", "group", "case", "rank",
              "matrix_cosine_after", "row_cosine_after", "pairwise_bit_agreement_after",
              "pre_bundle_bit_agreement", "bit_preservation", "accepted_flips",
              "candidate_flips", "refine_rollback", "activation_loss",
              "heldout_activation_loss", "weight_relative_error", "svd_energy")
    selected = [{key: row.get(key) for key in fields} for row in records if row["case"] == "E"]
    payload = {"layer": args.layer, "diagnostics": args.diagnostics,
               "compression_seconds": seconds,
               "gpu_peak_allocated_bytes": (torch.cuda.max_memory_allocated()
                                            if torch.cuda.is_available() else 0),
               "cpu_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
               "profile": profile, "rows": selected,
               "spectrum_keys": sorted(spectra)}
    (args.output_dir / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: payload[key] for key in
                      ("layer", "diagnostics", "compression_seconds",
                       "gpu_peak_allocated_bytes")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
