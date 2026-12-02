#!/usr/bin/env python3
"""Compare layer checkpoints, diagnostics, runtime, and effective weights."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from rescode.qjl.activation_bundle_model import (CASE_E_SCALE_CONVENTION,
                                                 unscaled_base)
from rescode.qjl.activation_alignment import rotate_rows
from rescode.qjl.codebook_model import bank_for
from rescode.qjl.core import unpack_signs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("optimized", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    first = json.loads((args.baseline / "metrics.json").read_text())
    second = json.loads((args.optimized / "metrics.json").read_text())
    result = {"baseline_seconds": first["compression_seconds"],
              "optimized_seconds": second["compression_seconds"],
              "speedup": first["compression_seconds"] / second["compression_seconds"],
              "baseline_peak_bytes": first["gpu_peak_allocated_bytes"],
              "optimized_peak_bytes": second["gpu_peak_allocated_bytes"]}
    by_id = lambda entry: (entry["projection"], entry["expert"], entry["rank"])
    rows_a = {by_id(row): row for row in first["rows"]}
    rows_b = {by_id(row): row for row in second["rows"]}
    if rows_a.keys() != rows_b.keys():
        raise ValueError("expert rows differ")
    fields = ("matrix_cosine_after", "row_cosine_after", "pairwise_bit_agreement_after",
              "pre_bundle_bit_agreement", "bit_preservation", "accepted_flips",
              "candidate_flips", "activation_loss", "heldout_activation_loss",
              "weight_relative_error", "svd_energy")
    result["metrics_max_abs_difference"] = {
        field: max(abs(rows_a[key][field] - rows_b[key][field])
                   for key in rows_a if rows_a[key][field] is not None and
                   rows_b[key][field] is not None)
        for field in fields}
    result["rollback_mismatch_count"] = sum(rows_a[key]["refine_rollback"] !=
                                            rows_b[key]["refine_rollback"] for key in rows_a)
    base_a = torch.load(args.baseline / "base_E_r256.pt", map_location="cpu", weights_only=False)
    base_b = torch.load(args.optimized / "base_E_r256.pt", map_location="cpu", weights_only=False)
    factor_a = torch.load(args.baseline / "factor_E_r256.pt", map_location="cpu", weights_only=False)
    factor_b = torch.load(args.optimized / "factor_E_r256.pt", map_location="cpu", weights_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    banks = {}
    sketch_mismatches = 0
    max_rel_weight = 0.
    max_abs_weight = 0.
    max_abs_scale = 0.
    max_abs_factor = 0.
    for projection in ("gate", "up", "down"):
        pa = base_a["projections"][projection]
        pb = base_b["projections"][projection]
        if pa["groups"] != pb["groups"] or pa["group_id"] != pb["group_id"]:
            raise ValueError("group mapping differs")
        cols, d = pa["shape"][1], pa["d"]
        g = bank_for(banks, cols, d / cols, 0).get(cols, device)
        for group_id in pa["sketches"]:
            sketch_mismatches += int((pa["sketches"][group_id] !=
                                      pb["sketches"][group_id]).sum())
        for expert in pa["scales"]:
            max_abs_scale = max(max_abs_scale, float((pa["scales"][expert] -
                                                   pb["scales"][expert]).abs().max()))
            fa = factor_a["projections"][projection][expert]
            fb = factor_b["projections"][projection][expert]
            for name in ("u", "v"):
                max_abs_factor = max(max_abs_factor, float((fa[name].float() -
                                                           fb[name].float()).abs().max()))

            def matrix(state, part, factors):
                packed = part["sketches"][part["group_id"][expert]].to(device)
                bits = unpack_signs(packed, d)
                scale = part["scales"][expert].to(device)
                item = factors["projections"][projection][expert]
                aligned = (scale[:, None] * unscaled_base(
                    bits, g, qjl_correction=state.get("scale_convention") !=
                    CASE_E_SCALE_CONVENTION) +
                           item["u"].to(device).float() @ item["v"].to(device).float())
                rotation = part.get("rotations", {}).get(expert)
                return rotate_rows(aligned, rotation.to(device) if rotation is not None
                                   else None, inverse=True)

            ma = matrix(base_a, pa, factor_a)
            mb = matrix(base_b, pb, factor_b)
            difference = (ma - mb).float()
            max_rel_weight = max(max_rel_weight, float(difference.norm() /
                                                     ma.float().norm().clamp_min(1e-30)))
            max_abs_weight = max(max_abs_weight, float(difference.abs().max()))
    result.update({"shared_sketch_byte_mismatches": sketch_mismatches,
                   "max_relative_effective_weight_difference": max_rel_weight,
                   "max_absolute_effective_weight_difference": max_abs_weight,
                   "max_absolute_scale_difference": max_abs_scale,
                   "max_absolute_factor_difference": max_abs_factor})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
