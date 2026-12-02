#!/usr/bin/env python3
"""Reload a Case E layer shard and compare Reference/Triton expert output."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from rescode.qjl.activation_alignment import AlignedBundledBaseExpert
from rescode.qjl.activation_bundle_model import CASE_E_SCALE_CONVENTION
from rescode.qjl.base_bundle_model import LowRankCorrection
from rescode.qjl.codebook_model import bank_for
from rescode.qjl.core import PackedResidual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--experts", default="0,20,40")
    args = parser.parse_args()
    base = torch.load(args.checkpoint / "base_E_r256.pt", map_location="cpu", weights_only=False)
    factor = torch.load(args.checkpoint / "factor_E_r256.pt", map_location="cpu", weights_only=False)
    qjl_correction = base.get("scale_convention") != CASE_E_SCALE_CONVENTION
    device = torch.device("cuda")
    banks = {}
    torch.manual_seed(31)
    results = []
    for expert_id in [int(item) for item in args.experts.split(",")]:
        models = {}
        for backend in ("reference", "triton"):
            bases, corrections, rotations = {}, {}, {}
            for key in ("gate", "up", "down"):
                part = base["projections"][key]
                cols, d = part["shape"][1], part["d"]
                bank = bank_for(banks, cols, d / cols, 0)
                group = part["group_id"][expert_id]
                bases[key] = PackedResidual(part["sketches"][group].to(device),
                    part["scales"][expert_id].to(device), cols, d, bank, backend,
                    qjl_correction=qjl_correction)
                item = factor["projections"][key][expert_id]
                corrections[key] = LowRankCorrection(item["u"].to(device), item["v"].to(device))
                if expert_id in part.get("rotations", {}):
                    rotations[key] = part["rotations"][expert_id].to(device)
            models[backend] = AlignedBundledBaseExpert(
                bases, corrections, backend, rotations)
        x = torch.randn(2, 2048, device=device, dtype=torch.bfloat16)
        reference = models["reference"](x).float()
        accelerated = models["triton"](x).float()
        diff = accelerated - reference
        results.append({"expert": expert_id, "max_abs": float(diff.abs().max()),
                        "relative_l2": float(diff.norm() / reference.norm().clamp_min(1e-30))})
    print(json.dumps(results, indent=2))
    if max(item["relative_l2"] for item in results) > .02:
        raise AssertionError("Reference/Triton output relative L2 exceeds 2%")


if __name__ == "__main__":
    main()
