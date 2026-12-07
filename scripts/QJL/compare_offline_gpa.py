#!/usr/bin/env python3
"""Compare No GPA, deployed GPA, and Offline-only GPA Case E runs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from rescode.qjl.activation_bundle_model import checkpoint_sizes

METHODS = ("no_gpa", "gpa", "offline_gpa")
COMMON = ("format", "model_path", "layers", "qjl_d_factor", "ranks",
          "group_size", "pairing", "projection_seed", "pairing_seed",
          "bundle_seed", "ridge", "svd_method", "svd_oversample",
          "svd_niter", "svd_seed", "refine_sweeps", "refine_block",
          "refine_row_chunk", "conflict_only", "row_chunk", "cases",
          "case_e_scale_convention")
SOURCE = ("model_identity", "calibration_sha256", "heldout_sha256",
          "calibration_size", "heldout_size", "max_length")


def _read_json(path):
    return json.loads(path.read_text()) if path.is_file() else None


def _read_manifest(root):
    manifest = _read_json(root / "checkpoint" / "manifest.json")
    if manifest is None:
        raise FileNotFoundError(root / "checkpoint" / "manifest.json")
    return manifest


def _validate(manifests):
    reference = manifests["no_gpa"]
    if any(manifest.get("cases") != ["E"] or len(manifest.get("ranks", [])) != 1
           for manifest in manifests.values()):
        raise ValueError("all runs must contain Case E at one common rank")
    for method, manifest in manifests.items():
        for field in COMMON:
            if manifest.get(field) != reference.get(field):
                raise ValueError(f"{method} {field} differs from No GPA")
        source = manifest.get("calibration_source") or {}
        reference_source = reference.get("calibration_source") or {}
        for field in SOURCE:
            if source.get(field) != reference_source.get(field):
                raise ValueError(f"{method} calibration {field} differs")
    if reference.get("alignment", False) or manifests["gpa"].get("alignment") is not True:
        raise ValueError("expected No GPA and standard GPA alignment settings")
    if (manifests["offline_gpa"].get("alignment") is not True or
            manifests["gpa"].get("offline_gpa", False) or
            manifests["offline_gpa"].get("offline_gpa") is not True or
            manifests["gpa"].get("alignment_block_size") !=
            manifests["offline_gpa"].get("alignment_block_size")):
        raise ValueError("GPA and Offline-only GPA alignment/offline_gpa/alignment_block_size settings differ")
    for setting, default in (("gpa_solver", "legacy"),
                             ("gpa_svd_driver", "gesvdj"),
                             ("gpa_polar_backend", "svd")):
        if manifests["gpa"].get(setting, default) != manifests["offline_gpa"].get(setting, default):
            raise ValueError(f"GPA and Offline-only GPA {setting} differs")
    return reference["ranks"][0]


def _check_frozen_base(gpa_root, offline_root, layers, rank):
    matrices = 0
    for layer in layers:
        name = f"base_E_r{rank}_layer_{layer}.pt"
        gpa = torch.load(gpa_root / "checkpoint" / name, map_location="cpu",
                         weights_only=False)
        offline = torch.load(offline_root / "checkpoint" / name, map_location="cpu",
                             weights_only=False)
        for projection, part in gpa["projections"].items():
            other = offline["projections"][projection]
            if part["groups"] != other["groups"] or part["group_id"] != other["group_id"]:
                raise ValueError(f"grouping differs at layer {layer} {projection}")
            if other.get("rotations"):
                raise ValueError(f"Offline-only checkpoint has rotations at layer {layer}")
            for group, sketch in part["sketches"].items():
                if not torch.equal(sketch, other["sketches"][group]):
                    raise ValueError(f"shared sketch differs at layer {layer} {projection} group {group}")
            for expert, scale in part["scales"].items():
                if not torch.equal(scale, other["scales"][expert]):
                    raise ValueError(f"scale differs at layer {layer} {projection} expert {expert}")
                matrices += 1
    return matrices


def _case_row(path, rank, projection=None):
    rows = _read_json(path)
    if rows is None:
        raise FileNotFoundError(path)
    selected = [row for row in rows if row.get("case") == "E" and
                int(row.get("rank", -1)) == rank and
                (projection is None or row.get("projection") == projection)]
    if len(selected) != 1:
        raise ValueError(f"expected one Case E row in {path} for {projection}")
    return selected[0]


def _write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def compare(roots, output):
    manifests = {method: _read_manifest(root) for method, root in roots.items()}
    rank = _validate(manifests)
    matrix_count = _check_frozen_base(roots["gpa"], roots["offline_gpa"],
                                      manifests["gpa"]["layers"], rank)
    overall, by_projection = [], []
    for method in METHODS:
        root, manifest = roots[method], manifests[method]
        row = {"method": method, **_case_row(root / "analysis_summary.json", rank)}
        row.update(checkpoint_sizes(root / "checkpoint", manifest, "E", rank))
        stage = _read_json(root / "stage_profile.json") or {}
        row["compression_wall_seconds"] = stage.get("compression_wall_seconds")
        row["compression_peak_gpu_bytes"] = stage.get("compression_peak_gpu_bytes")
        evaluation = _read_json(root / "E" / f"rank_{rank}" / "eval_metrics.json")
        if evaluation:
            row["inference_latency_ms_per_forward"] = evaluation.get(
                "inference_latency_ms_per_forward")
            row["gpu_resident_bytes"] = evaluation.get("runtime", {}).get(
                "gpu_compact_total_bytes")
            row["gpu_alignment_bytes"] = evaluation.get("runtime", {}).get(
                "gpu_alignment_bytes")
            for task, result in evaluation.get("task_results", {}).items():
                for metric in ("acc", "acc_norm", "acc,none", "acc_norm,none"):
                    if metric in result:
                        row[f"{task}_{metric.replace(',', '_')}"] = result[metric]
        overall.append(row)
        for projection in ("gate", "up", "down"):
            by_projection.append({"method": method, **_case_row(
                root / "analysis_summary_by_projection.json", rank, projection)})
    output.mkdir(parents=True, exist_ok=False)
    _write_csv(output / "comparison.csv", overall)
    _write_csv(output / "comparison_by_projection.csv", by_projection)
    (output / "comparison.json").write_text(json.dumps({
        "rank": rank, "frozen_base_matrices_checked": matrix_count,
        "roots": {method: str(path.resolve()) for method, path in roots.items()},
        "overall": overall, "by_projection": by_projection}, indent=2))
    return matrix_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for method in METHODS:
        parser.add_argument(f"--{method.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    roots = {method: getattr(args, method) for method in METHODS}
    checked = compare(roots, args.output_dir)
    print(f"Compared {checked} frozen shared-base matrices; report: {args.output_dir}")


if __name__ == "__main__":
    main()
