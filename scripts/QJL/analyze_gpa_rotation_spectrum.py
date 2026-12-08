#!/usr/bin/env python3
"""Analyze Q-I from existing FP32 block-GPA cache files only."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


PROJECTIONS = ("gate", "up", "down")
CACHE_NAME = re.compile(r"layer_(\d+)_(gate|up|down)_group_(\d+)_([0-9a-f]{16})\.pt")
COLORS = {"gate": "#1f77b4", "up": "#ff7f0e", "down": "#2ca02c"}


def parse_selection(value: str, allowed=None):
    if value == "all":
        if allowed is None:
            raise ValueError("all requires model architecture or --model-path")
        return list(allowed)
    parts = [part.strip() for part in value.split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError("empty selection")
    numeric = allowed is None or all(isinstance(item, int) for item in allowed)
    selected = [int(part) for part in parts] if numeric else parts
    if len(set(selected)) != len(selected) or (allowed is not None and
                                                any(part not in allowed for part in selected)):
        raise ValueError("duplicate or unknown selection")
    if allowed is None and any(layer < 0 for layer in selected):
        raise ValueError("layer indices must be nonnegative")
    return selected


def cache_architecture(cache_dir: Path):
    files = sorted(path for path in cache_dir.glob("layer_*_group_*.pt")
                   if not path.name.endswith("_refined.pt"))
    if not files:
        raise FileNotFoundError(f"no GPA cache files: {cache_dir}")
    first = torch.load(files[0], map_location="cpu", weights_only=False)
    return first.get("architecture") if isinstance(first, dict) else None


def inventory(cache_dir: Path, layers: list[int], projections: list[str],
              expected_experts: int):
    if not cache_dir.is_dir():
        raise FileNotFoundError(f"GPA cache directory missing: {cache_dir}")
    files = defaultdict(list)
    for path in cache_dir.glob("*.pt"):
        if path.name.endswith("_refined.pt"):
            continue
        match = CACHE_NAME.fullmatch(path.name)
        if not match:
            raise ValueError(f"unexpected GPA cache file: {path.name}")
        layer, projection, group, prefix = match.groups()
        files[(int(layer), projection, int(group))].append((path, prefix))
    duplicates = [key for key, paths in files.items() if len(paths) != 1]
    if duplicates:
        raise ValueError(f"duplicate GPA cache entries: {duplicates[:8]}")
    selected = {key: paths[0] for key, paths in files.items()
                if key[0] in layers and key[1] in projections}
    if not selected:
        raise ValueError("no GPA cache entries for requested layers/projections")
    first = torch.load(next(iter(selected.values()))[0], map_location="cpu", weights_only=False)
    rotations = first.get("rotation") if isinstance(first, dict) else None
    group_size = len(rotations) if isinstance(rotations, (list, tuple)) else 0
    if group_size < 2 or expected_experts % group_size:
        raise ValueError("invalid group size in GPA cache")
    groups_per_projection = expected_experts // group_size
    expected = {(layer, projection, group) for layer in layers
                for projection in projections for group in range(groups_per_projection)}
    missing = sorted(expected - selected.keys())
    extra = sorted(set(selected) - expected)
    if missing or extra:
        raise ValueError(f"GPA cache coverage mismatch: {len(missing)} missing, "
                         f"{len(extra)} unexpected; first missing={missing[:8]}, "
                         f"first unexpected={extra[:8]}")
    return selected, group_size


def checked_rotations(path: Path, prefix: str, group_size: int,
                      input_dim: int, block_size: int | None = None,
                      architecture=None):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    allowed = {"fingerprint", "rotation", "metrics", "architecture", "members",
               "gpa_objective", "calibration_source", "gpa_configuration"}
    if (not isinstance(payload, dict) or
            not {"fingerprint", "rotation", "metrics"} <= set(payload) or
            set(payload) - allowed):
        raise ValueError(f"invalid GPA cache format: {path}")
    if payload.get("architecture") != architecture:
        raise ValueError(f"mixed GPA cache architecture: {path}")
    fingerprint = payload["fingerprint"]
    if (not isinstance(fingerprint, str) or len(fingerprint) != 64 or
            not re.fullmatch("[0-9a-f]{64}", fingerprint) or fingerprint[:16] != prefix or
            not isinstance(payload["metrics"], dict)):
        raise ValueError(f"invalid GPA cache fingerprint/metrics: {path}")
    rotations = payload["rotation"]
    if not isinstance(rotations, (list, tuple)) or len(rotations) != group_size or rotations[0] is not None:
        raise ValueError(f"invalid anchor/group size: {path}")
    if not isinstance(rotations[1], torch.Tensor) or rotations[1].ndim != 3:
        raise ValueError(f"invalid FP32 rotation shape at slot 1: {path}")
    block_size = block_size or rotations[1].shape[-1]
    count = math.ceil(input_dim / block_size)
    tail = input_dim % block_size
    for slot, q in enumerate(rotations[1:], start=1):
        if (not isinstance(q, torch.Tensor) or q.dtype != torch.float32 or
                q.shape != (count, block_size, block_size) or not torch.isfinite(q).all()):
            raise ValueError(f"invalid FP32 rotation shape/value at slot {slot}: {path}")
        if tail:
            padded = q[-1].clone()
            padded[:tail, :tail] = torch.eye(tail)
            if not torch.equal(padded, torch.eye(block_size)):
                raise ValueError(f"non-identity padding in partial block: {path}")
    return rotations, block_size


def spectrum_metrics(singular: np.ndarray, ranks: list[int]):
    singular = np.asarray(singular, dtype=np.float64)
    energy = singular**2
    total = float(energy.sum())
    zero = total == 0.0
    cumulative = np.zeros(len(singular), dtype=np.float64) if zero else np.cumsum(energy) / total
    if not zero and (np.any(np.diff(cumulative) < -1e-10) or
                     not np.isclose(cumulative[-1], 1.0, atol=1e-8)):
        raise ValueError("singular energy retention is not monotone or does not end at 1")
    frobenius = math.sqrt(total)
    stable_rank = 0. if zero else total / float(energy[0])
    probabilities = energy / total if not zero else energy
    positive = probabilities[probabilities > 0]
    effective_rank = float(np.exp(-(positive * np.log(positive)).sum())) if not zero else 0.
    result = {"frobenius": frobenius, "zero_energy": zero,
              "stable_rank": stable_rank, "effective_rank": effective_rank}
    for rank in ranks:
        result[f"energy_rank_{rank}"] = float(cumulative[min(rank, len(singular)) - 1])
        error = math.sqrt(float(energy[min(rank, len(singular)):].sum()))
        result[f"truncation_error_rank_{rank}"] = error
        result[f"relative_truncation_error_rank_{rank}"] = (
            error / frobenius if frobenius else 0.)
    for pct in (90, 95, 99):
        result[f"rank{pct}"] = (0 if zero else int(np.searchsorted(cumulative, pct / 100, side="left") + 1))
    return result, cumulative


@lru_cache(maxsize=3)
def checkpoint_groups(checkpoint_dir: str, layer: int, projection: str):
    root = Path(checkpoint_dir)
    candidates = sorted(root.glob(f"base_E_r*_layer_{layer}.pt"))
    if not candidates:
        raise FileNotFoundError(f"no Case E base checkpoint for layer {layer}: {root}")
    state = torch.load(candidates[0], map_location="cpu", weights_only=False)
    return state["projections"][projection]["groups"]


def covariance_spectrum(covariance: torch.Tensor):
    values = torch.linalg.eigvalsh(covariance.float()).flip(0)
    if not torch.isfinite(values).all():
        raise ValueError("calibration covariance has NaN or Inf eigenvalues")
    tolerance = 1e-4 * max(float(values[0].abs()), 1.)
    if float(values[-1]) < -tolerance:
        raise ValueError("calibration covariance is not positive semidefinite")
    values = values.clamp_min(0)
    total = float(values.sum())
    if total:
        probabilities = values / total
        positive = probabilities[probabilities > 0]
        effective = float(torch.exp(-(positive * positive.log()).sum()))
        stable = total / max(float(values[0]), 1e-30)
    else:
        effective = stable = 0.
    return values.cpu().numpy().astype(np.float32), {
        "covariance_trace": total, "covariance_stable_rank": stable,
        "covariance_effective_rank": effective,
        "covariance_zero_energy": total == 0.}


def rotation_truncation_metrics(u, singular, vh, ranks, covariance, prefix):
    """Compute ||(Q-Qhat)^T C^1/2||_F² without forming C^1/2."""
    result = {}
    delta = (u * singular) @ vh
    baseline = float((covariance @ delta * delta).sum().clamp_min(0))
    for rank in ranks:
        tail = (u[:, rank:] * singular[rank:]) @ vh[rank:]
        error_squared = float((covariance @ tail * tail).sum().clamp_min(0))
        result[f"{prefix}_truncation_error_sq_rank_{rank}"] = error_squared
        result[f"{prefix}_relative_truncation_error_rank_{rank}"] = (
            math.sqrt(error_squared / baseline) if baseline else 0.)
    return result


def _write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _save_plot(fig, plots: Path, stem: str):
    fig.tight_layout()
    fig.savefig(plots / f"{stem}.png", dpi=300)
    fig.savefig(plots / f"{stem}.pdf", dpi=300)
    plt.close(fig)


def plot_results(rows, spectra, cumulative, layers, projections, plots):
    for block_type in ("full", "partial"):
        selected = [i for i, row in enumerate(rows) if row["block_type"] == block_type]
        if not selected:
            continue
        active = [projection for projection in projections
                  if any(rows[i]["projection"] == projection for i in selected)]
        for metric, values, y_label, stem in (
                ("singular", spectra, "Singular value of Q-I", "singular_values"),
                ("energy", cumulative, "Cumulative energy (%)", "cumulative_energy")):
            fig, ax = plt.subplots(figsize=(8, 5))
            for projection in active:
                curves = np.stack([values[i] for i in selected if rows[i]["projection"] == projection])
                mean, std = curves.mean(0), curves.std(0)
                x = np.arange(1, len(mean) + 1)
                scale = 100 if metric == "energy" else 1
                ax.plot(x, mean * scale, color=COLORS[projection], label=f"{projection}: mean ± std")
                ax.fill_between(x, (mean - std) * scale, (mean + std) * scale,
                                color=COLORS[projection], alpha=.18)
            ax.set(xlabel="Singular index" if metric == "singular" else "Rank",
                   ylabel=y_label, title=f"Q-I {block_type} blocks")
            if metric == "energy":
                ax.set_ylim(0, 105)
            ax.grid(alpha=.25)
            ax.legend()
            _save_plot(fig, plots, f"{stem}_{block_type}")

        fig, ax = plt.subplots(figsize=(9, 5))
        data, labels, positions = [], [], []
        for projection in active:
            for pct in (90, 95, 99):
                data.append([rows[i][f"rank{pct}"] for i in selected
                             if rows[i]["projection"] == projection])
                labels.append(f"{projection}\n{pct}%")
                positions.append(len(positions) + 1)
        ax.boxplot(data, positions=positions, tick_labels=labels, showfliers=False)
        ax.set(ylabel="Required rank", title=f"Q-I {block_type} rank distribution")
        ax.grid(axis="y", alpha=.25)
        _save_plot(fig, plots, f"rank_distribution_{block_type}")

        for field, title in (("rank95", "Rank for 95% energy"),
                             ("energy_rank_32", "Energy at rank 32"),
                             ("energy_rank_64", "Energy at rank 64")):
            if not any(field in rows[i] for i in selected):
                continue
            matrix = np.full((len(layers), len(active)), np.nan)
            for li, layer in enumerate(layers):
                for pi, projection in enumerate(active):
                    sample = [rows[i][field] for i in selected
                              if rows[i]["layer"] == layer and rows[i]["projection"] == projection
                              and field in rows[i]]
                    if sample:
                        matrix[li, pi] = float(np.mean(sample)) * (100 if field.startswith("energy") else 1)
            fig, ax = plt.subplots(figsize=(max(4, len(active) * 1.6), max(4, len(layers) * .35)))
            image = ax.imshow(matrix, aspect="auto", cmap="viridis")
            ax.set(xticks=range(len(active)), xticklabels=active,
                   yticks=range(len(layers)), yticklabels=layers,
                   xlabel="Projection", ylabel="Layer", title=f"{title}: {block_type}")
            fig.colorbar(image, ax=ax, label="%" if field.startswith("energy") else "Rank")
            _save_plot(fig, plots, f"heatmap_{field}_{block_type}")


def analyze_cache(cache_dir: Path, output_dir: Path, layers: list[int],
                  projections: list[str], ranks: list[int], *,
                  input_dims=None, expected_experts=None,
                  device: str | None = None, calibration_cache_dir: Path | None = None,
                  checkpoint_dir: Path | None = None, expected_objective: str | None = None):
    architecture = cache_architecture(cache_dir)
    if architecture is not None:
        dimensions = {key: shape[1] for key, shape in architecture["projection_shapes"].items()}
        if input_dims is not None and input_dims != dimensions:
            raise ValueError("input dimensions differ from GPA cache architecture")
        if expected_experts is not None and expected_experts != architecture["num_experts"]:
            raise ValueError("expert count differs from GPA cache architecture")
        input_dims, expected_experts = dimensions, architecture["num_experts"]
    if input_dims is None or expected_experts is None:
        raise ValueError("legacy GPA cache requires --model-path for projection shapes and expert count")
    files, group_size = inventory(cache_dir, layers, projections, expected_experts)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    calibration_source = None
    if calibration_cache_dir is not None:
        manifest = Path(calibration_cache_dir) / "calibration_manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"calibration cache manifest missing: {manifest}")
        calibration_source = json.loads(manifest.read_text())
    if checkpoint_dir is not None and calibration_source is not None:
        checkpoint_manifest = json.loads((Path(checkpoint_dir) / "manifest.json").read_text())
        if checkpoint_manifest.get("calibration_source") != calibration_source:
            raise ValueError("checkpoint and calibration cache source differ")
    rows, spectra, cumulative = [], [], []
    anchor_rows, covariance_rows, covariance_raw = [], [], {}
    covariance_seen = set()
    members_seen = defaultdict(list)
    raw = {"full": [], "partial": []}
    normalized_raw = {"full": [], "partial": []}
    raw_keys = {"full": [], "partial": []}
    block_size = None
    calibration_layer = heldout_layer = None
    loaded_layer = None
    for (layer, projection, group), (path, prefix) in sorted(files.items()):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        objective = payload.get("gpa_objective", "weight")
        if expected_objective is not None and objective != expected_objective:
            raise ValueError(f"GPA objective differs from requested label: {path}")
        if (calibration_source is not None and payload.get("calibration_source") is not None and
                payload["calibration_source"] != calibration_source):
            raise ValueError(f"GPA and calibration cache source differ: {path}")
        members = payload.get("members")
        if members is None and checkpoint_dir is not None:
            members = checkpoint_groups(str(Path(checkpoint_dir).resolve()), layer, projection)[group]
        if members is not None:
            if len(members) != group_size or len(set(members)) != group_size:
                raise ValueError(f"invalid GPA group membership: {path}")
            members_seen[(layer, projection)].extend(members)
        elif calibration_source is not None:
            raise ValueError(f"GPA cache lacks expert mapping; pass --checkpoint-dir: {path}")
        if calibration_source is not None and loaded_layer != layer:
            calibration_layer = torch.load(Path(calibration_cache_dir) /
                f"calibration_layer_{layer}.pt", map_location="cpu", weights_only=False)
            heldout_layer = torch.load(Path(calibration_cache_dir) /
                f"heldout_layer_{layer}.pt", map_location="cpu", weights_only=False)
            loaded_layer = layer
        rotations, block_size = checked_rotations(path, prefix, group_size,
                                                  input_dims[projection], block_size,
                                                  architecture)
        for slot in range(group_size):
            expert_id = members[slot] if members is not None else None
            calibration_entry = heldout_entry = None
            if calibration_layer is not None:
                calibration_entry = calibration_layer["experts"][expert_id][projection]
                heldout_entry = heldout_layer["experts"][expert_id][projection]
                calibration_covariance = calibration_entry["covariance"]
                if (calibration_covariance.shape != (input_dims[projection],) * 2 or
                        not torch.isfinite(calibration_covariance).all()):
                    raise ValueError(f"invalid calibration covariance: layer {layer}, "
                                     f"{projection}, expert {expert_id}")
                covariance_key = (layer, projection, expert_id)
                if covariance_key not in covariance_seen:
                    eigenvalues, eigen_metrics = covariance_spectrum(
                        calibration_covariance.to(device))
                    name = f"L{layer}_{projection}_E{expert_id}"
                    covariance_raw[name] = eigenvalues
                    covariance_rows.append({"layer": layer, "projection": projection,
                                            "expert": expert_id, "count": calibration_entry["count"],
                                            "spectrum_key": name, **eigen_metrics})
                    covariance_seen.add(covariance_key)
            q = rotations[slot] if slot else None
            for block in range(math.ceil(input_dims[projection] / block_size)):
                remaining = input_dims[projection] - block * block_size
                dimension = min(block_size, remaining)
                block_type = "full" if dimension == block_size else "partial"
                key = f"L{layer}_{projection}_G{group}_S{slot}_B{block}"
                if slot == 0:
                    metrics, _ = spectrum_metrics(np.zeros(dimension), ranks)
                    anchor_rows.append({"layer": layer, "projection": projection,
                                        "group": group, "expert": expert_id, "block": block,
                                        "block_type": block_type, "dimension": dimension,
                                        "objective": objective, **metrics})
                    continue
                active = q[block, :dimension, :dimension].to(device)
                delta = active - torch.eye(dimension, device=device)
                if calibration_layer is None:
                    singular_t = torch.linalg.svdvals(delta)
                    u = vh = None
                else:
                    u, singular_t, vh = torch.linalg.svd(delta, full_matrices=False)
                singular = singular_t.cpu().numpy()
                metrics, curve = spectrum_metrics(singular, ranks)
                row = {"layer": layer, "projection": projection, "group": group,
                       "expert": expert_id, "non_anchor_slot": slot, "block": block,
                       "block_type": block_type, "dimension": dimension,
                       "objective": objective, "spectrum_key": key, **metrics}
                if calibration_entry is not None:
                    row["calibration_count"] = calibration_entry["count"]
                    row["heldout_count"] = heldout_entry["count"]
                    lo = block * block_size
                    hi = lo + dimension
                    c_block = calibration_entry["covariance"][lo:hi, lo:hi].to(device)
                    row.update(rotation_truncation_metrics(
                        u, singular_t, vh, ranks, c_block, "calibration"))
                    if heldout_entry["count"]:
                        h_block = heldout_entry["covariance"][lo:hi, lo:hi].to(device)
                        if not torch.isfinite(h_block).all():
                            raise ValueError(f"invalid heldout covariance: {path}")
                        row.update(rotation_truncation_metrics(
                            u, singular_t, vh, ranks, h_block, "heldout"))
                rows.append(row)
                spectra.append(singular.astype(np.float32))
                cumulative.append(curve.astype(np.float32))
                raw[block_type].append(singular.astype(np.float32))
                normalized_raw[block_type].append((singular / singular[0] if singular[0]
                                                    else np.zeros_like(singular)).astype(np.float32))
                raw_keys[block_type].append(key)
    if not rows:
        raise ValueError("no non-anchor rotation blocks found")
    for key, members in members_seen.items():
        if sorted(members) != list(range(expected_experts)):
            raise ValueError(f"GPA expert membership does not partition layer/projection: {key}")

    fields = ["frobenius", "stable_rank", "effective_rank",
              *(f"energy_rank_{rank}" for rank in ranks),
              *(f"truncation_error_rank_{rank}" for rank in ranks),
              *(f"relative_truncation_error_rank_{rank}" for rank in ranks),
              *(f"{split}_truncation_error_sq_rank_{rank}" for split in
                ("calibration", "heldout") for rank in ranks),
              "rank90", "rank95", "rank99"]
    summary = []
    for layer in layers:
        for projection in projections:
            for block_type in ("full", "partial"):
                selected = [row for row in rows if row["layer"] == layer and
                            row["projection"] == projection and row["block_type"] == block_type]
                if not selected:
                    continue
                record = {"layer": layer, "projection": projection,
                          "block_type": block_type, "dimension": selected[0]["dimension"],
                          "blocks": len(selected), "zero_energy_blocks": sum(r["zero_energy"] for r in selected)}
                for field in fields:
                    values = np.asarray([row[field] for row in selected
                                         if row.get(field) is not None], dtype=np.float64)
                    if len(values):
                        record.update({f"{field}_mean": float(values.mean()),
                                       f"{field}_std": float(values.std()),
                                       f"{field}_median": float(np.median(values))})
                summary.append(record)

    output_dir.mkdir(parents=True, exist_ok=True)
    plots = output_dir / "plots"
    plots.mkdir(exist_ok=True)
    _write_csv(output_dir / "per_block_metrics.csv", rows)
    _write_csv(output_dir / "layer_projection_summary.csv", summary)
    _write_csv(output_dir / "anchor_metrics.csv", anchor_rows)
    if covariance_rows:
        _write_csv(output_dir / "calibration_covariance_summary.csv", covariance_rows)
        np.savez_compressed(output_dir / "calibration_covariance_eigenvalues.npz",
                            **covariance_raw)
    arrays = {"full_singular_values": (np.stack(raw["full"]) if raw["full"] else
                                       np.empty((0, block_size))),
              "full_normalized_singular_values": (np.stack(normalized_raw["full"])
                                                    if raw["full"] else np.empty((0, block_size))),
              "full_keys": np.asarray(raw_keys["full"])}
    partial_dimensions = sorted({len(item) for item in raw["partial"]})
    if len(partial_dimensions) <= 1:
        arrays.update({"partial_singular_values": (np.stack(raw["partial"])
                                                  if raw["partial"] else np.empty((0, 0))),
                       "partial_normalized_singular_values": (np.stack(normalized_raw["partial"])
                                                             if raw["partial"] else np.empty((0, 0))),
                       "partial_keys": np.asarray(raw_keys["partial"])})
    else:
        for dimension in partial_dimensions:
            indices = [i for i, values in enumerate(raw["partial"])
                       if len(values) == dimension]
            arrays[f"partial_dim_{dimension}_singular_values"] = np.stack(
                [raw["partial"][i] for i in indices])
            arrays[f"partial_dim_{dimension}_normalized_singular_values"] = np.stack(
                [normalized_raw["partial"][i] for i in indices])
            arrays[f"partial_dim_{dimension}_keys"] = np.asarray(
                [raw_keys["partial"][i] for i in indices])
    np.savez_compressed(output_dir / "singular_values.npz", **arrays)
    plot_results(rows, spectra, cumulative, layers, projections, plots)
    return rows, summary


def _raw_spectra(path: Path):
    result = {}
    with np.load(path) as archive:
        prefixes = ["full"]
        prefixes += (["partial"] if "partial_keys" in archive else
                     sorted(name.removesuffix("_keys") for name in archive.files
                            if name.startswith("partial_dim_") and name.endswith("_keys")))
        for prefix in prefixes:
            for key, values in zip(archive[f"{prefix}_keys"],
                                   archive[f"{prefix}_singular_values"]):
                result[str(key)] = values.astype(np.float64)
    return result


def compare_caches(weight_cache: Path, activation_cache: Path, output_dir: Path,
                   layers: list[int], projections: list[str], ranks: list[int], *,
                   input_dims, expected_experts, calibration_cache_dir=None,
                   weight_checkpoint_dir=None, activation_checkpoint_dir=None,
                   device=None):
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_dir}")
    first_files, first_size = inventory(weight_cache, layers, projections, expected_experts)
    second_files, second_size = inventory(activation_cache, layers, projections, expected_experts)
    first_architecture = cache_architecture(weight_cache)
    second_architecture = cache_architecture(activation_cache)
    if (first_architecture is not None and second_architecture is not None and
            first_architecture != second_architecture):
        raise ValueError("GPA cache model architectures differ")
    if first_size != second_size or set(first_files) != set(second_files):
        raise ValueError("GPA cache group coverage differs")
    old_manifest = (json.loads((Path(weight_checkpoint_dir) / "manifest.json").read_text())
                    if weight_checkpoint_dir is not None else None)
    for key in sorted(first_files):
        old = torch.load(first_files[key][0], map_location="cpu", weights_only=False)
        new = torch.load(second_files[key][0], map_location="cpu", weights_only=False)
        if old.get("gpa_objective", "weight") != "weight" or new.get("gpa_objective") != "activation-simple":
            raise ValueError(f"expected weight and activation-simple GPA caches: {key}")
        if old.get("members") is None and weight_checkpoint_dir is None:
            raise ValueError("legacy weight GPA cache needs --checkpoint-dir for expert mapping")
        if (old.get("members") is not None and new.get("members") is not None and
                old["members"] != new["members"]):
            raise ValueError(f"GPA expert grouping differs: {key}")
        if old_manifest is not None:
            old_members = checkpoint_groups(str(Path(weight_checkpoint_dir).resolve()),
                                            key[0], key[1])[key[2]]
            if new.get("members") != old_members:
                raise ValueError(f"GPA checkpoint grouping differs: {key}")
            if old_manifest.get("calibration_source") != new.get("calibration_source"):
                raise ValueError(f"GPA checkpoint calibration source differs: {key}")
            if (old_manifest.get("architecture") is not None and
                    new.get("architecture") is not None and
                    old_manifest["architecture"] != new["architecture"]):
                raise ValueError(f"GPA checkpoint model architecture differs: {key}")
        if (old.get("calibration_source") is not None and
                old["calibration_source"] != new.get("calibration_source")):
            raise ValueError(f"GPA calibration source differs: {key}")
        if (old.get("gpa_configuration") is not None and
                old["gpa_configuration"] != new.get("gpa_configuration")):
            raise ValueError(f"GPA grouping/solver configuration differs: {key}")
    if weight_checkpoint_dir is not None and activation_checkpoint_dir is not None:
        a = json.loads((Path(weight_checkpoint_dir) / "manifest.json").read_text())
        b = json.loads((Path(activation_checkpoint_dir) / "manifest.json").read_text())
        excluded = {"gpa_objective", "gpa_cache_dir"}
        if ({key: value for key, value in a.items() if key not in excluded} !=
                {key: value for key, value in b.items() if key not in excluded}):
            raise ValueError("compression manifests differ beyond GPA objective/cache path")
    weight_rows, weight_summary = analyze_cache(
        weight_cache, output_dir / "weight", layers, projections, ranks,
        input_dims=input_dims, expected_experts=expected_experts, device=device,
        calibration_cache_dir=calibration_cache_dir,
        checkpoint_dir=weight_checkpoint_dir, expected_objective="weight")
    simple_rows, simple_summary = analyze_cache(
        activation_cache, output_dir / "activation_simple", layers, projections, ranks,
        input_dims=input_dims, expected_experts=expected_experts, device=device,
        calibration_cache_dir=calibration_cache_dir,
        checkpoint_dir=activation_checkpoint_dir, expected_objective="activation-simple")
    identity = lambda row: (row["layer"], row["projection"], row["group"],
                            row["non_anchor_slot"], row["block"])
    left = {identity(row): row for row in weight_rows}
    right = {identity(row): row for row in simple_rows}
    if set(left) != set(right) or any(left[key]["expert"] != right[key]["expert"]
                                   for key in left):
        raise ValueError("GPA block/expert mapping differs between objectives")
    spectra = {"weight": _raw_spectra(output_dir / "weight" / "singular_values.npz"),
               "activation-simple": _raw_spectra(output_dir / "activation_simple" /
                                                    "singular_values.npz")}
    plots = output_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    for projection, block_type, dimension in sorted({
            (row["projection"], row["block_type"], row["dimension"])
            for row in weight_rows}):
        selected = [row for row in weight_rows if row["projection"] == projection and
                    row["block_type"] == block_type and row["dimension"] == dimension]
        for kind, ylabel in (("singular", "Singular value of Q-I"),
                             ("normalized", "Singular value / largest singular value"),
                             ("cumulative", "Cumulative energy (%)")):
            fig, ax = plt.subplots(figsize=(8, 5))
            for objective in ("weight", "activation-simple"):
                curves = np.stack([spectra[objective][row["spectrum_key"]] for row in selected])
                if kind == "normalized":
                    curves = curves / np.maximum(curves[:, :1], 1e-30)
                elif kind == "cumulative":
                    energy = curves ** 2
                    curves = np.cumsum(energy, axis=1) / np.maximum(
                        energy.sum(axis=1, keepdims=True), 1e-30) * 100
                mean, std = curves.mean(0), curves.std(0)
                x = np.arange(1, dimension + 1)
                ax.plot(x, mean, label=objective)
                ax.fill_between(x, mean - std, mean + std, alpha=.15)
            ax.set(xlabel="Rank", ylabel=ylabel,
                   title=f"{projection} {block_type} d={dimension}: Q-I")
            if kind == "cumulative":
                ax.set_ylim(0, 105)
            ax.grid(alpha=.25)
            ax.legend()
            _save_plot(fig, plots, f"overlay_{projection}_{block_type}_d{dimension}_{kind}")
    comparison = [{"objective": objective, **row} for objective, summary in
                  (("weight", weight_summary), ("activation-simple", simple_summary))
                  for row in summary]
    _write_csv(output_dir / "comparison_summary.csv", comparison)
    (output_dir / "comparison_setup.json").write_text(json.dumps({
        "weight_cache": str(weight_cache), "activation_simple_cache": str(activation_cache),
        "calibration_cache": str(calibration_cache_dir) if calibration_cache_dir else None,
        "layers": layers, "projections": projections, "ranks": ranks,
        "group_size": first_size}, indent=2))
    return weight_rows, simple_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpa-cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--layers", default="all")
    parser.add_argument("--projections", default="gate,up,down")
    parser.add_argument("--ranks", default="16,32,64,128,192,256")
    parser.add_argument("--calibration-cache-dir", type=Path,
                        help="existing calibration and held-out covariance shards")
    parser.add_argument("--checkpoint-dir", type=Path,
                        help="Case E checkpoint for legacy GPA caches without group members")
    parser.add_argument("--compare-gpa-cache-dir", type=Path,
                        help="activation-simple GPA cache to overlay against --gpa-cache-dir")
    parser.add_argument("--compare-checkpoint-dir", type=Path)
    parser.add_argument("--model-path", type=Path,
                        help="model snapshot for legacy GPA caches without architecture metadata")
    args = parser.parse_args(argv)
    try:
        architecture = cache_architecture(args.gpa_cache_dir)
        if architecture is None:
            from rescode.qjl.model_adapter import model_spec_from_path
            model_path = args.model_path or Path("/home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat")
            architecture = model_spec_from_path(model_path)
        layers = parse_selection(args.layers, range(architecture["num_layers"]))
        projections = parse_selection(args.projections, PROJECTIONS)
        ranks = [int(rank) for rank in args.ranks.split(",")]
        if not ranks or len(set(ranks)) != len(ranks) or any(rank < 1 for rank in ranks):
            raise ValueError("ranks must be distinct positive integers")
    except ValueError as error:
        parser.error(str(error))
    options = {"input_dims": {key: shape[1] for key, shape in
                              architecture["projection_shapes"].items()},
               "expected_experts": architecture["num_experts"],
               "calibration_cache_dir": args.calibration_cache_dir}
    if args.compare_gpa_cache_dir:
        weight_rows, simple_rows = compare_caches(
            args.gpa_cache_dir, args.compare_gpa_cache_dir, args.output_dir,
            layers, projections, ranks, weight_checkpoint_dir=args.checkpoint_dir,
            activation_checkpoint_dir=args.compare_checkpoint_dir, **options)
        print(f"[gpa-spectrum] compared {len(weight_rows)} weight and "
              f"{len(simple_rows)} activation-simple blocks at {args.output_dir}")
    else:
        rows, summary = analyze_cache(args.gpa_cache_dir, args.output_dir,
                                      layers, projections, ranks,
                                      checkpoint_dir=args.checkpoint_dir, **options)
        print(f"[gpa-spectrum] analyzed {len(rows)} blocks; "
              f"saved {len(summary)} summary rows to {args.output_dir}")


if __name__ == "__main__":
    main()
