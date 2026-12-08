#!/usr/bin/env python3
"""Analyze Q-I from existing FP32 block-GPA cache files only."""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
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
    if not isinstance(payload, dict) or not {"fingerprint", "rotation", "metrics"} <= set(payload) or set(payload) - {"fingerprint", "rotation", "metrics", "architecture"}:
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
    result = {"frobenius": float(np.linalg.norm(singular)), "zero_energy": zero}
    for rank in ranks:
        result[f"energy_rank_{rank}"] = float(cumulative[min(rank, len(singular)) - 1])
    for pct in (90, 95, 99):
        result[f"rank{pct}"] = (0 if zero else int(np.searchsorted(cumulative, pct / 100, side="left") + 1))
    return result, cumulative


def _write_csv(path: Path, rows: list[dict]):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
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
            matrix = np.full((len(layers), len(active)), np.nan)
            for li, layer in enumerate(layers):
                for pi, projection in enumerate(active):
                    sample = [rows[i][field] for i in selected
                              if rows[i]["layer"] == layer and rows[i]["projection"] == projection]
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
                  device: str | None = None):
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
    rows, spectra, cumulative = [], [], []
    raw = {"full": [], "partial": []}
    raw_keys = {"full": [], "partial": []}
    block_size = None
    for (layer, projection, group), (path, prefix) in sorted(files.items()):
        rotations, block_size = checked_rotations(path, prefix, group_size,
                                                  input_dims[projection], block_size,
                                                  architecture)
        for slot, q in enumerate(rotations[1:], start=1):
            for block, matrix in enumerate(q):
                remaining = input_dims[projection] - block * block_size
                dimension = min(block_size, remaining)
                block_type = "full" if dimension == block_size else "partial"
                active = matrix[:dimension, :dimension].to(device)
                singular = torch.linalg.svdvals(active - torch.eye(dimension, device=device)).cpu().numpy()
                metrics, curve = spectrum_metrics(singular, ranks)
                key = f"L{layer}_{projection}_G{group}_S{slot}_B{block}"
                row = {"layer": layer, "projection": projection, "group": group,
                       "non_anchor_slot": slot, "block": block, "block_type": block_type,
                       "dimension": dimension, "spectrum_key": key, **metrics}
                rows.append(row)
                spectra.append(singular.astype(np.float32))
                cumulative.append(curve.astype(np.float32))
                raw[block_type].append(singular.astype(np.float32))
                raw_keys[block_type].append(key)
    if not rows:
        raise ValueError("no non-anchor rotation blocks found")

    fields = ["frobenius", *(f"energy_rank_{rank}" for rank in ranks),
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
                    values = np.asarray([row[field] for row in selected], dtype=np.float64)
                    record.update({f"{field}_mean": float(values.mean()),
                                   f"{field}_std": float(values.std()),
                                   f"{field}_median": float(np.median(values))})
                summary.append(record)

    output_dir.mkdir(parents=True, exist_ok=True)
    plots = output_dir / "plots"
    plots.mkdir(exist_ok=True)
    _write_csv(output_dir / "per_block_metrics.csv", rows)
    _write_csv(output_dir / "layer_projection_summary.csv", summary)
    np.savez_compressed(output_dir / "singular_values.npz",
                        full_singular_values=np.stack(raw["full"]) if raw["full"] else np.empty((0, block_size)),
                        full_keys=np.asarray(raw_keys["full"]),
                        partial_singular_values=np.stack(raw["partial"]) if raw["partial"] else np.empty((0, 0)),
                        partial_keys=np.asarray(raw_keys["partial"]))
    plot_results(rows, spectra, cumulative, layers, projections, plots)
    return rows, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpa-cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--layers", default="all")
    parser.add_argument("--projections", default="gate,up,down")
    parser.add_argument("--ranks", default="16,32,64,128")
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
    rows, summary = analyze_cache(args.gpa_cache_dir, args.output_dir,
                                  layers, projections, ranks,
                                  input_dims={key: shape[1] for key, shape in
                                              architecture["projection_shapes"].items()},
                                  expected_experts=architecture["num_experts"])
    print(f"[gpa-spectrum] analyzed {len(rows)} blocks; "
          f"saved {len(summary)} summary rows to {args.output_dir}")


if __name__ == "__main__":
    main()
