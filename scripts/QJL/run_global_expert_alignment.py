#!/usr/bin/env python3
"""Global expert alignment and frequency-weighted FP base + exact SVD experiment."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from diagnose_codebook_base import select
from run_base_bundling import DEFAULT_MODEL_PATH, ensure_model_snapshot, load_model
from run_activation_bundle import _model_identity
from rescode.evaluation import evaluate_fewshot
from rescode.merging.eval_summary import report_eval_summary
from rescode.qjl.activation_alignment import block_gpa, right_rotate
from rescode.qjl.activation_bundle_model import materialize_expert_weight
from rescode.qjl.activation_calibration import (atomic_torch, collect_layerwise,
                                                get_execution_device)
from rescode.qjl.global_expert_alignment import (PROJECTIONS, compressed_expert_output,
    expert_output, group_experts, neuron_permutation,
    reconstruct_projection, similarity_metrics, storage_bytes, synchronize,
    weighted_base)
from rescode.qjl.model_adapter import model_spec_from_path, validate_model

FORMAT = "global-expert-alignment-v1"
METHODS = ("none", "permutation", "gpa256", "gpafull")


def _json_default(item):
    if isinstance(item, np.generic):
        return item.item()
    raise TypeError(f"Object of type {type(item).__name__} is not JSON serializable")


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True,
                              default=_json_default) + "\n")
    os.replace(tmp, path)


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    os.replace(tmp, path)


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def args_parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("calibrate", "align", "group", "compress", "eval", "report", "sweep", "extend-ranks"), required=True)
    p.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    p.add_argument("--output-dir", type=Path, default=Path("results/global_expert_alignment"))
    p.add_argument("--layers", default="all")
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--ranks", default="0,64,128,256,512")
    p.add_argument("--additional-ranks", default="",
                   help="Residual ranks to reconstruct from existing max-rank checkpoints")
    p.add_argument("--calibration-size", type=int, default=32)
    p.add_argument("--heldout-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--calibration-batch-size", type=int, default=1)
    p.add_argument("--expert-output-chunk", type=int, default=64)
    p.add_argument("--hidden-cache", choices=("auto", "gpu", "cpu", "disk"), default="disk")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--groups", type=int, default=0, help="0 selects Qwen=30, OLMoE=32")
    p.add_argument("--gpa-solver", choices=("legacy", "qr-reduced", "qr-hybrid", "auto"), default="legacy")
    p.add_argument("--gpa-polar-backend", choices=("svd", "qdwh"), default="svd")
    p.add_argument("--full-gpa-solver", choices=("legacy", "qr-reduced", "qr-hybrid", "auto"),
                   help="Full GPA solver only; defaults to --gpa-solver")
    p.add_argument("--full-gpa-polar-backend", choices=("svd", "qdwh"),
                   help="Full GPA polar backend only; defaults to --gpa-polar-backend")
    p.add_argument("--full-gpa-svd-driver", choices=("gesvdj", "gesvd", "auto"),
                   default="gesvdj")
    p.add_argument("--full-gpa-expert-chunk-size", type=int,
                   choices=(1, 4, 8, 16, 64), default=64)
    p.add_argument("--full-gpa-device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--singular-top-k", type=int, default=16)
    p.add_argument("--task", default="arc_easy,arc_challenge")
    p.add_argument("--eval-tag", default="",
                   help="Save additional eval results separately under evaluation/<tag>")
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--eval-limit", type=int, default=0)
    p.add_argument("--gpu-memory-fraction", type=float, default=.94)
    p.add_argument("--workspace-gpu-gib", type=float, default=6.0,
                   help="retained for command compatibility; align/compress stage model on CPU")
    p.add_argument("--heatmap-layers", default="0",
                   help="Layer IDs for PNG heatmaps, or all; NPZ is saved for every layer")
    p.add_argument("--exact-svd-check-layers", default="0",
                   help="Representative layers for randomized-versus-exact diagnostic check")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    a = p.parse_args(argv)
    a.model_path = a.model_path.expanduser().resolve()
    a.methods = [x.strip() for x in a.methods.split(",") if x.strip()]
    a.ranks = sorted({int(x) for x in a.ranks.split(",")})
    if (not a.methods or any(x not in METHODS for x in a.methods) or
            not a.ranks or min(a.ranks) < 0 or a.calibration_size < 1 or
            a.heldout_size < 1 or a.max_length < 1 or a.calibration_batch_size < 1 or
            a.expert_output_chunk < 1 or a.singular_top_k < 1 or a.eval_batch_size < 1 or
            a.eval_limit < 0 or a.workspace_gpu_gib < 0 or
            not 0 < a.gpu_memory_fraction <= 1):
        p.error("invalid experiment settings")
    if a.eval_tag and not a.eval_tag.replace("_", "").replace("-", "").isalnum():
        p.error("eval tag must contain only letters, digits, hyphens, or underscores")
    if a.eval_tag and a.mode != "eval":
        p.error("eval tag is supported only in eval mode")
    try:
        a.additional_ranks = sorted({int(x) for x in a.additional_ranks.split(",") if x.strip()})
    except ValueError:
        p.error("additional ranks must be comma-separated nonnegative integers")
    if a.mode == "extend-ranks" and (not a.additional_ranks or min(a.additional_ranks) < 0):
        p.error("extend-ranks requires --additional-ranks with nonnegative values")
    return a


def config(a, spec, layers):
    groups = a.groups or (30 if spec["model_type"] == "qwen2_moe" else 32)
    if not 1 <= groups <= spec["num_experts"]:
        raise ValueError("target group count must be between 1 and expert count")
    return {"format": FORMAT, "model_path": str(a.model_path),
            "model_identity": _model_identity(a.model_path), "architecture": spec,
            "layers": layers, "methods": a.methods, "ranks": a.ranks,
            "calibration_dataset": "allenai/c4/en", "calibration_size": a.calibration_size,
            "heldout_size": a.heldout_size, "max_length": a.max_length,
            "calibration_batch_size": a.calibration_batch_size, "seed": a.seed,
            "groups": groups, "grouping": "all-expert-mean-output-euclidean-average",
            "gpa_solver": a.gpa_solver, "gpa_polar_backend": a.gpa_polar_backend,
            "singular_top_k": a.singular_top_k}


def method_config(cfg, a, method):
    """Keep calibration/other-method fingerprints stable across Full GPA tuning."""
    if method != "gpafull":
        return cfg
    return {**cfg, "gpafull": {
        "solver": getattr(a, "full_gpa_solver", None) or cfg.get("gpa_solver", "legacy"),
        "polar_backend": getattr(a, "full_gpa_polar_backend", None) or cfg.get("gpa_polar_backend", "svd"),
        "svd_driver": getattr(a, "full_gpa_svd_driver", "gesvdj"),
        "expert_chunk_size": getattr(a, "full_gpa_expert_chunk_size", 64),
        "device": getattr(a, "full_gpa_device", "auto")}}


def check_manifest(path, value, resume):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"cache fingerprint differs: {path}; choose a new output directory")
        if not resume:
            raise FileExistsError(f"experiment already exists: {path}; pass --resume")
    else:
        atomic_json(path, value)


def mark_complete(marker, cfg, paths):
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError(f"stage artifact missing before completion: {marker}")
    atomic_json(marker, {"config_digest": digest(cfg),
                         "files": {str(p): p.stat().st_size for p in paths}})


def is_complete(marker, cfg):
    if not marker.is_file():
        return False
    try:
        item = json.loads(marker.read_text())
        return item["config_digest"] == digest(cfg) and all(
            Path(name).is_file() and Path(name).stat().st_size == size
            for name, size in item["files"].items())
    except (ValueError, KeyError, TypeError, OSError):
        return False


def _packed_batches(tokens, batch_size):
    result = []
    for start in range(0, len(tokens), batch_size):
        ids = torch.tensor(tokens[start:start + batch_size], dtype=torch.long)
        result.append({"input_ids": ids, "attention_mask": torch.ones_like(ids),
                       "sample_indices": list(range(start, start + len(ids)))})
    return result


def prepare_tokens(a, tokenizer, cfg):
    path = a.output_dir / "cache" / "tokens.pt"
    manifest = path.with_suffix(".json")
    source = {"model_identity": cfg["model_identity"], "dataset": "allenai/c4/en",
              "seed": a.seed, "calibration_size": a.calibration_size,
              "heldout_size": a.heldout_size, "max_length": a.max_length}
    if path.exists() and not manifest.exists():
        # A prior run stopped between the atomic tensor and manifest writes.
        path.unlink()
    if path.exists():
        if json.loads(manifest.read_text()) != source:
            raise ValueError("token cache fingerprint differs")
        payload = torch.load(path, map_location="cpu", weights_only=False)
    else:
        from datasets import load_dataset
        payload = {}
        for name, split, count in (("calibration", "train", a.calibration_size),
                                   ("heldout", "validation", a.heldout_size)):
            stream = load_dataset("allenai/c4", "en", split=split, streaming=True).shuffle(
                seed=a.seed, buffer_size=1000)
            rows, buffer = [], []
            for row in tqdm(stream, desc=f"[tokens] {name}", total=None, unit="document"):
                buffer.extend(tokenizer.encode(row["text"], add_special_tokens=False))
                while len(buffer) >= a.max_length and len(rows) < count:
                    rows.append(buffer[:a.max_length]); del buffer[:a.max_length]
                if len(rows) == count:
                    break
            if len(rows) != count or any(len(x) != a.max_length for x in rows):
                raise RuntimeError(f"C4 {name} token count incomplete")
            payload[name] = rows
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_torch(path, payload)
        atomic_json(manifest, source)
    for split, count in (("calibration", a.calibration_size), ("heldout", a.heldout_size)):
        if len(payload[split]) != count or any(len(x) != a.max_length for x in payload[split]):
            raise ValueError("cached C4 token count differs from config")
    return {split: _packed_batches(rows, a.calibration_batch_size)
            for split, rows in payload.items()}


class OutputObserver:
    """All expert outputs on common MoE inputs; router top-k counts on valid tokens."""
    def __init__(self, root, layers, n_experts, chunk, resume, cfg=None):
        self.root, self.layers, self.n_experts, self.chunk = root, layers, n_experts, chunk
        self.cfg = cfg
        self.skip = {layer for layer in layers if resume and (
            is_complete(root / f"layer_{layer}.complete.json", cfg) if cfg is not None
            else (root / f"layer_{layer}.pt").exists())}
        self.current = None
        self.sums = self.frequency = self.count = self.samples = None
        self.rows = []
        self.frequency_rows = []

    def flush(self):
        if self.current is None:
            return
        if self.current not in self.skip:
            if self.count == 0:
                raise RuntimeError(f"layer {self.current}: no calibration expert inputs")
            means = self.sums / self.count
            payload = {"format": FORMAT, "layer": self.current,
                       "mean_outputs": means.float(), "frequency": self.frequency.float(),
                       "calibration_tokens": self.count, "samples": self.samples}
            atomic_torch(self.root / f"layer_{self.current}.pt", payload)
            if self.cfg is not None:
                mark_complete(self.root / f"layer_{self.current}.complete.json",
                    self.cfg, [self.root / f"layer_{self.current}.pt",
                    self.root / "covariance" / f"calibration_layer_{self.current}.pt",
                    self.root / "covariance" / f"heldout_layer_{self.current}.pt"])
            self.rows.append({"layer": self.current, "calibration_tokens": self.count,
                              "routed_assignments": int(self.frequency.sum()),
                              "zero_frequency_experts": int((self.frequency == 0).sum())})
            self.frequency_rows.extend({"layer": self.current, "expert": i,
                "topk_count": int(value), "topk_frequency": float(value / self.frequency.sum())}
                for i, value in enumerate(self.frequency))
        self.current = None

    @torch.no_grad()
    def __call__(self, layer, split, block, hidden, attention_mask):
        if layer != self.current:
            self.flush()
            self.current = layer
            self.sums = torch.zeros(self.n_experts, hidden.shape[-1], dtype=torch.float64)
            self.frequency = torch.zeros(self.n_experts, dtype=torch.int64)
            self.count = 0
            self.samples = {}
        if layer in self.skip:
            return
        valid = attention_mask.reshape(-1).bool().to(hidden.device)
        x = hidden.reshape(-1, hidden.shape[-1])[valid].detach()
        if not x.numel():
            return
        if split not in self.samples:
            self.samples[split] = x[:min(128, len(x))].cpu()
        if split != "calibration":
            return
        selected = torch.topk(torch.softmax(block.gate(x).float(), dim=-1),
                              block.top_k, dim=-1).indices
        self.frequency += torch.bincount(selected.reshape(-1), minlength=self.n_experts).cpu()
        self.count += len(x)
        for i, expert in enumerate(block.experts):
            total = torch.zeros(x.shape[1], dtype=torch.float64)
            for start in range(0, len(x), self.chunk):
                z = expert(x[start:start + self.chunk]).float()
                total += z.sum(0).double().cpu()
            self.sums[i] += total


def calibrate(a, model, tokenizer, cfg):
    root = a.output_dir / "cache" / "global_calibration"
    root.mkdir(parents=True, exist_ok=True)
    check_manifest(root / "manifest.json", {"source": cfg, "stage": "calibration"}, a.resume)
    observer = OutputObserver(root, cfg["layers"], cfg["architecture"]["num_experts"],
                              a.expert_output_chunk, a.resume, cfg)
    if len(observer.skip) == len(cfg["layers"]):
        if (not (a.output_dir / "calibration_summary.csv").exists() or
                not (a.output_dir / "calibration_frequency.csv").exists()):
            rows = []
            frequencies = []
            for layer in cfg["layers"]:
                entry = torch.load(root / f"layer_{layer}.pt", map_location="cpu",
                                   weights_only=False)
                rows.append({"layer": layer, "calibration_tokens": entry["calibration_tokens"],
                             "routed_assignments": int(entry["frequency"].sum()),
                             "zero_frequency_experts": int((entry["frequency"] == 0).sum())})
                frequencies.extend({"layer": layer, "expert": i,
                    "topk_count": int(value),
                    "topk_frequency": float(value / entry["frequency"].sum())}
                    for i, value in enumerate(entry["frequency"]))
            save_csv(a.output_dir / "calibration_summary.csv", rows)
            save_csv(a.output_dir / "calibration_frequency.csv", frequencies)
        return
    batches = prepare_tokens(a, tokenizer, cfg)
    profiles, mode = collect_layerwise(model.model, batches, cfg["layers"], root / "covariance",
                                        hidden_cache=a.hidden_cache, resume=a.resume,
                                        observer=observer)
    observer.flush()
    summary_path = a.output_dir / "calibration_summary.csv"
    frequency_path = a.output_dir / "calibration_frequency.csv"
    completed = {int(r["layer"]) for r in observer.rows}
    save_csv(summary_path, [r for r in read_csv(summary_path) if int(r["layer"]) not in completed]
             + observer.rows)
    save_csv(frequency_path, [r for r in read_csv(frequency_path)
                              if int(r["layer"]) not in completed] + observer.frequency_rows)
    atomic_json(root / "profile.json", {"hidden_cache": mode, "layers": profiles})


def read_weights(model, layer, key, cfg, device="cpu"):
    block = model.model.layers[layer].mlp
    return [materialize_expert_weight(block, layer, i, key,
            {"model_path": str(cfg["model_path"])}, torch.device(device)).float()
            for i in range(len(block.experts))]


def cuda_memory_state(*, release_cache=False):
    if not torch.cuda.is_available():
        return {"allocated_bytes": 0, "reserved_bytes": 0, "free_bytes": 0}
    if release_cache:
        torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    return {"allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(), "free_bytes": free}


def work_device(bytes_required, *, stage="work", requested="auto"):
    if requested not in ("auto", "cuda", "cpu"):
        raise ValueError(f"invalid execution device: {requested}")
    if requested == "cpu":
        print(f"[{stage}] execution device: CPU (requested)", flush=True)
        return torch.device("cpu")
    if not torch.cuda.is_available():
        if requested == "cuda":
            raise RuntimeError(f"[{stage}] CUDA requested but unavailable")
        print(f"[{stage}] CPU fallback: CUDA unavailable", flush=True)
        return torch.device("cpu")
    memory = cuda_memory_state(release_cache=True)
    free = memory["free_bytes"]
    print(f"[{stage}] CUDA allocated={memory['allocated_bytes']/1024**3:.2f} GiB "
          f"reserved={memory['reserved_bytes']/1024**3:.2f} GiB "
          f"free={free/1024**3:.2f} GiB", flush=True)
    threshold = int(bytes_required * 1.3 + 512 * 1024**2)
    if free < threshold:
        if requested == "cuda":
            raise MemoryError(f"[{stage}] CUDA forced but free {free/1024**3:.2f} GiB "
                              f"< estimated {threshold/1024**3:.2f} GiB")
        print(f"[{stage}] CPU fallback: free CUDA {free / 1024**3:.2f} GiB < "
              f"estimated {threshold / 1024**3:.2f} GiB", flush=True)
        return torch.device("cpu")
    return torch.device("cuda")


def model_load_fraction(a):
    if not torch.cuda.is_available():
        return a.gpu_memory_fraction
    total = torch.cuda.get_device_properties(0).total_memory
    reserve = a.workspace_gpu_gib * 1024**3
    fraction = min(a.gpu_memory_fraction, max(.1, (total - reserve) / total))
    print(f"[model] GPU fraction {fraction:.3f}; reserved workspace "
          f"{a.workspace_gpu_gib:.1f} GiB", flush=True)
    return fraction


def load_staging_model(source):
    """Alignment and compression only read weights; keep the model off GPU."""
    model = AutoModelForCausalLM.from_pretrained(str(source),
        torch_dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True,
        trust_remote_code=True)
    model.eval()
    print("[model] CPU weight staging for alignment/compression", flush=True)
    return model


def _plot_matrices(path, matrices):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path.mkdir(parents=True, exist_ok=True)
    for key in ("cosine", "cka", "frobenius", "normalized_frobenius", "left_topk", "right_topk"):
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(matrices[key], vmin=0 if key != "cosine" else -1,
                       vmax=1 if key in ("cosine", "cka", "left_topk", "right_topk") else None,
                       cmap="viridis")
        ax.set(xlabel="Expert ID", ylabel="Expert ID", title=key)
        fig.colorbar(im, ax=ax)
        fig.tight_layout(); fig.savefig(path / f"{key}.png", dpi=160); plt.close(fig)


def _save_analysis(a, layer, method, key, stage, weights, reference, *, reuse_cache=True):
    out = a.output_dir / "alignment_matrices" / method / f"layer_{layer}" / key / stage
    out.mkdir(parents=True, exist_ok=True)
    npz = out / "matrices.npz"
    rows_path = out / "metrics.json"
    if a.resume and reuse_cache and npz.is_file() and rows_path.is_file():
        cached_rows = json.loads(rows_path.read_text())
        needs_exact = (layer in getattr(a, "exact_svd_check_layers", [0]) and
                       len(weights) >= 2 and (method == "original" or method.startswith("gpa")) and
                       not any(r["metric"] == "randomized_left_topk_absolute_error"
                               for r in cached_rows))
        if needs_exact:
            exact = similarity_metrics(weights[:2], top_k=a.singular_top_k, exact_svd=True)
            approx = similarity_metrics(weights[:2], top_k=a.singular_top_k)
            for side in ("left_topk", "right_topk"):
                cached_rows.append({"layer": layer, "method": method, "projection": key,
                    "stage": stage, "metric": f"randomized_{side}_absolute_error",
                    "mean": abs(float(exact[side][0, 1] - approx[side][0, 1])),
                    "std": 0.0})
            atomic_json(rows_path, cached_rows)
        if not (out / "center_distances.csv").is_file():
            with np.load(npz) as data:
                save_csv(out / "center_distances.csv", [
                    {"layer": layer, "method": method, "projection": key,
                     "stage": stage, "expert": i,
                     "distance_own_center": float(data["distance_own_center"][i]),
                     "distance_fixed_center": float(data["distance_fixed_center"][i])}
                    for i in range(len(weights))])
        if layer in getattr(a, "heatmap_layers", [0]) and not all(
            (out / f"{metric}.png").is_file() for metric in
            ("cosine", "cka", "frobenius", "normalized_frobenius", "left_topk", "right_topk")):
            with np.load(npz) as data:
                _plot_matrices(out, {name: data[name] for name in data.files})
        return cached_rows
    metrics = similarity_metrics(weights, reference, a.singular_top_k)
    temporary = out / f"matrices.tmp{os.getpid()}.npz"
    np.savez_compressed(temporary, **metrics)
    os.replace(temporary, npz)
    if layer in getattr(a, "heatmap_layers", [0]):
        _plot_matrices(out, metrics)
    save_csv(out / "center_distances.csv", [
        {"layer": layer, "method": method, "projection": key, "stage": stage,
         "expert": i, "distance_own_center": float(metrics["distance_own_center"][i]),
         "distance_fixed_center": float(metrics["distance_fixed_center"][i])}
        for i in range(len(weights))])
    rows = []
    for metric, value in metrics.items():
        values = value[np.triu_indices(len(weights), k=1)] if value.ndim == 2 else value
        rows.append({"layer": layer, "method": method, "projection": key,
                     "stage": stage, "metric": metric, "mean": float(np.mean(values)),
                     "std": float(np.std(values))})
    if (layer in getattr(a, "exact_svd_check_layers", [0]) and len(weights) >= 2 and
            (method == "original" or method.startswith("gpa"))):
        exact = similarity_metrics(weights[:2], top_k=a.singular_top_k, exact_svd=True)
        approx = similarity_metrics(weights[:2], top_k=a.singular_top_k)
        for side in ("left_topk", "right_topk"):
            rows.append({"layer": layer, "method": method, "projection": key,
                         "stage": stage, "metric": f"randomized_{side}_absolute_error",
                         "mean": abs(float(exact[side][0, 1] - approx[side][0, 1])),
                         "std": 0.0})
    atomic_json(rows_path, rows)
    return rows


def _render_cached_heatmaps(directory):
    names = ("cosine", "cka", "frobenius", "normalized_frobenius",
             "left_topk", "right_topk")
    if all((directory / f"{name}.png").is_file() for name in names):
        return
    with np.load(directory / "matrices.npz") as data:
        _plot_matrices(directory, {name: data[name] for name in data.files})


def _rebuild_alignment_summary(a, cfg):
    rows = []
    for layer in cfg["layers"]:
        for key in PROJECTIONS:
            original = (a.output_dir / "alignment_matrices" / "original" /
                        f"layer_{layer}" / key / "before" / "metrics.json")
            if original.is_file():
                rows.extend(json.loads(original.read_text()))
        for method in cfg["methods"]:
            directory = a.output_dir / "alignment" / method
            marker = directory / f"layer_{layer}.complete.json"
            records = directory / f"layer_{layer}_metrics.json"
            if is_complete(marker, method_config(cfg, a, method)) and records.is_file():
                rows.extend(json.loads(records.read_text()))
    save_csv(a.output_dir / "alignment_summary.csv", rows)


def _permutation_fit(originals, layer):
    m = originals[0]["gate"].shape[0]
    bytes_needed = sum(t.numel() * 4 for t in originals[0].values()) * 3 + m * m * 4
    device = work_device(bytes_needed, stage=f"align layer {layer} permutation")
    synchronize(device); started = time.perf_counter()
    reference = {key: value.to(device) for key, value in originals[0].items()}
    permutations = [torch.arange(m)]
    for i in tqdm(range(1, len(originals)), desc=f"[permutation] layer {layer}",
                  unit="expert", leave=False):
        target = {key: value.to(device) for key, value in originals[i].items()}
        permutations.append(neuron_permutation(reference, target, device=device))
        del target
    synchronize(device)
    return permutations, time.perf_counter() - started, str(device)


def _gpa_fit(original, a, method, layer, key):
    size = 256 if method == "gpa256" else original[0].shape[1]
    n = len(original)
    count = (original[0].shape[1] + size - 1) // size
    transform_bytes = n * count * size * size * 4
    weight_bytes = sum(w.numel() * 4 for w in original)
    solver = (getattr(a, "full_gpa_solver", None) or a.gpa_solver
              if method == "gpafull" else a.gpa_solver)
    polar_backend = (getattr(a, "full_gpa_polar_backend", None) or a.gpa_polar_backend
                     if method == "gpafull" else a.gpa_polar_backend)
    svd_driver = (getattr(a, "full_gpa_svd_driver", "gesvdj")
                  if method == "gpafull" else "gesvdj")
    chunk_size = (getattr(a, "full_gpa_expert_chunk_size", 64)
                  if method == "gpafull" and solver == "legacy" and
                  polar_backend == "svd" else None)
    requested = (getattr(a, "full_gpa_device", "auto")
                 if method == "gpafull" else "auto")
    device = work_device(weight_bytes * 2 + transform_bytes * 2,
                         stage=f"align layer {layer} {key} {method}", requested=requested)
    memory_before = cuda_memory_state()
    progress_bar = tqdm(total=count * 20, desc=f"[GPA] {layer} {key} {method}",
                        unit="iteration", leave=False)
    def progress(_block, _iteration, block_count, _maximum):
        progress_bar.update(block_count)
    try:
        synchronize(device); started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        staged = [w.to(device) for w in original]
        try:
            q, metadata = block_gpa(staged, size, solver=solver,
                                    svd_driver=svd_driver, polar_backend=polar_backend,
                                    objective="weight", progress=progress,
                                    validation_scope=(layer, key, method),
                                    expert_chunk_size=chunk_size,
                                    profile_iterations=(method == "gpafull"))
        except torch.cuda.OutOfMemoryError:
            if device.type != "cuda" or requested == "cuda":
                raise
            del staged
            torch.cuda.empty_cache()
            print(f"[align layer {layer} {key}] CPU fallback: CUDA OOM during GPA", flush=True)
            device = torch.device("cpu")
            staged = original
            q, metadata = block_gpa(staged, size, solver=solver,
                                    svd_driver=svd_driver, polar_backend=polar_backend,
                                    objective="weight", progress=progress,
                                    validation_scope=(layer, key, method),
                                    expert_chunk_size=chunk_size,
                                    profile_iterations=(method == "gpafull"))
        rotations = [None if qi is None else qi.cpu() for qi in q]
        synchronize(device); seconds = time.perf_counter() - started
        aligned = [right_rotate(w, qi).cpu() for w, qi in zip(staged, q)]
        del staged, q
        metadata["gpu_peak_allocated_bytes"] = (torch.cuda.max_memory_allocated(device)
            if device.type == "cuda" else 0)
        gc.collect()
        memory_after = cuda_memory_state(release_cache=True)
        metadata["cuda_memory_before"] = memory_before
        metadata["cuda_memory_after"] = memory_after
        metadata["requested_device"] = requested
        print(f"[align layer {layer} {key} {method}] device={device} "
              f"allocated={memory_after['allocated_bytes']/1024**3:.2f} GiB "
              f"reserved={memory_after['reserved_bytes']/1024**3:.2f} GiB "
              f"free={memory_after['free_bytes']/1024**3:.2f} GiB", flush=True)
    finally:
        progress_bar.close()
    return rotations, aligned, metadata, seconds, str(device)


def align(a, model, cfg):
    for method in a.methods:
        method_cfg = method_config(cfg, a, method)
        for layer in tqdm(cfg["layers"], desc=f"[align] {method}", unit="layer"):
            directory = a.output_dir / "alignment" / method
            path = directory / f"layer_{layer}.pt"
            metadata_path = directory / f"layer_{layer}_metadata.json"
            rows_path = directory / f"layer_{layer}_metrics.json"
            marker = directory / f"layer_{layer}.complete.json"
            if a.resume and is_complete(marker, method_cfg):
                if layer in getattr(a, "heatmap_layers", [0]):
                    for key in PROJECTIONS:
                        _render_cached_heatmaps(a.output_dir / "alignment_matrices" /
                            "original" / f"layer_{layer}" / key / "before")
                        if method != "none":
                            _render_cached_heatmaps(a.output_dir / "alignment_matrices" /
                                method / f"layer_{layer}" / key / "after")
                continue
            rows, transforms, metadata = [], {}, {"projections": {}}
            seconds = 0.0
            if method == "permutation":
                originals = [dict(zip(PROJECTIONS, matrices)) for matrices in zip(*(
                    read_weights(model, layer, key, cfg) for key in PROJECTIONS))]
                for key in PROJECTIONS:
                    original = [item[key] for item in originals]
                    fixed = sum(original) / len(original)
                    _save_analysis(a, layer, "original", key, "before", original, fixed)
                permutations, seconds, device_name = _permutation_fit(originals, layer)
                transforms["permutations"] = permutations
                metadata["device"] = device_name
            for key in tqdm(PROJECTIONS, desc=f"[diagnostics] layer {layer} {method}",
                            unit="projection", leave=False):
                original = ([item[key] for item in originals] if method == "permutation"
                            else read_weights(model, layer, key, cfg))
                fixed = sum(original) / len(original)
                before = _save_analysis(a, layer, "original", key, "before", original, fixed)
                if method == "none":
                    rows.extend({**row, "method": method, "stage": "after"} for row in before)
                    metadata["projections"][key] = {"device": "none", "seconds": 0.0}
                    continue
                if method == "permutation":
                    aligned = [w.index_select(0 if key != "down" else 1, p)
                               for w, p in zip(original, transforms["permutations"])]
                    metadata["projections"][key] = {"device": device_name, "seconds": None}
                else:
                    rotations, aligned, gpa_metadata, elapsed, device_name = _gpa_fit(
                        original, a, method, layer, key)
                    transforms[key] = rotations
                    seconds += elapsed
                    metadata["projections"][key] = {"device": device_name,
                                                     "seconds": elapsed, "gpa": gpa_metadata}
                rows.extend(_save_analysis(a, layer, method, key, "after", aligned, fixed,
                                          reuse_cache=(method != "gpafull")))
                if method.startswith("gpa"):
                    before_npz = (a.output_dir / "alignment_matrices" / "original" /
                                  f"layer_{layer}" / key / "before" / "matrices.npz")
                    after_npz = (a.output_dir / "alignment_matrices" / method /
                                 f"layer_{layer}" / key / "after" / "matrices.npz")
                    with np.load(before_npz) as before_data, np.load(after_npz) as after_data:
                        gap = float(np.max(np.abs(before_data["cka"] - after_data["cka"])))
                    chosen = ([1, len(original) - 1] if layer in getattr(
                        a, "exact_svd_check_layers", [0]) and len(original) > 2 else [min(1, len(original) - 1)])
                    singular_gap = 0.0
                    for i in chosen:
                        before_s = torch.linalg.svdvals(original[i])
                        after_s = torch.linalg.svdvals(aligned[i])
                        singular_gap = max(singular_gap, float(torch.linalg.vector_norm(
                            before_s - after_s) / torch.linalg.vector_norm(before_s).clamp_min(1e-30)))
                    metadata["projections"][key].update(
                        cka_invariance_max_abs=gap, singular_invariance_max_relative=singular_gap)
                    if gap > 1e-3 or singular_gap > 1e-3:
                        raise RuntimeError(f"GPA invariance failed: layer {layer} {key}")
                del original, aligned, fixed
            if method == "permutation":
                del originals
            transforms.update({"format": FORMAT, "layer": layer, "method": method,
                               "seconds": seconds, "calibration_digest": digest(cfg),
                               "method_digest": digest(method_cfg)})
            devices = sorted({item["device"] for item in metadata["projections"].values()})
            metadata.update({"layer": layer, "method": method, "seconds": seconds,
                             "device": metadata.get("device", ",".join(devices))})
            rows.append({"layer": layer, "method": method, "projection": "all",
                         "stage": "alignment", "metric": "alignment_seconds",
                         "mean": seconds, "std": 0.0,
                         "execution_device": metadata["device"]})
            atomic_torch(path, transforms)
            atomic_json(metadata_path, metadata)
            atomic_json(rows_path, rows)
            required = [path, metadata_path, rows_path]
            for key in PROJECTIONS:
                before_dir = (a.output_dir / "alignment_matrices" / "original" /
                              f"layer_{layer}" / key / "before")
                required.extend([before_dir / "matrices.npz", before_dir / "metrics.json",
                                 before_dir / "center_distances.csv"])
                if method != "none":
                    after_dir = (a.output_dir / "alignment_matrices" / method /
                                 f"layer_{layer}" / key / "after")
                    required.extend([after_dir / "matrices.npz", after_dir / "metrics.json",
                                     after_dir / "center_distances.csv"])
                if layer in getattr(a, "heatmap_layers", [0]):
                    for name in ("cosine", "cka", "frobenius", "normalized_frobenius",
                                 "left_topk", "right_topk"):
                        required.append(before_dir / f"{name}.png")
                        if method != "none":
                            required.append(after_dir / f"{name}.png")
            mark_complete(marker, method_cfg, required)
            _rebuild_alignment_summary(a, cfg)
            report(a, cfg)
            gc.collect()
    _rebuild_alignment_summary(a, cfg)
    report(a, cfg)


def grouping(a, cfg):
    output = a.output_dir / "groups.json"
    marker = a.output_dir / "groups.complete.json"
    if a.resume and is_complete(marker, cfg):
        return
    result, rows, statistics = {}, [], []
    source = a.output_dir / "cache" / "global_calibration"
    for layer in tqdm(cfg["layers"], desc="[group]", unit="layer"):
        path = source / f"layer_{layer}.pt"
        if not path.exists():
            raise FileNotFoundError(f"calibrate first: {path}")
        entry = torch.load(path, map_location="cpu", weights_only=False)
        groups = group_experts(entry["mean_outputs"], cfg["groups"])
        result[str(layer)] = groups
        statistics.append({"layer": layer, "group_count": len(groups),
                           "maximum_group_size": max(map(len, groups)),
                           "singleton_ratio": sum(len(g) == 1 for g in groups) / len(groups),
                           "size_distribution": json.dumps([len(g) for g in groups])})
        for gid, group in enumerate(groups):
            rows.append({"layer": layer, "group": gid, "size": len(group),
                         "frequency": float(entry["frequency"][group].sum()),
                         "singleton": len(group) == 1})
    atomic_json(output, {"format": FORMAT, "calibration_digest": digest(cfg), "layers": result})
    save_csv(a.output_dir / "group_summary.csv", rows)
    save_csv(a.output_dir / "group_statistics.csv", statistics)
    mark_complete(marker, cfg, [output, a.output_dir / "group_summary.csv",
                                a.output_dir / "group_statistics.csv"])


def _load_groups(a, cfg):
    if not is_complete(a.output_dir / "groups.complete.json", cfg):
        raise FileNotFoundError("grouping stage is incomplete; run --mode group")
    payload = json.loads((a.output_dir / "groups.json").read_text())
    if payload["calibration_digest"] != digest(cfg):
        raise ValueError("group cache fingerprint differs")
    return payload["layers"]


def _original_neuron_coordinates(weight, key, method, transform, expert):
    if method != "permutation":
        return weight
    inverse = torch.argsort(transform["permutations"][expert]).to(weight.device)
    return weight.index_select(0 if key != "down" else 1, inverse)


def _relative(a, b):
    return float(torch.linalg.vector_norm((a - b).float()) /
                 torch.linalg.vector_norm(b.float()).clamp_min(1e-30))


def _output_error(original, estimated, cov):
    if cov is None:
        return None
    c = cov.float().to(estimated.device)
    e = (original - estimated).float()
    numerator = torch.sum((e @ c) * e).clamp_min(0)
    denominator = torch.sum((original.float() @ c) * original.float()).clamp_min(1e-30)
    return float(torch.sqrt(numerator / denominator))


def _rebuild_compression_summaries(a, cfg):
    mapping = {"base.csv": "base_summary.csv",
               "compression.csv": "compression_summary.csv",
               "ffn.csv": "expert_ffn_summary.csv",
               "storage.csv": "storage_summary.csv"}
    for source_name, summary_name in mapping.items():
        combined = []
        for method in cfg["methods"]:
            for layer in cfg["layers"]:
                marker = (a.output_dir / "checkpoints" / method /
                          f"layer_{layer}.complete.json")
                if is_complete(marker, method_config(cfg, a, method)):
                    combined.extend(read_csv(a.output_dir / "metrics" / method /
                        f"layer_{layer}" / source_name))
        save_csv(a.output_dir / summary_name, combined)


def compress(a, model, cfg):
    groups = _load_groups(a, cfg)
    rows = read_csv(a.output_dir / "compression_summary.csv") if a.resume else []
    base_rows = read_csv(a.output_dir / "base_summary.csv") if a.resume else []
    ffn_rows = read_csv(a.output_dir / "expert_ffn_summary.csv") if a.resume else []
    storage_rows = read_csv(a.output_dir / "storage_summary.csv") if a.resume else []
    for method in a.methods:
        method_cfg = method_config(cfg, a, method)
        for layer in tqdm(cfg["layers"], desc=f"[compress] {method}", unit="layer"):
            out = a.output_dir / "checkpoints" / method / f"layer_{layer}.pt"
            marker = out.with_suffix(".complete.json")
            if a.resume and is_complete(marker, method_cfg):
                continue
            rows = [r for r in rows if not (r["method"] == method and int(r["layer"]) == layer)]
            base_rows = [r for r in base_rows if not (r["method"] == method and int(r["layer"]) == layer)]
            ffn_rows = [r for r in ffn_rows if not (r["method"] == method and int(r["layer"]) == layer)]
            storage_rows = [r for r in storage_rows if not (r["method"] == method and int(r["layer"]) == layer)]
            trans_path = a.output_dir / "alignment" / method / f"layer_{layer}.pt"
            if not trans_path.exists():
                raise FileNotFoundError(f"align first: {trans_path}")
            transform = torch.load(trans_path, map_location="cpu", weights_only=False)
            if transform["calibration_digest"] != digest(cfg):
                raise ValueError("alignment cache fingerprint differs")
            if method == "gpafull" and transform.get("method_digest") != digest(method_cfg):
                raise ValueError("Full GPA settings differ from alignment cache")
            info = torch.load(a.output_dir / "cache" / "global_calibration" /
                              f"layer_{layer}.pt", map_location="cpu", weights_only=False)
            cal = torch.load(a.output_dir / "cache" / "global_calibration" / "covariance" /
                             f"calibration_layer_{layer}.pt", map_location="cpu", weights_only=False)
            held = torch.load(a.output_dir / "cache" / "global_calibration" / "covariance" /
                              f"heldout_layer_{layer}.pt", map_location="cpu", weights_only=False)
            layer_groups = groups[str(layer)]
            shape = cfg["architecture"]["projection_shapes"]
            max_matrix_bytes = max(int(np.prod(s)) * 4 for s in shape.values())
            device = work_device(max_matrix_bytes * 8,
                                 stage=f"compress layer {layer} {method}")
            state = {"format": FORMAT, "layer": layer, "method": method,
                     "groups": layer_groups, "bases": {}, "experts": {},
                     "max_rank": max(a.ranks), "config_digest": digest(cfg),
                     "method_digest": digest(method_cfg),
                     "compression_device": str(device)}
            spectrum = {}
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            synchronize(device); started = time.perf_counter()
            for key in tqdm(PROJECTIONS, desc=f"[compress] layer {layer} {method}", leave=False):
                original = read_weights(model, layer, key, cfg)
                state["bases"][key] = {}
                for gid, group in enumerate(tqdm(layer_groups, desc=f"[compress] {key} groups", leave=False)):
                    if len(group) == 1:
                        i = group[0]
                        state["bases"][key][gid] = original[i].to(torch.bfloat16).cpu()
                        state["experts"].setdefault(i, {})[key] = {
                            "group": gid, "singleton": True, "rotation": None,
                            "u": None, "v": None}
                        base_rows.append({"method": method, "layer": layer, "projection": key,
                                          "group": gid, "group_size": 1, "expert": i,
                                          "base_weight_relative_l2": 0.0,
                                          "base_weight_relative_l2_fp32": 0.0,
                                          "base_calibration_l2": 0.0,
                                          "base_heldout_l2": 0.0,
                                          "base_calibration_l2_fp32": 0.0,
                                          "base_heldout_l2_fp32": 0.0})
                        for rank in a.ranks:
                            rows.append({"method": method, "layer": layer, "projection": key,
                                         "group": gid, "group_size": 1, "expert": i,
                                         "rank": rank, "residual_norm_ratio": 0.0,
                                         "energy_retention": 1.0,
                                         "svd_truncation_relative_original": 0.0,
                                         "theoretical_weight_relative_l2_fp32": 0.0,
                                         "theoretical_calibration_l2_fp32": 0.0,
                                         "theoretical_heldout_l2_fp32": 0.0})
                        continue
                    selected = []
                    for i in group:
                        w = original[i].to(device)
                        if method == "permutation":
                            w = w.index_select(0 if key != "down" else 1,
                                               transform["permutations"][i].to(device))
                        elif method.startswith("gpa") and transform[key][i] is not None:
                            w = right_rotate(w, transform[key][i].to(device))
                        selected.append(w)
                    base = weighted_base(selected, info["frequency"][group])
                    state["bases"][key][gid] = base.to(torch.bfloat16).cpu()
                    for i, w in zip(group, selected):
                        rotation = (transform[key][i] if method.startswith("gpa") else None)
                        residual = w - base
                        u, s, vh = torch.linalg.svd(residual, full_matrices=False)
                        k = min(max(a.ranks), s.numel())
                        state["experts"].setdefault(i, {})[key] = {
                            "group": gid, "singleton": False,
                            "rotation": rotation, "u": (u[:, :k] * s[:k]).to(torch.bfloat16).cpu(),
                            "v": vh[:k].to(torch.bfloat16).cpu()}
                        spectrum[f"{key}_{i}"] = s.cpu().numpy()
                        b_orig = original[i].to(device)
                        base_effective = (right_rotate(base, rotation.to(device).transpose(-1, -2))
                                          if rotation is not None else base)
                        base_effective = _original_neuron_coordinates(
                            base_effective, key, method, transform, i)
                        fp32_base_weight = _relative(base_effective, b_orig)
                        fp32_base_cal = _output_error(b_orig, base_effective,
                            cal["experts"][i][key]["covariance"])
                        fp32_base_held = _output_error(b_orig, base_effective,
                            held["experts"][i][key]["covariance"])
                        base_rows.append({"method": method, "layer": layer, "projection": key,
                                          "group": gid, "group_size": len(group), "expert": i,
                                          "base_weight_relative_l2": fp32_base_weight,
                                          "base_weight_relative_l2_fp32": fp32_base_weight,
                                          "base_calibration_l2": fp32_base_cal,
                                          "base_calibration_l2_fp32": fp32_base_cal,
                                          "base_heldout_l2": fp32_base_held,
                                          "base_heldout_l2_fp32": fp32_base_held})
                        energy = s.square(); total = energy.sum().clamp_min(1e-30)
                        for rank in a.ranks:
                            r = min(rank, len(s))
                            truncation = float(torch.sqrt(energy[r:].sum()) /
                                               torch.linalg.vector_norm(b_orig).clamp_min(1e-30))
                            theoretical = base if r == 0 else base + (u[:, :r] * s[:r]) @ vh[:r]
                            if rotation is not None:
                                theoretical = right_rotate(theoretical,
                                    rotation.to(device).transpose(-1, -2))
                            theoretical = _original_neuron_coordinates(
                                theoretical, key, method, transform, i)
                            rows.append({"method": method, "layer": layer, "projection": key,
                                         "group": gid, "group_size": len(group), "expert": i,
                                         "rank": rank, "residual_norm_ratio": float(
                                             torch.linalg.vector_norm(residual) /
                                             torch.linalg.vector_norm(b_orig).clamp_min(1e-30)),
                                         "energy_retention": float(energy[:r].sum() / total),
                                         "svd_truncation_relative_original": truncation,
                                         "theoretical_weight_relative_l2_fp32": _relative(
                                             theoretical, b_orig),
                                         "theoretical_calibration_l2_fp32": _output_error(
                                             b_orig, theoretical,
                                             cal["experts"][i][key]["covariance"]),
                                         "theoretical_heldout_l2_fp32": _output_error(
                                             b_orig, theoretical,
                                             held["experts"][i][key]["covariance"])})
                    del selected, base
                del original
                gc.collect()
            synchronize(device); seconds = time.perf_counter() - started
            state["compression_seconds"] = seconds
            peak_gpu_bytes = max((torch.cuda.max_memory_allocated(i)
                                  for i in range(torch.cuda.device_count())), default=0)
            indexed = {(r["projection"], r["expert"], r["rank"]): r for r in rows
                       if r["method"] == method and r["layer"] == layer}
            base_index = {(r["projection"], r["expert"]): r for r in base_rows
                          if r["method"] == method and r["layer"] == layer}
            for key in PROJECTIONS:
                original = read_weights(model, layer, key, cfg)
                for i, w in enumerate(tqdm(original, desc=f"[metrics] {key}", leave=False)):
                    for rank in a.ranks:
                        estimated = reconstruct_projection(state, key, i, rank)
                        if not state["experts"][i][key]["singleton"]:
                            estimated = _original_neuron_coordinates(
                                estimated, key, method, transform, i)
                        record = indexed[(key, i, rank)]
                        weight_error = _relative(estimated, w)
                        calibration_error = _output_error(
                            w, estimated, cal["experts"][i][key]["covariance"])
                        heldout_error = _output_error(
                            w, estimated, held["experts"][i][key]["covariance"])
                        record.update({"final_weight_relative_l2": weight_error,
                            "final_weight_relative_l2_bf16": weight_error,
                            "final_calibration_l2": calibration_error,
                            "final_calibration_l2_bf16": calibration_error,
                            "final_heldout_l2": heldout_error,
                            "final_heldout_l2_bf16": heldout_error})
                        if rank == 0:
                            base_index[(key, i)].update({
                                "base_weight_relative_l2_bf16": weight_error,
                                "base_calibration_l2_bf16": calibration_error,
                                "base_heldout_l2_bf16": heldout_error})
                del original
            samples = info.get("samples", {})
            if samples:
                originals = [dict(zip(PROJECTIONS, matrices)) for matrices in zip(*(
                    read_weights(model, layer, key, cfg) for key in PROJECTIONS))]
                for i, original in enumerate(tqdm(originals, desc="[metrics] FFN", leave=False)):
                    for split, x in samples.items():
                        x = x.float()
                        y = expert_output(original, x)
                        base_state = {"bases": state["bases"], "experts": state["experts"]}
                        base = compressed_expert_output(base_state, i, 0, x)
                        for rank in a.ranks:
                            estimated = compressed_expert_output(base_state, i, rank, x)
                            ffn_rows.append({"method": method, "layer": layer,
                                             "group": state["experts"][i]["gate"]["group"],
                                             "group_size": len(layer_groups[state["experts"][i]["gate"]["group"]]),
                                             "expert": i, "split": split, "rank": rank,
                                             "base_ffn_relative_l2": _relative(base, y),
                                             "final_ffn_relative_l2": _relative(estimated, y)})
                del originals
            atomic_torch(out, state)
            original_count = sum(np.prod(shape) for shape in cfg["architecture"]["projection_shapes"].values()) * cfg["architecture"]["num_experts"]
            for rank in a.ranks:
                sizes = storage_bytes(state, rank)
                storage_rows.append({"method": method, "layer": layer, "rank": rank,
                                     **sizes, "original_routed_bytes": int(original_count * 2),
                                     "checkpoint_file_bytes": out.stat().st_size,
                                     "effective_bpw": sizes["total_bytes"] * 8 / original_count,
                                     "compression_ratio": original_count * 2 / sizes["total_bytes"],
                                     "compression_seconds": seconds,
                                     "peak_gpu_allocated_bytes": peak_gpu_bytes,
                                     "execution_device": str(device)})
            spath = a.output_dir / "residual_spectrum" / method / f"layer_{layer}.npz"
            spath.parent.mkdir(parents=True, exist_ok=True)
            temporary = spath.with_name(spath.stem + f".tmp{os.getpid()}.npz")
            np.savez_compressed(temporary, **spectrum)
            os.replace(temporary, spath)
            metrics_dir = a.output_dir / "metrics" / method / f"layer_{layer}"
            parts = {"base.csv": base_rows, "compression.csv": rows,
                     "ffn.csv": ffn_rows, "storage.csv": storage_rows}
            metric_paths = []
            for filename, records in parts.items():
                path = metrics_dir / filename
                selected_records = [r for r in records if r["method"] == method and
                                    int(r["layer"]) == layer]
                if selected_records:
                    save_csv(path, selected_records)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("")
                metric_paths.append(path)
            mark_complete(marker, method_cfg, [out, spath, *metric_paths])
            _rebuild_compression_summaries(a, cfg)
            report(a, cfg)
            del state, info, cal, held, spectrum
            gc.collect()
    _rebuild_compression_summaries(a, cfg)
    report(a, cfg)


def _rank_extension_root(a):
    return a.output_dir / "rank_extensions"


def _rank_extension_config(cfg, ranks):
    return {"format": f"{FORMAT}-rank-extension-v1",
            "base_config_digest": digest(cfg), "source_max_rank": max(cfg["ranks"]),
            "additional_ranks": ranks}


def _rebuild_rank_extension_summaries(a, cfg, extension):
    root = _rank_extension_root(a)
    for filename, summary_name in (("compression.csv", "compression_summary.csv"),
                                   ("ffn.csv", "expert_ffn_summary.csv"),
                                   ("storage.csv", "storage_summary.csv")):
        rows = []
        for method in cfg["methods"]:
            for layer in cfg["layers"]:
                marker = root / "metrics" / method / f"layer_{layer}.complete.json"
                if is_complete(marker, extension):
                    rows.extend(read_csv(root / "metrics" / method /
                                         f"layer_{layer}" / filename))
        save_csv(root / summary_name, rows)


def _evaluate_rank_extensions(a, cfg, ranks):
    root = _rank_extension_root(a)
    summary_path = root / "eval_summary.csv"
    rows = {(row["method"], int(row["rank"])): row
            for row in read_csv(summary_path)}
    original_tag = a.eval_tag
    a.eval_tag = "rank_extensions"
    try:
        for method in cfg["methods"]:
            for rank in ranks:
                payload = _eval_one(a, cfg, method, rank)
                summary = payload["task_summary"]
                row = {"method": method, "rank": rank,
                       "average_accuracy": summary["avg"],
                       "average_acc_norm": summary["avg_norm"],
                       "evaluation_seconds": payload["evaluation_seconds"],
                       **payload["storage"]}
                for task, acc, norm in summary["tasks"]:
                    row[f"{task}_acc"] = acc
                    row[f"{task}_acc_norm"] = norm
                rows[(method, rank)] = row
                save_csv(summary_path, [rows[key] for key in sorted(rows)])
    finally:
        a.eval_tag = original_tag


def extend_ranks(a, model, cfg, methods, layers, ranks):
    """Measure lower ranks by slicing existing BF16 factors; never fit an SVD."""
    root = _rank_extension_root(a)
    extension = _rank_extension_config(cfg, ranks)
    root.mkdir(parents=True, exist_ok=True)
    check_manifest(root / "manifest.json", extension, a.resume)
    for method in methods:
        method_cfg = method_config(cfg, a, method)
        for layer in tqdm(layers, desc=f"[extend-ranks] {method}", unit="layer"):
            metrics_dir = root / "metrics" / method / f"layer_{layer}"
            marker = metrics_dir.with_suffix(".complete.json")
            if a.resume and is_complete(marker, extension):
                continue
            checkpoint = a.output_dir / "checkpoints" / method / f"layer_{layer}.pt"
            if not is_complete(checkpoint.with_suffix(".complete.json"), method_cfg):
                raise FileNotFoundError(f"source checkpoint is incomplete or settings differ: {checkpoint}")
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if (state["config_digest"] != digest(cfg) or
                    state["method_digest"] != digest(method_cfg) or
                    any(rank > state["max_rank"] for rank in ranks)):
                raise ValueError(f"source checkpoint fingerprint/rank differs: {checkpoint}")
            spectrum_path = a.output_dir / "residual_spectrum" / method / f"layer_{layer}.npz"
            if not spectrum_path.is_file():
                raise FileNotFoundError(f"source residual spectrum is missing: {spectrum_path}")
            info = torch.load(a.output_dir / "cache" / "global_calibration" /
                              f"layer_{layer}.pt", map_location="cpu", weights_only=False)
            cal = torch.load(a.output_dir / "cache" / "global_calibration" / "covariance" /
                             f"calibration_layer_{layer}.pt", map_location="cpu", weights_only=False)
            held = torch.load(a.output_dir / "cache" / "global_calibration" / "covariance" /
                              f"heldout_layer_{layer}.pt", map_location="cpu", weights_only=False)
            if not {"calibration", "heldout"}.issubset(info.get("samples", {})):
                raise ValueError(f"expert FFN samples are missing for layer {layer}")
            transform = (torch.load(a.output_dir / "alignment" / method /
                                    f"layer_{layer}.pt", map_location="cpu", weights_only=False)
                         if method == "permutation" else None)
            existing = {(row["projection"], int(row["expert"])): row for row in
                        read_csv(a.output_dir / "metrics" / method / f"layer_{layer}" /
                                 "compression.csv") if int(row["rank"]) == state["max_rank"]}
            rows, ffn_rows, storage_rows = [], [], []
            block = model.model.layers[layer].mlp
            started = time.perf_counter()
            with np.load(spectrum_path) as spectra, torch.inference_mode():
                for expert in tqdm(range(len(block.experts)), desc=f"[extend] layer {layer} {method}",
                                   leave=False):
                    original = {key: materialize_expert_weight(block, layer, expert, key,
                        {"model_path": str(cfg["model_path"])}, torch.device("cpu")).float()
                        for key in PROJECTIONS}
                    for key in PROJECTIONS:
                        part = state["experts"][expert][key]
                        group = part["group"]
                        if part["singleton"]:
                            energy, source_ratio = None, 0.0
                        else:
                            spectrum_key = f"{key}_{expert}"
                            if spectrum_key not in spectra:
                                raise KeyError(f"missing {spectrum_key} in {spectrum_path}")
                            energy = torch.from_numpy(spectra[spectrum_key]).float().square()
                            source_ratio = float(existing[(key, expert)]["residual_norm_ratio"])
                        for rank in ranks:
                            estimated = reconstruct_projection(state, key, expert, rank)
                            if not part["singleton"]:
                                estimated = _original_neuron_coordinates(
                                    estimated, key, method, transform, expert)
                            if energy is None:
                                retention, truncation = 1.0, 0.0
                            else:
                                retention = float(energy[:rank].sum() /
                                                  energy.sum().clamp_min(1e-30))
                                truncation = float(torch.sqrt(energy[rank:].sum()) /
                                    torch.linalg.vector_norm(original[key]).clamp_min(1e-30))
                            weight_error = _relative(estimated, original[key])
                            calibration_error = _output_error(original[key], estimated,
                                cal["experts"][expert][key]["covariance"])
                            heldout_error = _output_error(original[key], estimated,
                                held["experts"][expert][key]["covariance"])
                            rows.append({"method": method, "layer": layer, "projection": key,
                                "group": group, "group_size": len(state["groups"][group]),
                                "expert": expert, "rank": rank,
                                "source_checkpoint_rank": state["max_rank"],
                                "fp32_theoretical_status": "N/A: BF16 checkpoint slice",
                                "residual_norm_ratio": source_ratio,
                                "energy_retention": retention,
                                "svd_truncation_relative_original": truncation,
                                "final_weight_relative_l2": weight_error,
                                "final_weight_relative_l2_bf16": weight_error,
                                "final_calibration_l2": calibration_error,
                                "final_calibration_l2_bf16": calibration_error,
                                "final_heldout_l2": heldout_error,
                                "final_heldout_l2_bf16": heldout_error})
                    base_state = {"bases": state["bases"], "experts": state["experts"]}
                    for split in ("calibration", "heldout"):
                        x = info["samples"][split].float()
                        target = expert_output(original, x)
                        base = compressed_expert_output(base_state, expert, 0, x)
                        base_error = _relative(base, target)
                        for rank in ranks:
                            estimate = (base if rank == 0 else
                                        compressed_expert_output(base_state, expert, rank, x))
                            ffn_rows.append({"method": method, "layer": layer,
                                "group": state["experts"][expert]["gate"]["group"],
                                "group_size": len(state["groups"][state["experts"][expert]["gate"]["group"]]),
                                "expert": expert, "split": split, "rank": rank,
                                "base_ffn_relative_l2": base_error,
                                "final_ffn_relative_l2": _relative(estimate, target)})
            original_count = int(sum(np.prod(shape) for shape in
                cfg["architecture"]["projection_shapes"].values()) *
                cfg["architecture"]["num_experts"])
            seconds = time.perf_counter() - started
            for rank in ranks:
                sizes = storage_bytes(state, rank)
                storage_rows.append({"method": method, "layer": layer, "rank": rank,
                    **sizes, "original_routed_bytes": original_count * 2,
                    "checkpoint_file_bytes": 0,
                    "source_checkpoint_file_bytes": checkpoint.stat().st_size,
                    "effective_bpw": sizes["total_bytes"] * 8 / original_count,
                    "compression_ratio": original_count * 2 / sizes["total_bytes"],
                    "compression_seconds": 0.0,
                    "extension_metrics_seconds": seconds,
                    "peak_gpu_allocated_bytes": 0, "execution_device": "cpu"})
            metrics_dir.mkdir(parents=True, exist_ok=True)
            paths = []
            for filename, records in (("compression.csv", rows), ("ffn.csv", ffn_rows),
                                      ("storage.csv", storage_rows)):
                path = metrics_dir / filename
                save_csv(path, records)
                paths.append(path)
            mark_complete(marker, extension, paths)
            del state, info, cal, held, transform
            gc.collect()
    _rebuild_rank_extension_summaries(a, cfg, extension)
    complete = all(is_complete(root / "metrics" / method /
                    f"layer_{layer}.complete.json", extension)
                   for method in cfg["methods"] for layer in cfg["layers"])
    if not complete:
        print("[extend-ranks] partial metrics saved; resume all layers before evaluation", flush=True)
    return complete


class DenseExpert(nn.Module):
    def __init__(self, weights):
        super().__init__()
        for key in PROJECTIONS:
            w = weights[key]
            module = nn.Linear(w.shape[1], w.shape[0], bias=False,
                               device=w.device, dtype=w.dtype)
            module.weight = nn.Parameter(w, requires_grad=False)
            setattr(self, key + "_proj", module)

    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


def install_dense(model, a, cfg, method, rank):
    """Native MoE router remains intact; reconstruct one layer at a time."""
    from accelerate.hooks import remove_hook_from_module
    from accelerate import cpu_offload
    for layer in tqdm(cfg["layers"], desc=f"[dense] {method} r{rank}", unit="layer"):
        checkpoint = a.output_dir / "checkpoints" / method / f"layer_{layer}.pt"
        method_cfg = method_config(cfg, a, method)
        if not is_complete(checkpoint.with_suffix(".complete.json"), method_cfg):
            raise FileNotFoundError(f"incomplete compression checkpoint: {checkpoint}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (state["config_digest"] != digest(cfg) or rank > state["max_rank"] or
                (method == "gpafull" and state.get("method_digest") != digest(method_cfg))):
            raise ValueError("checkpoint fingerprint/rank differs")
        block = model.model.layers[layer].mlp
        for i in range(len(block.experts)):
            old = block.experts[i]
            offloaded = any(p.is_meta for p in old.parameters())
            try:
                device = get_execution_device(old)
            except RuntimeError:
                device = get_execution_device(block)
            tensors = {key: reconstruct_projection(state, key, i, rank,
                       dtype=torch.bfloat16, device="cpu" if offloaded else device)
                       for key in PROJECTIONS}
            new = DenseExpert(tensors)
            if offloaded:
                new = cpu_offload(new, execution_device=device)
            remove_hook_from_module(old, recurse=True)
            block.experts[i] = new
        del state
        gc.collect()


def _eval_signature(a, cfg, method, rank):
    return {"config_digest": digest(cfg), "method": method, "rank": rank,
            "method_digest": digest(method_config(cfg, a, method)),
            "tasks": a.task, "eval_limit": a.eval_limit,
            "eval_batch_size": a.eval_batch_size, "evaluation": "dense-bf16-v1"}


def _evaluation_root(a):
    root = a.output_dir / "evaluation"
    return root / a.eval_tag if a.eval_tag else root


def _eval_one(a, cfg, method, rank):
    out = _evaluation_root(a) / method / f"rank_{rank}"
    metrics_path = out / "eval_metrics.json"
    if a.resume and metrics_path.exists():
        payload = json.loads(metrics_path.read_text())
        if payload.get("request_signature") == _eval_signature(a, cfg, method, rank):
            return payload
    model, tokenizer = load_model(a.model_path, a.gpu_memory_fraction)
    if method != "original":
        install_dense(model, a, cfg, method, rank)
    out.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = evaluate_fewshot(model, tokenizer, a.task, 0,
        eval_batch_size=a.eval_batch_size, output_path=str(out / "lm_eval.txt"),
        limit=a.eval_limit or None)
    seconds = time.perf_counter() - started
    summary = report_eval_summary(result, a.task, str(out / "lm_eval.txt"),
                                  header=f"Global expert alignment {method} r{rank}")
    routed_weights = int(sum(np.prod(shape) for shape in
        cfg["architecture"]["projection_shapes"].values()) *
        cfg["architecture"]["num_experts"] * len(cfg["layers"]))
    storage = {"original_routed_bytes": routed_weights * 2}
    if method != "original":
        storage_summary = (_rank_extension_root(a) / "storage_summary.csv"
                           if a.eval_tag == "rank_extensions" else
                           a.output_dir / "storage_summary.csv")
        counts = [r for r in read_csv(storage_summary)
                  if r["method"] == method and int(r["rank"]) == rank and
                  int(r["layer"]) in cfg["layers"]]
        if len(counts) != len(cfg["layers"]):
            raise FileNotFoundError("storage metrics missing for one or more compressed layers")
        for key in ("base_bytes", "residual_bytes", "rotation_bytes", "total_bytes"):
            storage[key] = sum(int(item[key]) for item in counts)
        storage["effective_bpw"] = storage["total_bytes"] * 8 / routed_weights
        storage["compression_ratio"] = storage["original_routed_bytes"] / storage["total_bytes"]
    payload = {"method": method, "rank": rank, "tasks": a.task,
               "config_digest": digest(cfg), "task_summary": summary,
               "request_signature": _eval_signature(a, cfg, method, rank),
               "task_results": result.get("results", {}), "storage": storage,
               "evaluation_seconds": seconds,
               "dense_evaluation": method != "original",
               "peak_gpu_allocated_bytes": [torch.cuda.max_memory_allocated(i)
                                            for i in range(torch.cuda.device_count())]}
    atomic_json(metrics_path, payload)
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def evaluate(a, cfg):
    rows = []
    jobs = [("original", 0)] + [(m, r) for m in a.methods for r in a.ranks]
    for method, rank in tqdm(jobs, desc="[eval]", unit="job"):
        payload = _eval_one(a, cfg, method, rank)
        s = payload["task_summary"]
        row = {"method": method, "rank": rank, "average_accuracy": s["avg"],
               "average_acc_norm": s["avg_norm"], "evaluation_seconds": payload["evaluation_seconds"]}
        row.update(payload["storage"])
        for task, acc, norm in s["tasks"]:
            row[f"{task}_acc"] = acc; row[f"{task}_acc_norm"] = norm
        rows.append(row)
        summary_path = (_evaluation_root(a) / "eval_summary.csv" if a.eval_tag else
                        a.output_dir / "eval_summary.csv")
        save_csv(summary_path, rows)
    if not a.eval_tag:
        report(a, cfg)


def report(a, cfg):
    def average(records, field):
        values = [float(r[field]) for r in records if r.get(field) not in (None, "", "None")]
        return sum(values) / len(values) if values else None

    valid_alignment = {(method, layer) for method in a.methods for layer in cfg["layers"]
        if is_complete(a.output_dir / "alignment" / method /
                       f"layer_{layer}.complete.json", method_config(cfg, a, method))}
    valid_compression = {(method, layer) for method in a.methods for layer in cfg["layers"]
        if is_complete(a.output_dir / "checkpoints" / method /
                       f"layer_{layer}.complete.json", method_config(cfg, a, method))}
    extension_path = _rank_extension_root(a) / "manifest.json"
    extension = json.loads(extension_path.read_text()) if extension_path.is_file() else None
    if extension is not None and extension.get("base_config_digest") != digest(cfg):
        raise ValueError("rank extension fingerprint differs from the base experiment")
    extension_ranks = extension["additional_ranks"] if extension else []
    valid_extension = {(method, layer) for method in a.methods for layer in cfg["layers"]
        if extension and is_complete(_rank_extension_root(a) / "metrics" / method /
            f"layer_{layer}.complete.json", extension)}
    def current(records, completed):
        return [r for r in records if (r["method"], int(r["layer"])) in completed]
    evaluations = {}
    evaluation_sources = [(a.output_dir / "eval_summary.csv", a.output_dir / "evaluation")]
    if extension:
        evaluation_sources.append((_rank_extension_root(a) / "eval_summary.csv",
                                   a.output_dir / "evaluation" / "rank_extensions"))
    for summary_path, eval_root in evaluation_sources:
        for row in read_csv(summary_path):
            method, rank = row["method"], int(row["rank"])
            metrics_path = eval_root / method / f"rank_{rank}" / "eval_metrics.json"
            if metrics_path.is_file() and json.loads(metrics_path.read_text()).get(
                    "request_signature") == _eval_signature(a, cfg, method, rank):
                evaluations[(method, rank)] = row
    storage = current(read_csv(a.output_dir / "storage_summary.csv"), valid_compression)
    compression = current(read_csv(a.output_dir / "compression_summary.csv"), valid_compression)
    bases = current(read_csv(a.output_dir / "base_summary.csv"), valid_compression)
    ffn = current(read_csv(a.output_dir / "expert_ffn_summary.csv"), valid_compression)
    if extension:
        root = _rank_extension_root(a)
        storage += current(read_csv(root / "storage_summary.csv"), valid_extension)
        compression += current(read_csv(root / "compression_summary.csv"), valid_extension)
        ffn += current(read_csv(root / "expert_ffn_summary.csv"), valid_extension)
    alignment = [r for r in read_csv(a.output_dir / "alignment_summary.csv")
                 if r["method"] == "original" or
                 (r["method"], int(r["layer"])) in valid_alignment]
    group_stats = read_csv(a.output_dir / "group_statistics.csv")
    compression_fields = ("residual_norm_ratio", "energy_retention",
        "svd_truncation_relative_original", "theoretical_weight_relative_l2_fp32",
        "theoretical_calibration_l2_fp32", "theoretical_heldout_l2_fp32",
        "final_weight_relative_l2_bf16", "final_calibration_l2_bf16",
        "final_heldout_l2_bf16")
    base_fields = ("base_weight_relative_l2_fp32", "base_calibration_l2_fp32",
                   "base_heldout_l2_fp32", "base_weight_relative_l2_bf16",
                   "base_calibration_l2_bf16", "base_heldout_l2_bf16")
    grouped_metrics = {}
    for record in compression:
        key = (record["method"], record["rank"], record["layer"],
               record["projection"], record["group_size"])
        grouped_metrics.setdefault(key, []).append(record)
    aggregated = []
    for (method, rank, layer, projection, group_size), subset in sorted(grouped_metrics.items()):
        item = {"method": method, "rank": rank, "layer": layer,
                "projection": projection, "group_size": group_size,
                "expert_count": len(subset)}
        for field in compression_fields:
            value = average(subset, field)
            if value is not None:
                item[f"mean_{field}"] = value
        aggregated.append(item)
    save_csv(a.output_dir / "compression_aggregate.csv", aggregated)
    rows = []
    by_group = []
    all_ranks = sorted(set(cfg["ranks"]) | set(extension_ranks))
    for method, rank in [("original", 0)] + [(m, r) for m in a.methods for r in all_ranks]:
        part = [r for r in storage if r["method"] == method and int(r["rank"]) == rank]
        metrics = [r for r in compression if r["method"] == method and int(r["rank"]) == rank]
        base_part = [r for r in bases if r["method"] == method]
        ffn_part = [r for r in ffn if r["method"] == method and int(r["rank"]) == rank]
        row = {"method": method, "rank": rank}
        if rank in extension_ranks and method != "original":
            row["rank_source"] = f"BF16 checkpoint slice from rank {extension['source_max_rank']}"
            row["fp32_theoretical_status"] = "N/A: FP32 base and factors not stored"
        if part:
            for field in ("base_bytes", "residual_bytes", "rotation_bytes", "total_bytes",
                          "original_routed_bytes"):
                row[field] = sum(int(float(r[field])) for r in part)
            row["effective_bpw"] = row["total_bytes"] * 8 / (
                row["original_routed_bytes"] / 2)
            row["compression_ratio"] = row["original_routed_bytes"] / row["total_bytes"]
            row["compression_seconds"] = sum(float(r["compression_seconds"]) for r in part)
            row["checkpoint_file_bytes"] = sum(int(r["checkpoint_file_bytes"]) for r in part)
            row["peak_gpu_allocated_bytes"] = max(int(r["peak_gpu_allocated_bytes"])
                                                   for r in part)
            row["compression_devices"] = ",".join(sorted({r["execution_device"] for r in part}))
        for scope, size in (("all", None), ("non_singleton", "non_singleton"),
                            *((f"group_size_{s}", s) for s in sorted(
                                {int(r["group_size"]) for r in metrics}))):
            def selected(records):
                return [r for r in records if size is None or
                        (int(r["group_size"]) > 1 if size == "non_singleton"
                         else int(r["group_size"]) == size)]
            scoped_metrics = selected(metrics)
            scoped_base = selected(base_part)
            scoped_ffn = selected(ffn_part)
            values = {}
            for field, records in ((*((f, scoped_metrics) for f in compression_fields),
                                    *((f, scoped_base) for f in base_fields))):
                mean = average(records, field)
                if mean is not None:
                    values[field] = mean
            for split in ("calibration", "heldout"):
                split_rows = [r for r in scoped_ffn if r["split"] == split]
                for field in ("base_ffn_relative_l2", "final_ffn_relative_l2"):
                    mean = average(split_rows, field)
                    if mean is not None:
                        values[f"{split}_{field}"] = mean
            if scope in ("all", "non_singleton"):
                row.update({f"{scope}_{field}": value for field, value in values.items()})
            elif values:
                row.update({f"{scope}_{field}": value for field, value in values.items()})
                by_group.append({"method": method, "rank": rank, "group_size": size,
                                 "expert_projection_count": len(scoped_metrics), **values})
        for projection in PROJECTIONS:
            projection_metrics = [r for r in metrics if r["projection"] == projection]
            for field in ("residual_norm_ratio", "energy_retention",
                          "final_calibration_l2_bf16", "final_heldout_l2_bf16"):
                mean = average(projection_metrics, field)
                if mean is not None:
                    row[f"{projection}_{field}"] = mean
        if method != "original":
            for stage in ("before", "after"):
                target_method = "original" if stage == "before" else method
                stage_rows = [r for r in alignment if r["method"] == target_method and
                              r["stage"] == stage and r["projection"] in PROJECTIONS]
                for field in ("cosine", "cka", "frobenius", "normalized_frobenius",
                              "distance_fixed_center", "distance_own_center",
                              "left_topk", "right_topk"):
                    mean = average([r for r in stage_rows if r["metric"] == field], "mean")
                    if mean is not None:
                        row[f"alignment_{stage}_{field}"] = mean
                        for projection in PROJECTIONS:
                            projection_mean = average([r for r in stage_rows if
                                r["metric"] == field and r["projection"] == projection], "mean")
                            if projection_mean is not None:
                                row[f"{projection}_alignment_{stage}_{field}"] = projection_mean
            times = [float(r["mean"]) for r in alignment if r["method"] == method and
                     r["metric"] == "alignment_seconds"]
            if times:
                row["alignment_seconds"] = sum(times)
                row["alignment_devices"] = ",".join(sorted({r.get("execution_device", "unknown")
                    for r in alignment if r["method"] == method and
                    r["metric"] == "alignment_seconds"}))
        if group_stats and method != "original":
            row["mean_maximum_group_size"] = average(group_stats, "maximum_group_size")
            row["mean_singleton_ratio"] = average(group_stats, "singleton_ratio")
        row.update({k: v for k, v in evaluations.get((method, rank), {}).items()
                    if k not in ("method", "rank")})
        rows.append(row)
    save_csv(a.output_dir / "summary_by_group_size.csv", by_group)
    save_csv(a.output_dir / "summary.csv", rows)
    def table(title, fields):
        result = [f"## {title}", "", "| " + " | ".join(fields) + " |",
                  "|" + "|".join("---:" for _ in fields) + "|"]
        for item in rows:
            values = []
            for field in fields:
                value = item.get(field)
                if value is None and item.get("rank_source") and "theoretical" in field:
                    values.append("N/A")
                else:
                    values.append(f"{value:.5g}" if isinstance(value, float) else
                                  str(value) if value is not None else "pending")
            result.append("| " + " | ".join(values) + " |")
        return result + [""]
    lines = ["# Global expert alignment and decomposition", "",
             f"Model: `{cfg['model_path']}`", ""]
    lines += table("Downstream and storage", ("method", "rank", "arc_easy_acc",
        "arc_easy_acc_norm", "arc_challenge_acc", "arc_challenge_acc_norm",
        "average_accuracy", "average_acc_norm", "effective_bpw", "compression_ratio"))
    lines += table("Alignment diagnostics", ("method", "rank",
        "alignment_before_cosine", "alignment_after_cosine",
        "alignment_before_cka", "alignment_after_cka",
        "alignment_before_frobenius", "alignment_after_frobenius",
        "alignment_before_distance_fixed_center", "alignment_after_distance_fixed_center",
        "alignment_before_distance_own_center", "alignment_after_distance_own_center",
        "alignment_before_left_topk", "alignment_after_left_topk",
        "alignment_before_right_topk", "alignment_after_right_topk", "alignment_seconds"))
    lines += table("Base and residual errors", ("method", "rank",
        "all_base_calibration_l2_fp32", "all_base_calibration_l2_bf16",
        "all_base_heldout_l2_fp32", "all_base_heldout_l2_bf16",
        "all_calibration_base_ffn_relative_l2", "all_residual_norm_ratio",
        "all_energy_retention", "all_svd_truncation_relative_original",
        "all_theoretical_calibration_l2_fp32", "all_final_calibration_l2_bf16",
        "all_final_heldout_l2_bf16", "all_heldout_final_ffn_relative_l2",
        "non_singleton_final_calibration_l2_bf16"))
    lines += ["## Group-size means", "",
              "| Method | Rank | Group size | Residual norm | Energy retained | "
              "Final calibration L2 (BF16) | Final held-out L2 (BF16) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for item in by_group:
        lines.append("| " + " | ".join(str(item.get(field, "pending")) for field in (
            "method", "rank", "group_size", "residual_norm_ratio", "energy_retention",
            "final_calibration_l2_bf16", "final_heldout_l2_bf16")) + " |")
    lines += ["", "Layer/projection means: `compression_aggregate.csv`; "
              "per-expert center distances: alignment NPZ and CSV files.", ""]
    lines += ["", "Dense BF16 reconstruction is used for evaluation. BPW counts the "
              "compressed base, low-rank factors, and GPA rotations, not dense evaluation weights."]
    (a.output_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    a = args_parse(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if a.mode == "extend-ranks":
        cfg_path = a.output_dir / "config.json"
        manifest_path = a.output_dir / "manifest.json"
        if not cfg_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError("existing experiment config and manifest are required")
        cfg = json.loads(cfg_path.read_text())
        if json.loads(manifest_path.read_text()) != cfg:
            raise ValueError("base experiment config and manifest differ")
        a.model_path = Path(cfg["model_path"])
        ensure_model_snapshot(a.model_path)
        spec = model_spec_from_path(a.model_path)
        if json.loads(json.dumps(spec)) != cfg["architecture"]:
            raise ValueError("model architecture differs from the base experiment")
        selected_methods = a.methods
        selected_layers = select(a.layers, spec["num_layers"])
        if (not set(selected_methods).issubset(cfg["methods"]) or
                not set(selected_layers).issubset(cfg["layers"])):
            raise ValueError("selected methods/layers are outside the base experiment")
        ranks = sorted(set(a.additional_ranks) - set(cfg["ranks"]))
        if not ranks or max(ranks) > max(cfg["ranks"]):
            raise ValueError("additional ranks must include values below the stored maximum")
        if a.task != "arc_easy,arc_challenge" or a.eval_tag:
            raise ValueError("rank extension uses the original ARC evaluation tasks")
        a.methods, a.ranks = cfg["methods"], cfg["ranks"]
        a.gpa_solver = cfg["gpa_solver"]
        a.gpa_polar_backend = cfg["gpa_polar_backend"]
        a.singular_top_k = cfg["singular_top_k"]
        extension = _rank_extension_config(cfg, ranks)
        root = _rank_extension_root(a)
        pending = any(not is_complete(root / "metrics" / method /
            f"layer_{layer}.complete.json", extension)
            for method in selected_methods for layer in selected_layers)
        model = load_staging_model(a.model_path) if pending else None
        try:
            complete = extend_ranks(a, model, cfg, selected_methods, selected_layers, ranks)
        finally:
            del model
            gc.collect()
        if complete:
            if not a.skip_eval:
                _evaluate_rank_extensions(a, cfg, ranks)
            report(a, cfg)
        return
    ensure_model_snapshot(a.model_path)
    spec = model_spec_from_path(a.model_path)
    layers = select(a.layers, spec["num_layers"])
    a.heatmap_layers = select(a.heatmap_layers, spec["num_layers"])
    a.exact_svd_check_layers = select(a.exact_svd_check_layers, spec["num_layers"])
    cfg = config(a, spec, layers)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    check_manifest(a.output_dir / "manifest.json", cfg, a.resume)
    atomic_json(a.output_dir / "config.json", cfg)
    if a.mode == "report":
        report(a, cfg); return
    model = tokenizer = None
    calibration_root = a.output_dir / "cache" / "global_calibration"
    calibration_complete = all(is_complete(calibration_root /
        f"layer_{layer}.complete.json", cfg) for layer in layers)
    if a.mode in ("calibrate", "sweep") and not calibration_complete:
        model, tokenizer = load_model(a.model_path, a.gpu_memory_fraction)
        if validate_model(model) != spec:
            raise ValueError("loaded model architecture differs from config")
        calibrate(a, model, tokenizer, cfg)
        report(a, cfg)
        if a.mode == "sweep":
            del model, tokenizer
            model = tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    elif a.mode == "calibrate":
        calibrate(a, None, None, cfg)
        report(a, cfg)
    if a.mode in ("align", "compress", "sweep"):
        model = load_staging_model(a.model_path)
        if validate_model(model) != spec:
            raise ValueError("loaded model architecture differs from config")
    if a.mode in ("align", "sweep"):
        align(a, model, cfg)
    if a.mode in ("group", "sweep"):
        grouping(a, cfg)
        report(a, cfg)
    if a.mode in ("compress", "sweep"):
        compress(a, model, cfg)
    if model is not None:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if a.mode == "eval" or (a.mode == "sweep" and not a.skip_eval):
        evaluate(a, cfg)
    else:
        report(a, cfg)


if __name__ == "__main__":
    main()
