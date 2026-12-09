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
    decompose_group, expert_output, group_experts, neuron_permutation, permute_expert,
    reconstruct_projection, similarity_metrics, storage_bytes, synchronize,
    weighted_base)
from rescode.qjl.model_adapter import model_spec_from_path, validate_model

FORMAT = "global-expert-alignment-v1"
METHODS = ("none", "permutation", "gpa256", "gpafull")


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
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


def append_csv(path, rows):
    previous = []
    if path.exists():
        with path.open(newline="") as f:
            previous = list(csv.DictReader(f))
    save_csv(path, previous + rows)


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def args_parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("calibrate", "align", "group", "compress", "eval", "report", "sweep"), required=True)
    p.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    p.add_argument("--output-dir", type=Path, default=Path("results/global_expert_alignment"))
    p.add_argument("--layers", default="all")
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--ranks", default="0,64,128,256,512")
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
    p.add_argument("--singular-top-k", type=int, default=16)
    p.add_argument("--task", default="arc_easy,arc_challenge")
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--eval-limit", type=int, default=0)
    p.add_argument("--gpu-memory-fraction", type=float, default=.94)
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
            a.eval_limit < 0 or not 0 < a.gpu_memory_fraction <= 1):
        p.error("invalid experiment settings")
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


def check_manifest(path, value, resume):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"cache fingerprint differs: {path}; choose a new output directory")
        if not resume:
            raise FileExistsError(f"experiment already exists: {path}; pass --resume")
    else:
        atomic_json(path, value)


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
    if path.exists():
        if not manifest.exists() or json.loads(manifest.read_text()) != source:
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
    def __init__(self, root, layers, n_experts, chunk, resume):
        self.root, self.layers, self.n_experts, self.chunk = root, layers, n_experts, chunk
        self.skip = {layer for layer in layers if resume and
                     (root / f"layer_{layer}.pt").exists()}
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
                              a.expert_output_chunk, a.resume)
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


def work_device(bytes_required):
    if not torch.cuda.is_available():
        return torch.device("cpu")
    free, _ = torch.cuda.mem_get_info()
    return torch.device("cuda") if free > max(bytes_required * 4, 2 * 1024**3) else torch.device("cpu")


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


def _save_analysis(a, layer, method, key, stage, weights, reference):
    out = a.output_dir / "alignment_matrices" / method / f"layer_{layer}" / key / stage
    out.mkdir(parents=True, exist_ok=True)
    metrics = similarity_metrics(weights, reference, a.singular_top_k)
    np.savez_compressed(out / "matrices.npz", **{k: v for k, v in metrics.items()
                        if isinstance(v, np.ndarray)})
    _plot_matrices(out, metrics)
    rows = []
    for metric, value in metrics.items():
        values = value[np.triu_indices(len(weights), k=1)] if isinstance(value, np.ndarray) else value
        rows.append({"layer": layer, "method": method, "projection": key,
                     "stage": stage, "metric": metric, "mean": float(np.mean(values)),
                     "std": float(np.std(values))})
    return rows


def align(a, model, cfg):
    rows = read_csv(a.output_dir / "alignment_summary.csv") if a.resume else []
    for method in a.methods:
        for layer in tqdm(cfg["layers"], desc=f"[align] {method}", unit="layer"):
            path = a.output_dir / "alignment" / method / f"layer_{layer}.pt"
            if a.resume and path.exists():
                continue
            transforms, seconds = {}, 0.0
            if method == "permutation":
                originals = [{key: w for key, w in zip(PROJECTIONS, matrices)}
                             for matrices in zip(*(read_weights(model, layer, key, cfg)
                                                   for key in PROJECTIONS))]
                synchronize("cuda" if torch.cuda.is_available() else "cpu")
                started = time.perf_counter()
                transforms["permutations"] = [torch.arange(originals[0]["gate"].shape[0])]
                for i in range(1, len(originals)):
                    transforms["permutations"].append(neuron_permutation(originals[0], originals[i]))
                synchronize("cuda" if torch.cuda.is_available() else "cpu")
                seconds = time.perf_counter() - started
            for key in tqdm(PROJECTIONS, desc=f"[align] layer {layer} {method}", leave=False):
                original = ([item[key] for item in originals] if method == "permutation"
                            else read_weights(model, layer, key, cfg))
                fixed = torch.stack(original).mean(0)
                rows.extend(_save_analysis(a, layer, method, key, "before", original, fixed))
                if method == "none":
                    aligned = original
                elif method == "permutation":
                    aligned = [w.index_select(0, p) if key != "down" else w.index_select(1, p)
                               for w, p in zip(original, transforms["permutations"])]
                else:
                    device = work_device(sum(w.numel() * 4 for w in original))
                    gpu = [w.to(device) for w in original]
                    size = 256 if method == "gpa256" else gpu[0].shape[1]
                    synchronize(device); started = time.perf_counter()
                    q, _ = block_gpa(gpu, size, solver=a.gpa_solver,
                                     polar_backend=a.gpa_polar_backend, objective="weight")
                    synchronize(device); seconds += time.perf_counter() - started
                    transforms[key] = [None if qi is None else qi.cpu() for qi in q]
                    aligned = [right_rotate(w, qi).cpu() for w, qi in zip(gpu, q)]
                    del gpu, q
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                rows.extend(_save_analysis(a, layer, method, key, "after", aligned, fixed))
                del original, aligned, fixed
            transforms.update({"format": FORMAT, "layer": layer, "method": method,
                               "seconds": seconds, "calibration_digest": digest(cfg)})
            rows.append({"layer": layer, "method": method, "projection": "all",
                         "stage": "alignment", "metric": "alignment_seconds",
                         "mean": seconds, "std": 0.0})
            atomic_torch(path, transforms)
            save_csv(a.output_dir / "alignment_summary.csv", rows)
            if method == "permutation":
                del originals
            gc.collect()
        if rows:
            save_csv(a.output_dir / "alignment_summary.csv", rows)


def grouping(a, cfg):
    output = a.output_dir / "groups.json"
    if output.exists() and a.resume:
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


def _load_groups(a, cfg):
    payload = json.loads((a.output_dir / "groups.json").read_text())
    if payload["calibration_digest"] != digest(cfg):
        raise ValueError("group cache fingerprint differs")
    return payload["layers"]


def _aligned_weights(original, key, transform, method, device):
    if method == "none":
        return original
    if method == "permutation":
        return [w.index_select(0 if key != "down" else 1,
                p.to(w.device)) for w, p in zip(original, transform["permutations"])]
    return [right_rotate(w, q.to(device) if q is not None else None)
            for w, q in zip(original, transform[key])]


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


def compress(a, model, cfg):
    groups = _load_groups(a, cfg)
    rows = read_csv(a.output_dir / "compression_summary.csv") if a.resume else []
    base_rows = read_csv(a.output_dir / "base_summary.csv") if a.resume else []
    ffn_rows = read_csv(a.output_dir / "expert_ffn_summary.csv") if a.resume else []
    storage_rows = read_csv(a.output_dir / "storage_summary.csv") if a.resume else []
    for method in a.methods:
        for layer in tqdm(cfg["layers"], desc=f"[compress] {method}", unit="layer"):
            out = a.output_dir / "checkpoints" / method / f"layer_{layer}.pt"
            if a.resume and out.exists():
                continue
            trans_path = a.output_dir / "alignment" / method / f"layer_{layer}.pt"
            if not trans_path.exists():
                raise FileNotFoundError(f"align first: {trans_path}")
            transform = torch.load(trans_path, map_location="cpu", weights_only=False)
            if transform["calibration_digest"] != digest(cfg):
                raise ValueError("alignment cache fingerprint differs")
            info = torch.load(a.output_dir / "cache" / "global_calibration" /
                              f"layer_{layer}.pt", map_location="cpu", weights_only=False)
            cal = torch.load(a.output_dir / "cache" / "global_calibration" / "covariance" /
                             f"calibration_layer_{layer}.pt", map_location="cpu", weights_only=False)
            held = torch.load(a.output_dir / "cache" / "global_calibration" / "covariance" /
                              f"heldout_layer_{layer}.pt", map_location="cpu", weights_only=False)
            layer_groups = groups[str(layer)]
            shape = cfg["architecture"]["projection_shapes"]
            max_matrix_bytes = max(int(np.prod(s)) * 4 for s in shape.values())
            device = work_device(max_matrix_bytes * 4)
            state = {"format": FORMAT, "layer": layer, "method": method,
                     "groups": layer_groups, "bases": {}, "experts": {},
                     "max_rank": max(a.ranks), "config_digest": digest(cfg)}
            spectrum = {}
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            synchronize(device); started = time.perf_counter()
            for key in tqdm(PROJECTIONS, desc=f"[compress] layer {layer} {method}", leave=False):
                original = read_weights(model, layer, key, cfg)
                aligned = _aligned_weights(original, key, transform, method, torch.device("cpu"))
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
                                          "base_calibration_l2": 0.0,
                                          "base_heldout_l2": 0.0})
                        for rank in a.ranks:
                            rows.append({"method": method, "layer": layer, "projection": key,
                                         "group": gid, "group_size": 1, "expert": i,
                                         "rank": rank, "residual_norm_ratio": 0.0,
                                         "energy_retention": 1.0,
                                         "svd_truncation_relative_original": 0.0})
                        continue
                    selected = [aligned[i].to(device) for i in group]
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
                        base_rows.append({"method": method, "layer": layer, "projection": key,
                                          "group": gid, "group_size": len(group), "expert": i,
                                          "base_weight_relative_l2": _relative(base_effective, b_orig),
                                          "base_calibration_l2": _output_error(b_orig, base_effective,
                                              cal["experts"][i][key]["covariance"]),
                                          "base_heldout_l2": _output_error(b_orig, base_effective,
                                              held["experts"][i][key]["covariance"])})
                        energy = s.square(); total = energy.sum().clamp_min(1e-30)
                        for rank in a.ranks:
                            r = min(rank, len(s))
                            truncation = float(torch.sqrt(energy[r:].sum()) /
                                               torch.linalg.vector_norm(b_orig).clamp_min(1e-30))
                            rows.append({"method": method, "layer": layer, "projection": key,
                                         "group": gid, "group_size": len(group), "expert": i,
                                         "rank": rank, "residual_norm_ratio": float(
                                             torch.linalg.vector_norm(residual) /
                                             torch.linalg.vector_norm(b_orig).clamp_min(1e-30)),
                                         "energy_retention": float(energy[:r].sum() / total),
                                         "svd_truncation_relative_original": truncation})
                    del selected, base
                del original, aligned
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            synchronize(device); seconds = time.perf_counter() - started
            state["compression_seconds"] = seconds
            peak_gpu_bytes = max((torch.cuda.max_memory_allocated(i)
                                  for i in range(torch.cuda.device_count())), default=0)
            indexed = {(r["projection"], r["expert"], r["rank"]): r for r in rows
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
                        record["final_weight_relative_l2"] = _relative(estimated, w)
                        record["final_calibration_l2"] = _output_error(
                            w, estimated, cal["experts"][i][key]["covariance"])
                        record["final_heldout_l2"] = _output_error(
                            w, estimated, held["experts"][i][key]["covariance"])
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
                                     "peak_gpu_allocated_bytes": peak_gpu_bytes})
            spath = a.output_dir / "residual_spectrum" / method / f"layer_{layer}.npz"
            spath.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(spath, **spectrum)
            save_csv(a.output_dir / "base_summary.csv", base_rows)
            save_csv(a.output_dir / "compression_summary.csv", rows)
            save_csv(a.output_dir / "expert_ffn_summary.csv", ffn_rows)
            save_csv(a.output_dir / "storage_summary.csv", storage_rows)
            del state, info, cal, held, spectrum
            gc.collect()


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
        state = torch.load(a.output_dir / "checkpoints" / method /
                           f"layer_{layer}.pt", map_location="cpu", weights_only=False)
        if state["config_digest"] != digest(cfg) or rank > state["max_rank"]:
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


def _eval_one(a, cfg, method, rank):
    out = a.output_dir / "evaluation" / method / f"rank_{rank}"
    metrics_path = out / "eval_metrics.json"
    if a.resume and metrics_path.exists():
        payload = json.loads(metrics_path.read_text())
        if payload.get("config_digest") == digest(cfg) and payload.get("tasks") == a.task:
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
    routed_weights = sum(np.prod(shape) for shape in cfg["architecture"]["projection_shapes"].values()) * cfg["architecture"]["num_experts"] * len(cfg["layers"])
    storage = {"original_routed_bytes": routed_weights * 2}
    if method != "original":
        counts = [storage_bytes(torch.load(a.output_dir / "checkpoints" / method /
                   f"layer_{layer}.pt", map_location="cpu", weights_only=False), rank)
                  for layer in cfg["layers"]]
        for key in ("base_bytes", "residual_bytes", "rotation_bytes", "total_bytes"):
            storage[key] = sum(item[key] for item in counts)
        storage["effective_bpw"] = storage["total_bytes"] * 8 / routed_weights
        storage["compression_ratio"] = storage["original_routed_bytes"] / storage["total_bytes"]
    payload = {"method": method, "rank": rank, "tasks": a.task,
               "config_digest": digest(cfg), "task_summary": summary,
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
        save_csv(a.output_dir / "eval_summary.csv", rows)
    report(a, cfg)


def report(a, cfg):
    evaluations = {(r["method"], int(r["rank"])): r
                   for r in read_csv(a.output_dir / "eval_summary.csv")}
    storage = read_csv(a.output_dir / "storage_summary.csv")
    compression = read_csv(a.output_dir / "compression_summary.csv")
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
        for field in ("residual_norm_ratio", "energy_retention",
                      "svd_truncation_relative_original", "final_weight_relative_l2",
                      "final_calibration_l2", "final_heldout_l2"):
            values = [float(r[field]) for r in subset if r.get(field) not in (None, "", "None")]
            if values:
                item[f"mean_{field}"] = sum(values) / len(values)
        aggregated.append(item)
    save_csv(a.output_dir / "compression_aggregate.csv", aggregated)
    rows = []
    for method, rank in [("original", 0)] + [(m, r) for m in a.methods for r in a.ranks]:
        part = [r for r in storage if r["method"] == method and int(r["rank"]) == rank]
        metrics = [r for r in compression if r["method"] == method and int(r["rank"]) == rank]
        row = {"method": method, "rank": rank}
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
        for subset_name, subset in (("all", metrics), ("non_singleton", [r for r in metrics
                                           if int(r["group_size"]) > 1])):
            for field in ("final_weight_relative_l2", "final_calibration_l2", "final_heldout_l2"):
                values = [float(r[field]) for r in subset if r.get(field) not in (None, "", "None")]
                if values:
                    row[f"{subset_name}_{field}"] = sum(values) / len(values)
        row.update({k: v for k, v in evaluations.get((method, rank), {}).items()
                    if k not in ("method", "rank")})
        if part or (method, rank) in evaluations:
            rows.append(row)
    save_csv(a.output_dir / "summary.csv", rows)
    lines = ["# Global expert alignment and decomposition", "",
             f"Model: `{cfg['model_path']}`", "",
             "| Method | Rank | ARC average accuracy | ARC average acc_norm | Effective BPW |",
             "|---|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['method']} | {row['rank']} | {row.get('average_accuracy', 'pending')} | "
                     f"{row.get('average_acc_norm', 'pending')} | {row.get('effective_bpw', 'original BF16')} |")
    lines += ["", "Dense BF16 reconstruction is used for evaluation. BPW counts the "
              "compressed base, low-rank factors, and GPA rotations, not dense evaluation weights."]
    (a.output_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    a = args_parse(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    ensure_model_snapshot(a.model_path)
    spec = model_spec_from_path(a.model_path)
    layers = select(a.layers, spec["num_layers"])
    cfg = config(a, spec, layers)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    check_manifest(a.output_dir / "manifest.json", cfg, a.resume)
    atomic_json(a.output_dir / "config.json", cfg)
    if a.mode == "report":
        report(a, cfg); return
    needs_model = a.mode in ("calibrate", "align", "compress", "sweep")
    model = tokenizer = None
    if needs_model:
        model, tokenizer = load_model(a.model_path, a.gpu_memory_fraction)
        if validate_model(model) != spec:
            raise ValueError("loaded model architecture differs from config")
    if a.mode in ("calibrate", "sweep"):
        calibrate(a, model, tokenizer, cfg)
    if a.mode in ("align", "sweep"):
        align(a, model, cfg)
    if a.mode in ("group", "sweep"):
        grouping(a, cfg)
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
