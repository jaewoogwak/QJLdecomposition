#!/usr/bin/env python3
"""Calibrate, compress, evaluate, and report activation-aware QJL bundles."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import pickle
import zipfile
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from tqdm import tqdm
import torch.nn as nn
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

from diagnose_codebook_base import atomic_json, select
from rescode.evaluation import evaluate_fewshot
from rescode.merging.eval_summary import report_eval_summary
from rescode.qjl.activation_bundle_model import (CASES, FORMAT, CASE_E_SCALE_CONVENTION,
                                                 analyze_offline_spectra, checkpoint_sizes,
                                                 compress_layer, load_checkpoint, loco_rotation_path)
from rescode.qjl import activation_loco as loco
from rescode.qjl.activation_residency import LayerResidency
from rescode.qjl.loco.support import _oom
from rescode.qjl.activation_bundle_model import KEYS, make_groups
from rescode.qjl.activation_alignment import rotate_rows, similarity_metrics
from rescode.qjl.activation_butterfly import apply_butterfly_batch, fit_joint_butterfly
from rescode.qjl.codebook_model import bank_for
from rescode.qjl.core import pack_signs
from rescode.qjl.exponent_model import PROJECTIONS
from rescode.qjl.base_bundle_analysis import StreamingRoutedMoments
from rescode.qjl.activation_calibration import (FORMAT as CALIBRATION_FORMAT,
                                                LOCO_PROBE_LIMIT, ReferenceLayerMoments, collect_layerwise,
                                                covariance_complete, token_batches)
from rescode.qjl.model_adapter import (model_spec_from_path, validate_model,
                                      manifest_architecture)
from run_base_bundling import (DEFAULT_MODEL_PATH, ensure_model_snapshot, load_model, original_storage,
                               save_csv, save_spectra, save_torch)

DEFAULT_TASKS = "arc_easy,arc_challenge,hellaswag,winogrande"
ALL_TASKS = "winogrande,arc_easy,arc_challenge,boolq,hellaswag,mmlu,openbookqa,rte"
LOCO_EXECUTION_LABELS = ("execution_device", "loco_layer_residency_requested", "loco_layer_residency_used",
                         "loco_solver_execution_device", "loco_solver_memory_mode_requested",
                         "loco_solver_memory_mode_used")


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("calibrate", "compress", "eval", "sweep", "report", "alignment-study", "alignment-compare"), required=True)
    p.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--checkpoint-dir", type=Path)
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--calibration-jsonl", type=Path)
    p.add_argument("--heldout-jsonl", type=Path)
    p.add_argument("--calibration-size", type=int, default=512)
    p.add_argument("--heldout-size", type=int, default=128)
    p.add_argument("--calibration-batch-size", type=int, default=8)
    p.add_argument("--calibration-backend", choices=("reference", "layerwise"), default="layerwise")
    p.add_argument("--calibration-device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--loco-layer-residency", choices=("auto", "cpu", "gpu"), default="auto")
    p.add_argument("--loco-memory-mode", choices=("auto", "resident", "staged"), default="auto")
    p.add_argument("--loco-expert-chunk-size", type=int, default=4)
    p.add_argument("--hidden-cache", choices=("auto", "gpu", "cpu", "disk"), default="auto")
    p.add_argument("--length-bucketing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--layers", default="all")
    p.add_argument("--case", choices=("original",) + CASES)
    p.add_argument("--cases", default="A,B,C,D,E")
    p.add_argument("--group-size", type=int, default=2)
    p.add_argument("--pairing", choices=("random", "similarity"), default="similarity")
    p.add_argument("--qjl-d-factor", type=float, default=2.)
    p.add_argument("--rank", type=int, help="single compression rank or evaluation rank")
    p.add_argument("--ranks", help="comma-separated compression ranks; default 32,64,128,256,352")
    p.add_argument("--projection-seed", type=int, default=0)
    p.add_argument("--pairing-seed", type=int, default=0)
    p.add_argument("--bundle-seed", type=int, default=0)
    p.add_argument("--ridge", type=float, default=1e-4)
    p.add_argument("--svd-method", choices=("exact", "randomized"), default="exact")
    p.add_argument("--svd-oversample", type=int, default=16)
    p.add_argument("--svd-niter", type=int, default=2)
    p.add_argument("--svd-seed", type=int, default=0)
    p.add_argument("--alignment", nargs="?", const="true", default="false",
                   type=str.lower, choices=("true", "false", "butterfly", "loco"))
    p.add_argument("--rotation-rank", type=int, default=loco.OPTIONS["rotation_rank"])
    for name in ("outer_iters", "inner_steps", "lr", "tol", "init", "centroid_init", "seed", "factor_dtype"):
        p.add_argument("--loco-" + name.replace("_", "-"), type=type(loco.OPTIONS[name]), default=loco.OPTIONS[name])
    p.add_argument("--loco-cache-dir", type=Path)
    p.add_argument("--loco-baseline-dir", type=Path,
                   help="Compare reports against an otherwise identical rotation-rank-zero Case E run")
    p.add_argument("--alignment_block_size", "--alignment-block-size", type=int, default=128)
    p.add_argument("--offline-gpa", nargs="?", const="true", default="false",
                   type=str.lower, choices=("true", "false"),
                   help="use GPA for Case E sketch fitting only; store original-space residuals")
    p.add_argument("--gpa-solver", choices=("legacy", "qr-reduced", "qr-hybrid", "auto"), default="legacy")
    p.add_argument("--gpa-objective", choices=("weight", "activation-simple"), default="weight")
    p.add_argument("--gpa-svd-driver", choices=("auto", "gesvdj", "gesvd"), default="gesvdj")
    p.add_argument("--gpa-polar-backend", choices=("svd", "qdwh"), default="svd")
    p.add_argument("--gpa-cache-dir", type=Path)
    p.add_argument("--gpa-only", action="store_true",
                   help="fit and cache FP32 GPA rotations without compression or evaluation")
    p.add_argument("--spectrum-analysis", choices=("none", "sampled", "full"))
    p.add_argument("--spectrum-layers", default="0,12,23")
    p.add_argument("--butterfly_depth", "--butterfly-depth", type=int, default=1)
    p.add_argument("--butterfly_steps", "--butterfly-steps", type=int, default=700)
    p.add_argument("--butterfly_lr", "--butterfly-lr", type=float, default=.01)
    p.add_argument("--butterfly-patience", type=int, default=50)
    p.add_argument("--butterfly-improvement-tol", type=float, default=1e-5)
    p.add_argument("--butterfly-early-stopping", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--butterfly-optimizer", choices=("adam", "coordinate"), default="adam")
    p.add_argument("--butterfly-max-sweeps", type=int, default=50)
    p.add_argument("--butterfly-sweep-tol", type=float, default=1e-5)
    p.add_argument("--study-lrs", default="0.001,0.01,0.05")
    p.add_argument("--study-depths", default="1,2")
    p.add_argument("--study-methods", default="adam",
                   help="comma-separated legacy-adam,adam,coordinate")
    p.add_argument("--refine-sweeps", type=int, default=1)
    p.add_argument("--refine-block", type=int, default=32)
    p.add_argument("--refine-all-bits", action="store_true")
    p.add_argument("--row-chunk", type=int, default=64)
    p.add_argument("--refine-row-chunk", type=int, default=256,
                   help="0 processes all rows together")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--diagnostics", choices=("full", "minimal"), default="full")
    p.add_argument("--backend", choices=("triton", "reference"), default="triton")
    p.add_argument("--task", default=DEFAULT_TASKS)
    p.add_argument("--eval-limit", type=int, default=0)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--gpu-memory-fraction", type=float, default=.94)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    args = p.parse_args(argv)
    if not 0 < args.gpu_memory_fraction <= 1 or args.loco_expert_chunk_size < 1:
        p.error("GPU memory fraction must be in (0, 1] and the LoCO expert chunk size must be positive")
    args.alignment = {"false": False, "true": True,
                      "butterfly": "butterfly", "loco": "loco"}[args.alignment]
    args.offline_gpa = args.offline_gpa == "true"
    if args.gpa_objective == "activation-simple" and (
            args.alignment is not True or args.gpa_solver != "legacy" or
            args.gpa_polar_backend != "svd"):
        p.error("--gpa-objective activation-simple requires --alignment True, "
                "--gpa-solver legacy and --gpa-polar-backend svd")
    args.spectrum_layers_explicit = any(flag.split("=", 1)[0] == "--spectrum-layers"
                                       for flag in (argv if argv is not None else sys.argv[1:]))
    if args.gpa_only and args.mode != "compress":
        p.error("--gpa-only requires --mode compress")
    if args.gpa_only and (args.alignment is not True or args.gpa_cache_dir is None):
        p.error("--gpa-only requires --alignment True and --gpa-cache-dir")
    try:
        args.spectrum_layers = sorted(set(int(x) for x in args.spectrum_layers.split(",") if x))
    except ValueError:
        p.error("--spectrum-layers requires comma-separated integer layer indices")
    if args.spectrum_analysis is None:
        args.spectrum_analysis = "full" if args.offline_gpa else ("full" if args.diagnostics == "full" else "none")
    if args.offline_gpa and args.alignment is not True:
        p.error("--offline-gpa True requires --alignment True")
    if args.mode in ("alignment-study", "alignment-compare"):
        args.alignment = "butterfly"
        try:
            args.study_lrs = [float(value) for value in args.study_lrs.split(",")]
            args.study_depths = [int(value) for value in args.study_depths.split(",")]
        except ValueError:
            p.error("--study-lrs and --study-depths require comma-separated numbers")
        if (not args.study_lrs or not args.study_depths or
                any(value <= 0 for value in args.study_lrs) or
                any(value not in (1, 2) for value in args.study_depths) or
                len(set(args.study_lrs)) != len(args.study_lrs) or
                len(set(args.study_depths)) != len(args.study_depths)):
            p.error("study learning rates must be positive and depths must be distinct 1,2")
        args.study_methods = [value.strip() for value in args.study_methods.split(",") if value.strip()]
        if (not args.study_methods or len(set(args.study_methods)) != len(args.study_methods) or
                any(value not in ("legacy-adam", "adam", "coordinate")
                    for value in args.study_methods)):
            p.error("--study-methods must list distinct legacy-adam,adam,coordinate values")
    args.cases = [x.strip() for x in args.cases.split(",") if x.strip()]
    if (args.offline_gpa and args.mode in ("compress", "sweep") and
            args.cases != ["E"] and not args.gpa_only):
        p.error("--offline-gpa True requires --cases E")
    if len(set(args.cases)) != len(args.cases) or any(x not in ("original",) + CASES for x in args.cases):
        p.error("--cases must list distinct original,A,B,C,D,E values")
    if args.alignment:
        if args.alignment is True and args.alignment_block_size < 1:
            p.error("GPA block size must be positive")
        if args.alignment == "butterfly" and (args.butterfly_depth not in (1, 2) or
                args.butterfly_steps < 1 or args.butterfly_lr <= 0 or
                args.butterfly_patience < 1 or args.butterfly_improvement_tol < 0 or
                args.butterfly_max_sweeps < 1 or args.butterfly_sweep_tol < 0):
            p.error("butterfly requires depth 1 or 2, positive steps and learning rate")
        if (args.mode in ("compress", "sweep") and not args.gpa_only and
                [c for c in args.cases if c != "original"] != ["E"]):
            p.error("alignment is implemented for Case E; pass --cases E")
        if args.mode == "eval" and args.case not in ("E", "original"):
            p.error("alignment evaluation supports Case E only")
    if args.mode == "eval" and args.case is None:
        p.error("--case is required for eval")
    if (args.calibration_jsonl is None) != (args.heldout_jsonl is None):
        p.error("provide both --calibration-jsonl and --heldout-jsonl, or neither")
    args.explicit_rank = args.rank is not None
    try:
        args.ranks = ([int(x) for x in args.ranks.split(",")] if args.ranks else
                      [args.rank] if args.rank is not None else [32, 64, 128, 256, 352])
    except ValueError:
        p.error("--ranks must be comma-separated integers")
    args.ranks = sorted(set(args.ranks))
    if args.rank is None:
        args.rank = max(args.ranks)
    if (args.group_size < 2 or args.qjl_d_factor <= 0 or
            any(rank < 0 for rank in args.ranks) or args.rank < 0 or args.ridge <= 0 or
            args.row_chunk < 1 or args.refine_row_chunk < 0 or args.refine_block < 1 or
            args.svd_oversample < 0 or args.svd_niter < 0 or args.calibration_batch_size < 1 or
            args.refine_sweeps < 0 or args.calibration_size < 1 or args.heldout_size < 1 or
            args.eval_batch_size < 1 or args.eval_limit < 0):
        p.error("invalid dimension, group, rank, calibration, refinement, or evaluation option")
    model_name = args.model_path.expanduser().name
    model_root = (Path("results/olmoe") / model_name if
                  model_name in ("OLMoE-1B-7B-0125", "OLMoE-1B-7B-0125-Instruct") else None)
    args.output_dir = (args.output_dir or
                       (model_root / "activation_bundle" if model_root else
                        Path("results/activation_bundle/d2n_k2"))).resolve()
    args.checkpoint_dir = (args.checkpoint_dir or args.output_dir / "checkpoint").resolve()
    args.cache_dir = (args.cache_dir or
                      (model_root / "shared_cache" if model_root else
                       Path("results/activation_bundle/shared_cache"))).resolve()
    args.gpa_cache_dir = args.gpa_cache_dir.resolve() if args.gpa_cache_dir else None
    args.loco_cache_dir = (args.loco_cache_dir or args.cache_dir / "loco_rotations").resolve()
    if args.loco_baseline_dir is not None:
        args.loco_baseline_dir = args.loco_baseline_dir.resolve()
    explicit = {argument.split("=", 1)[0] for argument in (argv if argv is not None else sys.argv[1:])}
    manifest = args.checkpoint_dir / "manifest.json"
    if args.mode in ("eval", "report") and manifest.is_file():
        stored = json.loads(manifest.read_text())
        if stored.get("alignment") == "loco" and "--alignment" not in explicit:
            args.alignment = "loco"
        if args.alignment == "loco":
            options = stored.get("loco", {"rotation_rank": 0})
            for name, value in options.items():
                flag = _loco_flag(name)
                if name in loco.OPTIONS and flag not in explicit:
                    setattr(args, _loco_attr(name), value)
            if "--model-path" not in explicit and "model_path" in stored:
                args.model_path = Path(stored["model_path"])
            if "--group-size" not in explicit:
                args.group_size = stored["group_size"]
    if args.alignment == "loco":
        try:
            loco.settings(_loco_options(args))
        except (ValueError, TypeError) as error:
            p.error(str(error))
        if args.mode == "eval" and args.case != "E":
            p.error("LoCO evaluation requires --case E")
    elif any(_loco_flag(name) in explicit for name in loco.OPTIONS) or "--loco-cache-dir" in explicit:
        p.error("LoCO options require --alignment loco")
    return args


def _loco_flag(name):
    return "--" + _loco_attr(name).replace("_", "-")


def _loco_attr(name):
    return name if name == "rotation_rank" else f"loco_{name}"


def _loco_options(args):
    return {name: getattr(args, _loco_attr(name)) for name in loco.OPTIONS}


def _checkpoint_alignment(args):
    return False if args.alignment == "loco" and args.rotation_rank == 0 else args.alignment


def _loco_flags_match(config, args):
    saved = config["loco"]
    return saved == loco.identity(_loco_options(args), saved["gpu_memory_fraction"])


def _texts(path, limit):
    texts = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                text = item["text"]
                if not isinstance(text, str) or not text:
                    raise ValueError("JSONL records need a nonempty text field")
                texts.append(text)
            if len(texts) == limit:
                break
    if len(texts) != limit:
        raise ValueError(f"{path}: expected {limit} records, found {len(texts)}")
    return texts


def prepare_default_texts(args):
    """Create disjoint, deterministic WikiText-103 JSONL inputs on demand."""
    if args.calibration_jsonl is not None:
        return
    from datasets import load_dataset
    target = args.output_dir / "data"
    target.mkdir(parents=True, exist_ok=True)
    paths = {"calibration": target / "wikitext103_calibration.jsonl",
             "heldout": target / "wikitext103_heldout.jsonl"}
    for label, split, count in (("calibration", "train", args.calibration_size),
                                ("heldout", "validation", args.heldout_size)):
        path = paths[label]
        if path.exists():
            try:
                if len(_texts(path, count)) == count:
                    continue
            except ValueError:
                pass
        temporary = path.with_suffix(".jsonl.tmp")
        selected = 0
        with temporary.open("w") as handle:
            for record in load_dataset("wikitext", "wikitext-103-raw-v1",
                                       split=split, streaming=True):
                text = record["text"].strip()
                if len(text.split()) < 8 or text.startswith("= "):
                    continue
                handle.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
                selected += 1
                if selected == count:
                    break
        if selected != count:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"WikiText-103 {split} has only {selected} usable records")
        os.replace(temporary, path)
    args.calibration_jsonl = paths["calibration"]
    args.heldout_jsonl = paths["heldout"]
    atomic_json(target / "source.json", {"dataset": "wikitext-103-raw-v1",
                                         "calibration_split": "train",
                                         "heldout_split": "validation",
                                         "calibration_size": args.calibration_size,
                                         "heldout_size": args.heldout_size})


def _sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model_identity(path: Path):
    """Identify the local model revision without hashing tens of GB of weights."""
    identity = {name: (_sha256(path / name) if (path / name).is_file() else None)
                for name in ("config.json", "model.safetensors.index.json")}
    metadata = path / ".cache/huggingface/download"
    config_metadata = metadata / "config.json.metadata"
    identity["hub_revision"] = (config_metadata.read_text().splitlines()[0]
                                if config_metadata.is_file() else None)
    identity["weight_shards"] = [
        {"name": shard.name, "bytes": shard.stat().st_size,
         "etag": ((metadata / (shard.name + ".metadata")).read_text().splitlines()[1]
                  if (metadata / (shard.name + ".metadata")).is_file() else None)}
        for shard in sorted(path.glob("*.safetensors"))]
    return identity


def _architecture(args):
    return manifest_architecture(getattr(args, "model_spec", {"model_type": "qwen2_moe"}))


def _cache_source(args, layers):
    return {"format": CALIBRATION_FORMAT,
            "model_path": str(args.model_path.resolve()),
            "model_identity": _model_identity(args.model_path),
            **_architecture(args),
            "layers": layers, "calibration_size": args.calibration_size,
            "heldout_size": args.heldout_size, "max_length": args.max_length,
            "calibration_batch_size": args.calibration_batch_size,
            "length_bucketing": args.length_bucketing,
            "calibration_jsonl": (str(args.calibration_jsonl.resolve())
                                  if args.calibration_jsonl else None),
            "heldout_jsonl": (str(args.heldout_jsonl.resolve())
                              if args.heldout_jsonl else None),
            "calibration_sha256": (_sha256(args.calibration_jsonl)
                                   if args.calibration_jsonl else None),
            "heldout_sha256": (_sha256(args.heldout_jsonl)
                               if args.heldout_jsonl else None)}


def cache_complete(args, layers):
    """Validate cache identity before trusting any covariance shard."""
    manifest = args.cache_dir / "calibration_manifest.json"
    shards = [args.cache_dir / f"{split}_layer_{layer}.pt"
              for split in ("calibration", "heldout") for layer in layers]
    if not manifest.is_file():
        if any(path.exists() for path in shards):
            raise ValueError("unmanifested covariance cache; use another CACHE_DIR")
        return False
    old = json.loads(manifest.read_text())
    wanted = _cache_source(args, layers)
    keys = ["model_path", "calibration_size", "heldout_size", "max_length"]
    if old.get("format") == CALIBRATION_FORMAT:
        keys += ["calibration_batch_size", "length_bucketing"]
    for key in keys:
        if old.get(key) != wanted[key]:
            raise ValueError(f"covariance cache {key} differs; use another CACHE_DIR")
    if not set(layers).issubset(old.get("layers", [])):
        raise ValueError("covariance cache does not cover requested layers")
    if old.get("format") == CALIBRATION_FORMAT:
        if old.get("model_identity") != wanted["model_identity"]:
            raise ValueError("model revision differs from covariance cache")
        if old.get("architecture") != wanted.get("architecture"):
            raise ValueError("model architecture differs from covariance cache")
    elif old.get("format") is not None:
        raise ValueError(f"unknown covariance cache format: {old['format']}")
    # Version-1 manifests lack a revision hash, but their source path and
    # dataset fingerprints remain valid and their layer payloads are readable.
    for split in ("calibration", "heldout"):
        source = getattr(args, f"{split}_jsonl", None)
        if source is None and old.get(f"{split}_jsonl"):
            source = Path(old[f"{split}_jsonl"])
        if source is None or not source.is_file():
            raise ValueError(f"{split} dataset cannot be verified from covariance cache")
        fingerprint = _sha256(source)
        if old.get(f"{split}_sha256") != fingerprint:
            raise ValueError(f"{split} dataset differs from covariance cache")
    spec = getattr(args, "model_spec", None)
    if not spec or "hidden_size" not in spec:
        return all(path.is_file() for path in shards)
    dimensions = [(spec["hidden_size"], spec["intermediate_size"])] * spec["num_experts"]
    return all(covariance_complete(path, dimensions) for path in shards)


def _loco_probe_path(args, layer):
    return args.cache_dir / "loco_heldout_probes_v1" / f"layer_{layer}.pt"


def _loco_probe_identity(args):
    manifest = args.cache_dir / "calibration_manifest.json"
    return {"source": _sha256(manifest), "per_expert_limit": LOCO_PROBE_LIMIT,
            "sampling": "first-valid-native-routed-gate-inputs-v1"}


def _load_loco_probes(args, layer):
    record = torch.load(_loco_probe_path(args, layer), map_location="cpu", weights_only=True, mmap=True)
    if record["layer"] != layer or record["identity"] != _loco_probe_identity(args):
        raise ValueError(f"LoCO held-out probe fingerprint differs in layer {layer}")
    spec = getattr(args, "model_spec", None)
    if spec is not None:
        shard = torch.load(args.cache_dir / f"heldout_layer_{layer}.pt", map_location="cpu",
                           mmap=True, weights_only=True)
        expected = {i: min(parts["gate"]["count"], LOCO_PROBE_LIMIT)
                    for i, parts in shard["experts"].items() if parts.get("gate", {}).get("count")}
        if set(expected) != set(record["probes"]) or any(
                x.shape != (expected[i], spec["hidden_size"]) for i, x in record["probes"].items()):
            raise ValueError(f"LoCO held-out probes differ from covariance routing in layer {layer}")
    if any(x.ndim != 2 or x.dtype != torch.bfloat16 or not 0 < len(x) <= LOCO_PROBE_LIMIT
           for x in record["probes"].values()):
        raise ValueError(f"invalid LoCO held-out FFN samples in layer {layer}")
    return record["probes"]


def _pending_loco_probes(args, layers):
    if getattr(args, "alignment", False) != "loco":
        return {}
    pending = {}
    for layer in layers:
        try:
            _load_loco_probes(args, layer)
        except (OSError, ValueError, KeyError, RuntimeError, EOFError, pickle.UnpicklingError):
            pending[layer] = _loco_probe_path(args, layer)
    return pending


def _restore_calibration_paths(args):
    manifest = args.cache_dir / "calibration_manifest.json"
    if args.calibration_jsonl is None and manifest.is_file():
        source = json.loads(manifest.read_text())
        args.calibration_jsonl = Path(source["calibration_jsonl"])
        args.heldout_jsonl = Path(source["heldout_jsonl"])


def calibrate(args, model, tokenizer, layers, *, probe_layers=None):
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    calibration = _texts(args.calibration_jsonl, args.calibration_size)
    heldout = _texts(args.heldout_jsonl, args.heldout_size)
    fingerprints = [{hashlib.sha256(s.encode()).digest() for s in group}
                    for group in (calibration, heldout)]
    if fingerprints[0] & fingerprints[1]:
        raise ValueError("calibration and held-out text overlap")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    source = _cache_source(args, layers)
    source_path = args.cache_dir / "calibration_manifest.json"
    already_complete = cache_complete(args, layers)
    probe_paths = _pending_loco_probes(args, layers if probe_layers is None else probe_layers)
    if already_complete and args.resume and not probe_paths:
        print("[calibrate] compatible covariance cache reused", flush=True)
        return
    if not source_path.exists():
        atomic_json(source_path, source)
    elif json.loads(source_path.read_text()).get("format") is None:
        # Adopt a compatible version-1 cache. Its covariance payload remains
        # unchanged; the new manifest adds the model revision hash.
        atomic_json(source_path, source)
    probe_identity = _loco_probe_identity(args) if probe_paths else None
    probes_only = already_complete and args.resume and bool(probe_paths)
    started = time.perf_counter()
    policy = getattr(args, "calibration_device", "auto")
    device = _execution_device_option(policy)
    # A direct caller may supply an existing device-mapped model. CLI callers
    # use a CPU model and explicitly select the layer execution device.
    layer_device = device if getattr(args, "staged_calibration", False) else None
    if args.calibration_backend == "layerwise" or probes_only or layer_device is not None:
        texts = {"heldout": heldout} if probes_only else {"calibration": calibration, "heldout": heldout}
        batches = {split: token_batches(tokenizer, items, args.calibration_batch_size,
                                        args.max_length, args.length_bucketing)
                   for split, items in texts.items()}
        profiles, storage = collect_layerwise(model.model, batches, sorted(probe_paths) if probes_only else layers,
             args.cache_dir, hidden_cache=args.hidden_cache, resume=args.resume, profile=args.profile,
             probe_paths=probe_paths, probe_identity=probe_identity, layer_device=layer_device,
             collector_factory=ReferenceLayerMoments if args.calibration_backend == "reference"
             and not probes_only else None)
        profile_path = args.cache_dir / "calibration_profile.json"
        result = {"backend": args.calibration_backend, "hidden_cache": storage,
                  "wall_seconds": time.perf_counter() - started, "layers": profiles}
        if probes_only and profile_path.is_file():
            original = json.loads(profile_path.read_text())
            result = {**original, "probe_replay": result}
        result.update(cpu_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                      cache_bytes=sum(p.stat().st_size for p in args.cache_dir.rglob("*") if p.is_file()))
        atomic_json(profile_path, result)
        return
    reference_profile = []
    for split, texts in (("calibration", calibration), ("heldout", heldout)):
        paths = [args.cache_dir / f"{split}_layer_{layer}.pt" for layer in layers]
        if args.resume and all(path.exists() for path in paths) and not (split == "heldout" and probe_paths):
            print(f"[calibrate] {split}: resumed", flush=True)
            continue
        collector = StreamingRoutedMoments(model, layers,
            probe_limit=LOCO_PROBE_LIMIT if split == "heldout" and probe_paths else 0, profile=args.profile)
        forward_seconds = 0.
        batches = token_batches(tokenizer, texts, args.calibration_batch_size,
                                args.max_length, args.length_bucketing)
        try:
            with torch.no_grad():
                for batch in tqdm(batches, desc=f"[calibrate] {split}",
                                  unit="batch", dynamic_ncols=True,
                                  disable=not sys.stderr.isatty()):
                    collector.begin_batch(batch["attention_mask"])
                    device = next(model.parameters()).device
                    if args.profile and device.type == "cuda":
                        torch.cuda.synchronize(device)
                    started = time.perf_counter()
                    # Routed hooks live in the backbone. Avoid constructing
                    # the unused full-vocabulary LM logits during calibration.
                    model.model(input_ids=batch["input_ids"].to(device),
                                attention_mask=batch["attention_mask"].to(device), use_cache=False)
                    if args.profile and device.type == "cuda":
                        torch.cuda.synchronize(device)
                    forward_seconds += time.perf_counter() - started
            snapshot = collector.snapshot()
            checkpoint_started = time.perf_counter()
            for layer in layers:
                path = args.cache_dir / f"{split}_layer_{layer}.pt"
                if split == "heldout" and layer in probe_paths:
                    probes = {i: parts["gate"]["probe"] for i, parts in snapshot[layer]["experts"].items()
                              if parts["gate"]["probe"] is not None}
                    save_torch(probe_paths[layer], {"identity": probe_identity, "layer": layer, "probes": probes})
                if not args.resume or not path.exists():
                    save_torch(path, snapshot[layer])
            reference_profile.append({"split": split, "forward_seconds": forward_seconds,
                **collector.profile, "checkpoint_io_seconds": time.perf_counter() - checkpoint_started})
        finally:
            collector.close()
            del collector
            gc.collect()
    atomic_json(args.cache_dir / "calibration_profile.json",
                {"backend": "reference", "splits": reference_profile,
                 "cpu_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                 "cache_bytes": sum(path.stat().st_size for path in args.cache_dir.rglob("*")
                                    if path.is_file())})


def _config(args, layers):
    source_path = args.cache_dir / "calibration_manifest.json"
    source = json.loads(source_path.read_text()) if source_path.exists() else None
    spectrum_default = ("full" if args.offline_gpa or args.diagnostics == "full" else "none")
    return {"format": FORMAT, "model_path": str(args.model_path.resolve()),
            "calibration_source": source,
            **_architecture(args),
            "layers": layers, "qjl_d_factor": args.qjl_d_factor,
            "rank": max(args.ranks), "ranks": args.ranks,
            "group_size": args.group_size, "pairing": args.pairing,
            "projection_seed": args.projection_seed, "pairing_seed": args.pairing_seed,
            "bundle_seed": args.bundle_seed, "ridge": args.ridge,
            "svd_method": args.svd_method, "svd_oversample": args.svd_oversample,
            "svd_niter": args.svd_niter, "svd_seed": args.svd_seed,
            "refine_sweeps": args.refine_sweeps, "refine_block": args.refine_block,
            "refine_row_chunk": args.refine_row_chunk,
            "conflict_only": not args.refine_all_bits,
            "row_chunk": args.row_chunk, "cases": [c for c in args.cases if c != "original"],
            **({"case_e_scale_convention": CASE_E_SCALE_CONVENTION}
               if "E" in args.cases else {}),
            **({"offline_gpa": True} if args.offline_gpa else {}),
            **({"gpa_solver": args.gpa_solver} if args.alignment is True and
               args.gpa_solver != "legacy" else {}),
            **({"gpa_objective": args.gpa_objective} if args.alignment is True and
               args.gpa_objective != "weight" else {}),
            **({"gpa_svd_driver": args.gpa_svd_driver} if args.alignment is True and
               args.gpa_svd_driver != "gesvdj" else {}),
            **({"gpa_polar_backend": args.gpa_polar_backend} if args.alignment is True and
               args.gpa_polar_backend != "svd" else {}),
            **({"gpa_cache_dir": str(args.gpa_cache_dir)} if args.alignment is True and
               args.gpa_cache_dir else {}),
            **({"spectrum_analysis": args.spectrum_analysis} if
               args.spectrum_analysis != spectrum_default else {}),
            **({"spectrum_layers": args.spectrum_layers} if
               args.spectrum_analysis == "sampled" else {}),
            **({"diagnostics": "minimal"} if args.diagnostics == "minimal" else {}),
            **({"alignment": "loco", "loco": loco.identity(_loco_options(args), args.gpu_memory_fraction),
                "loco_model_identity": _model_identity(args.model_path)}
               if args.alignment == "loco" and args.rotation_rank else {}),
            **({"alignment": True, "alignment_block_size": args.alignment_block_size,
                "alignment_dtype": "bfloat16", "alignment_max_iterations": 20,
                "alignment_relative_tolerance": 1e-5,
                "alignment_tail_policy": "padded_identity_v1"}
               if args.alignment is True else
               {"alignment": "butterfly", "butterfly_depth": args.butterfly_depth,
                "butterfly_steps": args.butterfly_steps, "butterfly_lr": args.butterfly_lr,
                "butterfly_patience": args.butterfly_patience,
                "butterfly_improvement_tol": args.butterfly_improvement_tol,
                "butterfly_early_stopping": args.butterfly_early_stopping,
                "butterfly_optimizer": args.butterfly_optimizer,
                "butterfly_adam_implementation": "batched-frobenius-v1",
                "butterfly_max_sweeps": args.butterfly_max_sweeps,
                "butterfly_sweep_tol": args.butterfly_sweep_tol,
                "butterfly_scheduler": "CosineAnnealingLR", "butterfly_weight_decay": 0.,
                "butterfly_dtype": "float32", "butterfly_format": "givens-v1"}
               if args.alignment == "butterfly" else {})}


@torch.no_grad()
def alignment_study(args, model, layers):
    """Fit the same fixed groups at each depth/LR without compression or evaluation."""
    if len(layers) != 1:
        raise ValueError("alignment study requires exactly one layer (default: 12)")
    layer = layers[0]
    root = args.output_dir
    manifest = {
        "mode": "alignment-study", "model_path": str(args.model_path.resolve()),
        "model_identity": _model_identity(args.model_path), "layer": layer,
        "group_size": args.group_size, "pairing": args.pairing,
        "qjl_d_factor": args.qjl_d_factor, "projection_seed": args.projection_seed,
        "pairing_seed": args.pairing_seed, "row_chunk": args.row_chunk,
        "depths": args.study_depths, "learning_rates": args.study_lrs,
        "maximum_steps": args.butterfly_steps, "scheduler": "CosineAnnealingLR",
        "early_stopping": False, "weight_decay": 0., "precision": "float32",
    }
    manifest_path = root / "study_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("alignment study manifest does not match requested settings")
        if not args.resume:
            raise FileExistsError("study results exist; pass --resume to reuse them")
    else:
        atomic_json(manifest_path, manifest)
    snapshots_at = {0, 50, 100, 200, 300, 500, 700, args.butterfly_steps}
    snapshots_at = {step for step in snapshots_at if step <= args.butterfly_steps}
    histories, snapshots, finals = [], [], []
    banks = {}
    block = model.model.layers[layer].mlp
    outer = tqdm(total=len(PROJECTIONS) * len(args.study_depths) * len(args.study_lrs) *
                 (len(block.experts) // args.group_size), desc="[study] groups",
                 dynamic_ncols=True, unit="group")
    for key, attr in PROJECTIONS.items():
        weights = [getattr(expert, attr).weight.detach() for expert in block.experts]
        rows, cols = weights[0].shape
        bank = bank_for(banks, cols, args.qjl_d_factor, args.projection_seed)
        g = bank.get(cols, weights[0].device)
        signs = [torch.cat([(weight[start:start + args.row_chunk].float().to(g.dtype) @ g >= 0)
                            for start in range(0, rows, args.row_chunk)]) for weight in weights]
        packed = [pack_signs(sign).cpu() for sign in signs]
        groups = make_groups(packed, bank.d, args.group_size, args.pairing,
                             args.pairing_seed + layer * 1009 + KEYS.index(key) * 9176)
        for depth in args.study_depths:
            for lr in args.study_lrs:
                for group_id, members in enumerate(groups):
                    path = (root / "study_groups" / f"layer_{layer}" / key /
                            f"depth_{depth}" / f"lr_{lr:g}" / f"group_{group_id}.json")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if args.resume and path.exists():
                        result = json.loads(path.read_text())
                        if result["members"] != members:
                            raise ValueError(f"group mapping changed: {path}")
                    else:
                        group_weights = [weights[index].float() for index in members]
                        group_snapshots = []

                        def snapshot(step, angles, elapsed):
                            aligned = [rotate_rows(weight, {"type": "butterfly", "angles": angle})
                                       for weight, angle in zip(group_weights, angles)]
                            aligned_signs = [torch.cat([
                                (weight[start:start + args.row_chunk].to(g.dtype) @ g >= 0)
                                for start in range(0, rows, args.row_chunk)]) for weight in aligned]
                            metrics = similarity_metrics(aligned, aligned_signs, "aligned")
                            group_snapshots.append({"step": step,
                                "matrix_cosine": metrics["matrix_cosine_aligned"],
                                "mean_row_cosine": metrics["row_cosine_aligned"],
                                "pairwise_bit_agreement": metrics["pairwise_bit_agreement_aligned"],
                                "majority_bit_preservation": metrics["majority_bit_preservation_aligned"],
                                "alignment_runtime_seconds": elapsed})

                        _, fit, history = fit_joint_butterfly(
                            group_weights, depth=depth, steps=args.butterfly_steps, lr=lr,
                            patience=args.butterfly_patience,
                            improvement_tol=args.butterfly_improvement_tol,
                            early_stopping=False, snapshot_steps=snapshots_at,
                            snapshot_callback=snapshot,
                            label=f"L{layer} {key} G{group_id + 1}/{len(groups)}")
                        result = {"layer": layer, "projection": key, "group_id": group_id,
                                  "members": members, "depth": depth, "learning_rate": lr,
                                  "history": history, "snapshots": group_snapshots,
                                  "best_step": fit["alignment_butterfly_best_step"],
                                  "best_cosine": fit["alignment_butterfly_best_cosine"],
                                  "optimization_seconds": fit["alignment_butterfly_optimization_seconds"]}
                        atomic_json(path, result)
                    identity = {field: result[field] for field in
                                ("layer", "projection", "group_id", "depth", "learning_rate")}
                    histories.extend({**identity, **row} for row in result["history"])
                    snapshots.extend({**identity, **row} for row in result["snapshots"])
                    finals.append({**identity, "best_step": result["best_step"],
                                   "best_cosine": result["best_cosine"],
                                   "optimization_seconds": result["optimization_seconds"]})
                    outer.update(1)
        del weights, signs, packed, groups
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    outer.close()
    save_csv(root / "history.csv", histories)
    save_csv(root / "snapshots.csv", snapshots)
    save_csv(root / "per_group_summary.csv", finals)
    summary = []
    snapshot_summary = []
    for depth in args.study_depths:
        for lr in args.study_lrs:
            selected = [row for row in finals if row["depth"] == depth and row["learning_rate"] == lr]
            summary.append({"depth": depth, "learning_rate": lr, "groups": len(selected),
                            "mean_best_step": sum(row["best_step"] for row in selected) / len(selected),
                            "mean_best_cosine": sum(row["best_cosine"] for row in selected) / len(selected),
                            "total_optimization_seconds": sum(row["optimization_seconds"] for row in selected)})
            for step in sorted(snapshots_at):
                matching = [row for row in snapshots if row["depth"] == depth and
                            row["learning_rate"] == lr and row["step"] == step]
                snapshot_summary.append({"depth": depth, "learning_rate": lr,
                    "step": step, "groups": len(matching), **{
                    field: sum(row[field] for row in matching) / len(matching)
                    for field in ("matrix_cosine", "mean_row_cosine",
                                  "pairwise_bit_agreement", "majority_bit_preservation",
                                  "alignment_runtime_seconds")}})
    save_csv(root / "summary.csv", summary)
    save_csv(root / "snapshot_summary.csv", snapshot_summary)
    atomic_json(root / "summary.json", {"configurations": summary,
                                        "snapshots": snapshot_summary})
    print(f"[study] saved {root / 'summary.json'}", flush=True)


@torch.no_grad()
def alignment_compare(args, model, layers):
    """Compare historical Adam, batched Adam, and analytic coordinate ascent."""
    if len(layers) != 1:
        raise ValueError("alignment comparison requires one layer (default: 12)")
    layer = layers[0]
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    methods = args.study_methods
    if methods == ["adam"]:
        methods = ["legacy-adam", "adam", "coordinate"]
    config = {"mode": "alignment-compare", "model_path": str(args.model_path.resolve()),
              "model_identity": _model_identity(args.model_path), "layer": layer,
              "group_size": args.group_size, "pairing": args.pairing,
              "qjl_d_factor": args.qjl_d_factor,
              "projection_seed": args.projection_seed, "pairing_seed": args.pairing_seed,
              "row_chunk": args.row_chunk, "methods": methods,
              "depths": args.study_depths, "learning_rates": args.study_lrs,
              "adam_steps": args.butterfly_steps, "coordinate_sweeps": args.butterfly_max_sweeps,
              "coordinate_tolerance": args.butterfly_sweep_tol,
              "adam_early_stopping": False, "precision": "float32"}
    manifest = root / "comparison_manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError("alignment comparison manifest differs")
        if not args.resume:
            raise FileExistsError("comparison exists; pass --resume")
    else:
        atomic_json(manifest, config)
    block = model.model.layers[layer].mlp
    banks = {}
    history_rows, snapshot_rows, final_rows = [], [], []
    total_groups = (len(PROJECTIONS) * len(args.study_depths) *
                    sum(1 if method == "coordinate" else len(args.study_lrs)
                        for method in methods) *
                    (len(block.experts) // args.group_size))
    progress = tqdm(total=total_groups, desc="[compare] groups", unit="group",
                    dynamic_ncols=True)
    for key, attr in PROJECTIONS.items():
        weights = [getattr(expert, attr).weight.detach() for expert in block.experts]
        rows, cols = weights[0].shape
        bank = bank_for(banks, cols, args.qjl_d_factor, args.projection_seed)
        g = bank.get(cols, weights[0].device)
        original_signs = [torch.cat([
            (weight[start:start + args.row_chunk].float().to(g.dtype) @ g >= 0)
            for start in range(0, rows, args.row_chunk)]) for weight in weights]
        groups = make_groups([pack_signs(sign).cpu() for sign in original_signs],
                             bank.d, args.group_size, args.pairing,
                             args.pairing_seed + layer * 1009 + KEYS.index(key) * 9176)
        for depth in args.study_depths:
            for method in methods:
                rates = [None] if method == "coordinate" else args.study_lrs
                for lr in rates:
                    for group_id, members in enumerate(groups):
                        rate_name = "none" if lr is None else f"{lr:g}"
                        path = (root / "groups" / key / f"depth_{depth}" / method /
                                f"lr_{rate_name}" / f"group_{group_id}.json")
                        path.parent.mkdir(parents=True, exist_ok=True)
                        if args.resume and path.exists():
                            result = json.loads(path.read_text())
                            if result["members"] != members:
                                raise ValueError(f"group mapping changed: {path}")
                        else:
                            group_weights = [weights[index].float() for index in members]
                            group_snapshots = []
                            budget = (args.butterfly_max_sweeps if method == "coordinate"
                                      else args.butterfly_steps)
                            snapshot_steps = ({0, 1, 2, 5, 10, 20, 30, 50, budget}
                                              if method == "coordinate" else
                                              {0, 50, 100, 200, 300, 500, 700, budget})
                            snapshot_steps = {step for step in snapshot_steps if step <= budget}

                            def snapshot(step, angles, elapsed):
                                aligned = [rotate_rows(weight, {"type": "butterfly",
                                                                "angles": angle})
                                           for weight, angle in zip(group_weights, angles)]
                                signs = [torch.cat([
                                    (weight[start:start + args.row_chunk].to(g.dtype) @ g >= 0)
                                    for start in range(0, rows, args.row_chunk)])
                                    for weight in aligned]
                                metrics = similarity_metrics(aligned, signs, "aligned")
                                group_snapshots.append({"step": step,
                                    "runtime_seconds": elapsed,
                                    "matrix_cosine": metrics["matrix_cosine_aligned"],
                                    "mean_row_cosine": metrics["row_cosine_aligned"],
                                    "row_cosine_p10": metrics["row_cosine_p10_aligned"],
                                    "row_cosine_p50": metrics["row_cosine_p50_aligned"],
                                    "row_cosine_p90": metrics["row_cosine_p90_aligned"],
                                    "pairwise_bit_agreement": metrics["pairwise_bit_agreement_aligned"],
                                    "majority_bit_preservation": metrics["majority_bit_preservation_aligned"]})

                            if torch.cuda.is_available() and group_weights[0].is_cuda:
                                torch.cuda.reset_peak_memory_stats(group_weights[0].device)
                            angles, fit, history = fit_joint_butterfly(
                                group_weights, depth=depth, steps=args.butterfly_steps,
                                lr=lr or args.butterfly_lr, early_stopping=False,
                                label=f"L{layer} {key} G{group_id + 1}/{len(groups)}",
                                snapshot_steps=snapshot_steps, snapshot_callback=snapshot,
                                optimizer="coordinate" if method == "coordinate" else "adam",
                                implementation="legacy" if method == "legacy-adam" else "optimized",
                                max_sweeps=args.butterfly_max_sweeps,
                                sweep_tol=args.butterfly_sweep_tol, profile=args.profile)
                            stacked = torch.stack([weight.float() for weight in group_weights])
                            angle_batch = torch.stack(angles)
                            aligned_final = apply_butterfly_batch(stacked, angle_batch)
                            final_signs = [torch.cat([
                                (weight[start:start + args.row_chunk].to(g.dtype) @ g >= 0)
                                for start in range(0, rows, args.row_chunk)])
                                for weight in aligned_final]
                            final_similarity = similarity_metrics(
                                list(aligned_final), final_signs, "best")
                            roundtrip = apply_butterfly_batch(aligned_final, angle_batch,
                                                               inverse=True)
                            roundtrip_error = float((roundtrip - stacked).norm() /
                                                    stacked.norm().clamp_min(1e-30))
                            generator = torch.Generator(device="cpu").manual_seed(0)
                            probe = torch.randn(len(members), 16, cols, generator=generator).to(
                                stacked.device)
                            probe_back = apply_butterfly_batch(
                                apply_butterfly_batch(probe, angle_batch),
                                angle_batch, inverse=True)
                            orthogonality_probe_error = float((probe_back - probe).norm() /
                                                              probe.norm().clamp_min(1e-30))
                            result = {"layer": layer, "projection": key, "group_id": group_id,
                                      "members": members, "method": method, "depth": depth,
                                      "learning_rate": lr, "history": history,
                                      "snapshots": group_snapshots,
                                      "best_step": fit["alignment_butterfly_best_step"],
                                      "best_cosine": fit["alignment_butterfly_best_cosine"],
                                      "runtime_seconds": fit["alignment_butterfly_optimization_seconds"],
                                      "peak_gpu_bytes": fit.get("alignment_butterfly_peak_gpu_bytes", 0),
                                      "orthogonality_probe_error": orthogonality_probe_error,
                                      "roundtrip_weight_rel_l2": roundtrip_error,
                                      "best_alignment_metrics": {
                                          field.removesuffix("_best"): value
                                          for field, value in final_similarity.items()},
                                      "profile": {field: value for field, value in fit.items()
                                                  if field.startswith("butterfly_") and
                                                  field.endswith("_seconds")}}
                            atomic_json(path, result)
                        identity = {field: result[field] for field in
                                    ("layer", "projection", "group_id", "method", "depth",
                                     "learning_rate")}
                        history_rows.extend({**identity, **row} for row in result["history"])
                        snapshot_rows.extend({**identity, **row} for row in result["snapshots"])
                        final_rows.append({**identity, "best_step": result["best_step"],
                            "best_cosine": result["best_cosine"],
                            "runtime_seconds": result["runtime_seconds"],
                            "peak_gpu_bytes": result["peak_gpu_bytes"],
                            "orthogonality_probe_error": result["orthogonality_probe_error"],
                            "roundtrip_weight_rel_l2": result["roundtrip_weight_rel_l2"],
                            **result["best_alignment_metrics"]})
                        progress.update(1)
        del weights, original_signs, groups
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    progress.close()
    save_csv(root / "history.csv", history_rows)
    save_csv(root / "snapshots.csv", snapshot_rows)
    save_csv(root / "per_group_summary.csv", final_rows)
    summary = []
    snapshot_summary = []
    for depth in args.study_depths:
        for method in methods:
            rates = [None] if method == "coordinate" else args.study_lrs
            for lr in rates:
                selected = [row for row in final_rows if row["depth"] == depth and
                            row["method"] == method and row["learning_rate"] == lr]
                baseline = [row for row in final_rows if row["depth"] == depth and
                            row["method"] == "legacy-adam" and
                            row["learning_rate"] == (lr if lr is not None else args.butterfly_lr)]
                runtime = sum(row["runtime_seconds"] for row in selected)
                baseline_runtime = sum(row["runtime_seconds"] for row in baseline)
                summary.append({"depth": depth, "method": method, "learning_rate": lr,
                    "groups": len(selected), "mean_best_step": sum(
                        row["best_step"] for row in selected) / len(selected),
                    "mean_best_cosine": sum(row["best_cosine"] for row in selected) / len(selected),
                    "total_runtime_seconds": runtime,
                    "speedup_vs_legacy_adam": baseline_runtime / runtime if baseline else None,
                    "peak_gpu_bytes": max(row["peak_gpu_bytes"] for row in selected),
                    "mean_orthogonality_probe_error": sum(
                        row["orthogonality_probe_error"] for row in selected) / len(selected),
                    "mean_roundtrip_weight_rel_l2": sum(
                        row["roundtrip_weight_rel_l2"] for row in selected) / len(selected),
                    **{f"mean_{field}": sum(row[field] for row in selected) / len(selected)
                       for field in ("matrix_cosine", "row_cosine", "row_cosine_p10",
                                     "row_cosine_p50", "row_cosine_p90",
                                     "pairwise_bit_agreement",
                                     "majority_bit_preservation")}})
                for step in sorted({row["step"] for row in snapshot_rows if
                                    row["depth"] == depth and row["method"] == method and
                                    row["learning_rate"] == lr}):
                    group = [row for row in snapshot_rows if row["depth"] == depth and
                             row["method"] == method and row["learning_rate"] == lr and
                             row["step"] == step]
                    snapshot_summary.append({"depth": depth, "method": method,
                        "learning_rate": lr, "step": step, "groups": len(group),
                        **{field: sum(row[field] for row in group) / len(group)
                           for field in ("runtime_seconds", "matrix_cosine",
                                         "mean_row_cosine", "row_cosine_p10",
                                         "row_cosine_p50", "row_cosine_p90",
                                         "pairwise_bit_agreement",
                                         "majority_bit_preservation")}})
    save_csv(root / "summary.csv", summary)
    save_csv(root / "snapshot_summary.csv", snapshot_summary)
    atomic_json(root / "summary.json", {"configurations": summary,
                                        "snapshots": snapshot_summary})
    import matplotlib.pyplot as plt
    for metric, filename, ylabel in (("mean_row_cosine", "cosine_vs_runtime.png",
                                      "Mean row-wise cosine"),
                                     ("pairwise_bit_agreement", "agreement_vs_runtime.png",
                                      "Pairwise bit agreement")):
        fig, ax = plt.subplots(figsize=(8, 5))
        for depth in args.study_depths:
            for method in methods:
                rates = [None] if method == "coordinate" else args.study_lrs
                for lr in rates:
                    points = sorted((row for row in snapshot_summary if row["depth"] == depth and
                                     row["method"] == method and row["learning_rate"] == lr),
                                    key=lambda row: row["step"])
                    ax.plot([row["runtime_seconds"] for row in points],
                            [row[metric] for row in points], marker="o", markersize=3,
                            label=f"{method} d{depth}" + (f" lr{lr:g}" if lr is not None else ""))
        ax.set(xlabel="Alignment runtime per group (s)", ylabel=ylabel)
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(root / filename, dpi=150)
        plt.close(fig)
    print(f"[compare] saved {root / 'summary.json'}", flush=True)


def _butterfly_flags_match(config, args):
    return all((
        config.get("butterfly_depth") == args.butterfly_depth,
        config.get("butterfly_steps") == args.butterfly_steps,
        config.get("butterfly_lr") == args.butterfly_lr,
        config.get("butterfly_patience", 50) == args.butterfly_patience,
        config.get("butterfly_improvement_tol", 1e-5) == args.butterfly_improvement_tol,
        config.get("butterfly_early_stopping", True) == args.butterfly_early_stopping,
        config.get("butterfly_optimizer", "adam") == args.butterfly_optimizer,
        config.get("butterfly_max_sweeps", 50) == args.butterfly_max_sweeps,
        config.get("butterfly_sweep_tol", 1e-5) == args.butterfly_sweep_tol,
        config.get("butterfly_adam_implementation", "batched-frobenius-v1") ==
            "batched-frobenius-v1",
        config.get("butterfly_scheduler", "CosineAnnealingLR") == "CosineAnnealingLR",
        config.get("butterfly_weight_decay", 0.) == 0.,
    ))


def _layer_paths(root, layer, config):
    names = ([] if config.get("alignment") == "butterfly" or config["cases"] == ["E"] else
             [f"base_{case}_layer_{layer}.pt" for case in ("A", "B")])
    if "E" in config["cases"]:
        names.extend(f"base_E_r{rank}_layer_{layer}.pt" for rank in config["ranks"])
    names += [f"factor_{case}_r{rank}_layer_{layer}.pt"
              for case in ("C", "D", "E") if case in config["cases"]
              for rank in config["ranks"]]
    names.append(f"per_expert_layer_{layer}.csv")
    if config.get("spectrum_analysis", "full" if config.get("offline_gpa") or
                  config.get("diagnostics", "full") == "full" else "none") != "none":
        names.append(f"spectrum_layer_{layer}.npz")
    names.append(f"compression_layer_{layer}.json")
    if (config.get("alignment") == "butterfly" or
            config.get("gpa_objective", "weight") == "activation-simple"):
        names.append(f"alignment_history_layer_{layer}.json")
    if config.get("alignment") == "loco":
        names.extend((loco_rotation_path(root, layer).name, f"alignment_history_layer_{layer}.json"))
    return [root / name for name in names]


@torch.no_grad()
def cache_gpa(args, model, layers):
    """Populate the standard FP32 GPA cache without writing a checkpoint."""
    source = args.cache_dir / "calibration_manifest.json"
    if not source.is_file():
        raise FileNotFoundError(f"calibration manifest required for reusable GPA cache: {source}")
    cache_complete(args, layers)  # Validate source identity; covariance shards are not read.
    config = _config(args, layers)
    config["cases"] = ["E"]
    banks = {}
    count = sum(3 * len(model.model.layers[layer].mlp.experts) // config["group_size"]
                for layer in layers)
    bar = tqdm(total=count, desc="[gpa-only]", unit="group", dynamic_ncols=True,
               disable=not sys.stderr.isatty())

    def progress(layer, projection, group_id, group_count):
        if group_id >= 0:
            bar.set_description_str(f"[gpa-only] layer {layer} {projection}", refresh=False)
            bar.update(1)

    try:
        for layer in layers:
            block = model.model.layers[layer].mlp
            calibration = None
            if args.gpa_objective == "activation-simple":
                path = args.cache_dir / f"calibration_layer_{layer}.pt"
                if not path.is_file():
                    raise FileNotFoundError(f"activation-simple GPA requires {path}")
                calibration = torch.load(path, map_location="cpu", weights_only=False)
            compress_layer(block, layer, calibration, config, banks,
                           progress=progress, gpa_only=True)
            block.experts = nn.ModuleList(nn.Identity() for _ in block.experts)
    finally:
        bar.close()
    print(f"[gpa-only] cached {count} groups in {args.gpa_cache_dir}", flush=True)


def _compress_loco_layer(block, layer, calibration, config, banks, heldout, args, bar,
                         progress, alignment_history, analysis_rotations):
    requested_device = args.device
    if requested_device == "auto" and not getattr(args, "staged_compression", False):
        requested_device = next(block.parameters()).device.type
    device = _execution_device_option(requested_device)
    solver = {"gpu_memory_fraction": args.gpu_memory_fraction,
              "memory_mode": args.loco_memory_mode, "expert_chunk_size": args.loco_expert_chunk_size,
              "profile": "detailed" if args.profile else "minimal"}
    fallback, retries = None, 0
    start_step = bar.n
    while True:
        residency = LayerResidency(block, config, device, args.loco_layer_residency, solver, fallback=fallback)
        profile = {} if args.profile else None
        try:
            output = compress_layer(block, layer, calibration, config, banks, heldout,
                                    profile=profile, progress=progress, alignment_history=alignment_history,
                                    analysis_rotations=analysis_rotations, residency=residency)
        except (RuntimeError, MemoryError) as error:
            if device.type != "cuda" or not (_oom(error) or isinstance(error, MemoryError)):
                raise
            if residency.mode in ("layer", "projection"):
                fallback = "projection" if residency.mode == "layer" else "group"
            elif solver["expert_chunk_size"] > 1:
                solver["expert_chunk_size"] = max(1, solver["expert_chunk_size"] // 2)
            elif solver["memory_mode"] == "auto":
                solver["memory_mode"] = "staged"
            else:
                raise RuntimeError(f"Case E layer {layer} could not fit on {device} "
                                   "with group staging and an expert chunk of 1. "
                                   "Free CUDA memory or explicitly select a different execution device.") from error
            retries += 1
            print(f"[compress] layer {layer}: CUDA workspace exhausted, retry {retries} "
                  f"with weights={fallback or residency.mode}, solver={solver['memory_mode']}, "
                  f"chunk={solver['expert_chunk_size']}", flush=True)
        else:
            return output, profile, {**residency.metrics(), "loco_layer_oom_retries": retries,
                                     "loco_solver_requested_mode": args.loco_memory_mode,
                                     "loco_solver_requested_chunk": args.loco_expert_chunk_size}
        del residency
        banks.clear()
        if alignment_history is not None:
            alignment_history.clear()
        bar.n = start_step
        bar.refresh()
        torch.cuda.empty_cache()


def _completed_loco_layer(paths, layer, config):
    marker = next(path for path in paths if path.name == f"compression_layer_{layer}.json")
    try:
        record = json.loads(marker.read_text())
        if record.get("layer") != layer:
            return False
        if "artifact_sizes" in record and record["artifact_sizes"] != {
                p.name: p.stat().st_size for p in paths if p != marker}:
            return False
        # Historical LoCO writes this wall-time record last. Validate its
        # constituent archive metadata before accepting the legacy marker.
        for path in paths:
            if not path.stat().st_size:
                return False
            if path.suffix == ".pt":
                state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                if state.get("layer") != layer or not state.get("projections"):
                    return False
                if path == loco_rotation_path(path.parent, layer) and (
                        state.get("format") != loco.LAYER_FORMAT or state.get("options") != config["loco"]
                        or state.get("model") != config["loco_model_identity"]):
                    return False
            if path.suffix == ".npz":
                with np.load(path) as spectra:
                    _ = spectra.files
        return True
    except (OSError, RuntimeError, ValueError, KeyError, EOFError, pickle.UnpicklingError, zipfile.BadZipFile):
        return False


def _compression_manifest(args, layers):
    config = _config(args, layers)
    manifest = args.checkpoint_dir / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old.get("alignment") == "loco" and config.get("alignment") == "loco":
            config["loco"]["gpu_memory_fraction"] = old["loco"]["gpu_memory_fraction"]
        if old != config:
            raise ValueError("checkpoint manifest differs; choose another directory")
        if not args.resume:
            raise FileExistsError("checkpoint exists; pass --resume")
    return manifest, config


def compress(args, model, layers):
    if not cache_complete(args, layers):
        raise FileNotFoundError("compatible calibration and held-out covariance shards are required")
    root = args.checkpoint_dir
    root.mkdir(parents=True, exist_ok=True)
    manifest, config = _compression_manifest(args, layers)
    if not manifest.exists():
        atomic_json(manifest, config)
    run_config = dict(config)
    using_loco = getattr(args, "alignment", False) == "loco"
    if using_loco:
        run_config.update(loco_cache_dir=str(args.loco_cache_dir), loco_identity_analysis=not args.rotation_rank)
    banks = {}
    bar = tqdm(total=sum(3 * len(model.model.layers[layer].mlp.experts) //
                         config["group_size"] + 1 for layer in layers),
               desc="[compress]", unit="step", dynamic_ncols=True,
               disable=not sys.stderr.isatty())

    def progress(layer, projection, group_id, group_count):
        bar.set_description_str(f"[compress] layer {layer} {projection}", refresh=False)
        if group_id >= 0:
            bar.set_postfix_str(f"group {group_id + 1}/{group_count}", refresh=False)
            bar.update(1)

    for layer in layers:
        paths = _layer_paths(root, layer, config)
        completed = (_completed_loco_layer(paths, layer, config) if using_loco and config.get("alignment") == "loco"
                     else all(path.is_file() for path in paths))
        if args.resume and completed:
            if config.get("offline_gpa"):
                for rank in config["ranks"]:
                    checkpoint_sizes(root, {**config, "layers": [layer]}, "E", rank)
            bar.set_description_str(f"[compress] layer {layer}: resumed", refresh=False)
            bar.update(3 * len(model.model.layers[layer].mlp.experts) // config["group_size"] + 1)
            block = model.model.layers[layer].mlp
            block.experts = nn.ModuleList(nn.Identity() for _ in block.experts)
            continue
        if using_loco and config.get("alignment") == "loco":
            (root / f"compression_layer_{layer}.json").unlink(missing_ok=True)
        cal_path = args.cache_dir / f"calibration_layer_{layer}.pt"
        if not cal_path.exists():
            raise FileNotFoundError(f"run --mode calibrate first: {cal_path}")
        calibration = torch.load(cal_path, map_location="cpu", weights_only=True, mmap=True)
        held_path = args.cache_dir / f"heldout_layer_{layer}.pt"
        if not held_path.exists():
            raise FileNotFoundError(f"held-out covariance cache missing: {held_path}")
        heldout = torch.load(held_path, map_location="cpu", weights_only=True, mmap=True)
        if using_loco:
            heldout["loco_probes"] = _load_loco_probes(args, layer)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        stage_profile = {} if args.profile else None
        alignment_history = {} if args.alignment else None
        analyze_layer = (args.offline_gpa and
                         (args.spectrum_analysis == "full" or
                          (args.spectrum_analysis == "sampled" and layer in args.spectrum_layers)))
        analysis_rotations = {} if analyze_layer else None
        execution_metrics = {}
        block = model.model.layers[layer].mlp
        if using_loco:
            artifacts, stage_profile, execution_metrics = _compress_loco_layer(
                block, layer, calibration, run_config, banks, heldout, args, bar, progress,
                alignment_history, analysis_rotations)
            base, factors, refined, records, spectra = artifacts
            del artifacts
        else:
            base, factors, refined, records, spectra = compress_layer(
                block, layer, calibration, run_config, banks, heldout, profile=stage_profile,
                progress=progress, alignment_history=alignment_history, analysis_rotations=analysis_rotations)
        bar.set_description_str(f"[compress] layer {layer}: checkpoint", refresh=False)
        checkpoint_started = time.perf_counter()
        if config.get("alignment") != "butterfly":
            for case, state in base.items():
                save_torch(root / f"base_{case}_layer_{layer}.pt", state)
        if "E" in config["cases"]:
            if config.get("alignment") == "loco":
                parts = refined[config["ranks"][0]]["projections"]
                save_torch(loco_rotation_path(root, layer), {
                    "format": loco.LAYER_FORMAT, "layer": layer, "options": config["loco"],
                    "model": config["loco_model_identity"],
                    "projections": {k: {"groups": part["groups"], "rotations": part["rotations"]}
                                    for k, part in parts.items()}})
            for rank in config["ranks"]:
                state = refined[rank]
                if config.get("alignment") == "loco":
                    state = {**state, "projections": {
                        k: {name: value for name, value in part.items() if name != "rotations"}
                        for k, part in state["projections"].items()}}
                save_torch(root / f"base_E_r{rank}_layer_{layer}.pt", state)
        for case in ("C", "D"):
            if case in config["cases"]:
                for rank in config["ranks"]:
                    sliced = {"format": FORMAT, "layer": layer, "case": case,
                              "rank": rank, "projections": {}}
                    for key, part in factors[case]["projections"].items():
                        sliced["projections"][key] = {
                            i: {"u": pair["u"][:, :rank].contiguous(),
                                "v": pair["v"][:rank].contiguous()}
                            for i, pair in part.items()}
                    save_torch(root / f"factor_{case}_r{rank}_layer_{layer}.pt", sliced)
        if "E" in config["cases"]:
            for rank in config["ranks"]:
                save_torch(root / f"factor_E_r{rank}_layer_{layer}.pt", factors["E"][rank])
        factor_checkpoint_seconds = time.perf_counter() - checkpoint_started
        compression_without_spectrum_seconds = time.perf_counter() - started
        spectrum_analysis_seconds = 0.
        if analyze_layer:
            spectrum_started = time.perf_counter()
            analyze_offline_spectra(model.model.layers[layer].mlp, layer, calibration,
                                    config, banks, refined, records, spectra,
                                    analysis_rotations)
            spectrum_analysis_seconds = time.perf_counter() - spectrum_started
            del analysis_rotations
        diagnostic_io_started = time.perf_counter()
        fields = list(dict.fromkeys(key for row in records for key in row))
        save_csv(root / f"per_expert_layer_{layer}.csv",
                 [{key: row.get(key) for key in fields} for row in records])
        if config.get("spectrum_analysis", "full" if config.get("offline_gpa") or
                      config.get("diagnostics", "full") == "full" else "none") != "none":
            save_spectra(root / f"spectrum_layer_{layer}.npz", spectra)
        if alignment_history or config.get("alignment") == "loco":
            atomic_json(root / f"alignment_history_layer_{layer}.json", alignment_history)
        checkpoint_seconds = factor_checkpoint_seconds + time.perf_counter() - diagnostic_io_started
        total_compression_seconds = time.perf_counter() - started
        sd = stage_profile or {}
        svd_counts = {key: value for key, value in sd.items() if key.endswith("_calls")}
        stage_seconds = {key: value for key, value in sd.items() if key not in svd_counts}
        exclusive_stages = dict(stage_seconds)
        for parent, children in (
                ("alignment_seconds", ("gpa_fitting_seconds", "alignment_diagnostics_seconds")),
                ("covariance_eigendecomposition_and_projection_seconds",
                 ("covariance_transformation_seconds", "covariance_eigendecomposition_seconds")),
                ("residual_reoptimization_seconds", ("svd_E_seconds",))):
            if parent in exclusive_stages:
                exclusive_stages[parent] = max(0., exclusive_stages[parent] -
                    sum(stage_profile.get(child, 0.) for child in children))
        exclusive_stages.pop("activation_aware_residual_svd_seconds", None)
        if using_loco:
            group_rows = {(row["projection"], row["group"]): row for row in records}
            rows = list(group_rows.values())
            execution_metrics.update(
                calibration_shards_reused=2,
                rotation_cache_hits=sum(int(row.get("loco_fit_cache_hit", 0)) for row in rows),
                rotation_cache_misses=sum(int(row.get("loco_outer_iterations", 0) > 0
                                               and not row.get("loco_fit_cache_hit")) for row in rows),
                solver_oom_retries=sum((row.get("loco_solver_oom_retry_count") or 0)
                                       for row in rows if not row.get("loco_fit_cache_hit")),
                **{key: sum((row.get(f"loco_solver_{key}") or 0.) for row in rows)
                   for key in ("optimization_forward_seconds", "optimization_backward_seconds",
                               "adam_seconds", "transfer_seconds")})
            execution_metrics.update({key: sorted({row[key] for row in rows if row.get(key) is not None})
                                      for key in ("loco_solver_memory_mode_used", "loco_solver_batch_size_used")})
        atomic_json(root / f"compression_layer_{layer}.json", {
            "layer": layer, "wall_seconds": total_compression_seconds,
            **({"loco_execution": execution_metrics} if using_loco else {}),
            **({"artifact_sizes": {p.name: p.stat().st_size for p in paths
                                   if p.name != f"compression_layer_{layer}.json"}}
               if config.get("alignment") == "loco" else {}),
            "total_compression_seconds": total_compression_seconds,
            "compression_without_spectrum_seconds": compression_without_spectrum_seconds,
            "spectrum_analysis_seconds": spectrum_analysis_seconds,
            "profile_enabled": args.profile, "stages": stage_seconds, "svd_calls": svd_counts,
            "stages_exclusive": exclusive_stages,
            "stage_time_basis": "CUDA events for GPU stages; wall clock for CPU stages",
            "checkpoint_io_seconds": checkpoint_seconds,
            "cpu_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "covariance_cache_bytes": cal_path.stat().st_size + held_path.stat().st_size,
            **({"loco_fitting_seconds": sum(
                    float(row["loco_fit_seconds"]) for row in {
                        (r["projection"], r["group"]): r for r in records
                        if "loco_fit_seconds" in r}.values())} if using_loco else {}),
            "gpu_peak_allocated_bytes": [torch.cuda.max_memory_allocated(i)
                                         for i in range(torch.cuda.device_count())],
            "gpu_peak_reserved_bytes": [torch.cuda.max_memory_reserved(i)
                                        for i in range(torch.cuda.device_count())]})
        block = model.model.layers[layer].mlp
        block.experts = nn.ModuleList(nn.Identity() for _ in block.experts)
        del calibration, heldout, base, factors, refined, records, spectra
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        bar.update(1)
    bar.close()
    report(args)


def _resident(model):
    sketch, scales, factors, rotations, loco_parameters, loco_runtime = {}, {}, {}, {}, {}, {}
    for layer in model.model.layers:
        for expert in getattr(layer.mlp, "_compact_experts", ()):
            for base in expert.bases.values():
                for tensor, bucket in ((base.packed, sketch), (base.norms, scales)):
                    if tensor.is_cuda:
                        storage = tensor.untyped_storage()
                        bucket[storage.data_ptr()] = storage.nbytes()
            for correction in expert.corrections.values():
                for tensor in (correction.u, correction.v):
                    if tensor.is_cuda:
                        storage = tensor.untyped_storage()
                        factors[storage.data_ptr()] = storage.nbytes()
            for rotation in getattr(expert, "rotations", {}).values():
                if isinstance(rotation, loco.LocoInputRotation):
                    buckets = ((rotation.u, loco_parameters), (rotation.v, loco_parameters),
                               *((tensor, loco_runtime) for tensor in rotation.runtime_tensors()))
                else:
                    tensors = ((rotation.angles, rotation.cosines, rotation.sines)
                               if hasattr(rotation, "angles") else (rotation.q,))
                    buckets = [(tensor, rotations) for tensor in tensors]
                for tensor, bucket in buckets:
                    if tensor is not None and tensor.is_cuda:
                        storage = tensor.untyped_storage()
                        bucket[storage.data_ptr()] = storage.nbytes()
    projection = sum(bank.resident_bytes("cuda") for bank in
                     getattr(model, "_activation_bundle_banks", {}).values())
    alignment_bytes = sum(rotations.values()) + sum(loco_parameters.values()) + sum(loco_runtime.values())
    return {"gpu_shared_sketch_bytes": sum(sketch.values()),
            "gpu_row_scale_bytes": sum(scales.values()),
            "gpu_lowrank_bytes": sum(factors.values()),
            "gpu_projection_bytes": projection,
            "gpu_alignment_bytes": alignment_bytes,
            **({"gpu_loco_factor_bytes": sum(loco_parameters.values()),
                "gpu_loco_runtime_cache_bytes": sum(loco_runtime.values())} if loco_parameters else {}),
            "gpu_compact_total_bytes": sum(sketch.values()) + sum(scales.values()) +
                                       sum(factors.values()) + alignment_bytes + projection}


def evaluation_signature(args, case, rank):
    manifest = args.checkpoint_dir / "manifest.json"
    signature = {"case": case, "rank": rank if case in ("C", "D", "E") else 0,
            "task": args.task, "eval_limit": args.eval_limit,
            "eval_batch_size": args.eval_batch_size, "backend": args.backend,
            "model_path": str(args.model_path.resolve()),
            "model_identity": _model_identity(args.model_path),
            **_architecture(args),
            "checkpoint_dir": (str(args.checkpoint_dir) if case != "original" else None),
            **({"execution_device": args.device} if getattr(args, "device", "auto") != "auto" else {}),
            "checkpoint_manifest_sha256": (_sha256(manifest) if case != "original" and
                                            manifest.exists() else None)}
    if args.offline_gpa and case != "original":
        signature["offline_gpa"] = True
    if args.gpa_objective != "weight" and case != "original":
        signature["gpa_objective"] = args.gpa_objective
    if case == "E" and _checkpoint_alignment(args) == "loco":
        signature["loco_rotation_shards"] = [
            [path.stat().st_size, path.stat().st_mtime_ns]
            for path in (loco_rotation_path(args.checkpoint_dir, layer)
                         for layer in json.loads(manifest.read_text())["layers"])]
    if args.alignment == "butterfly" and case != "original":
        signature.update({"alignment": "butterfly", "butterfly_depth": args.butterfly_depth,
                          "butterfly_steps": args.butterfly_steps,
                          "butterfly_lr": args.butterfly_lr,
                          "butterfly_patience": args.butterfly_patience,
                          "butterfly_improvement_tol": args.butterfly_improvement_tol,
                          "butterfly_early_stopping": args.butterfly_early_stopping,
                          "butterfly_optimizer": args.butterfly_optimizer,
                          "butterfly_max_sweeps": args.butterfly_max_sweeps,
                          "butterfly_sweep_tol": args.butterfly_sweep_tol})
    return signature


def eval_result_path(args, case, rank):
    return (args.output_dir / case /
            (f"rank_{rank}" if case in ("C", "D", "E") else "") /
            "eval_metrics.json")


def completed_eval_matches(args, case, rank):
    path = eval_result_path(args, case, rank)
    if not path.exists():
        return False
    existing = json.loads(path.read_text())
    wanted = evaluation_signature(args, case, rank)
    if existing.get("request_signature") != wanted:
        raise ValueError(f"saved evaluation settings differ: {path}; use another OUTPUT_DIR")
    return True


def inference_latency(model, tokenizer, iterations=3):
    """Measure short-prompt full-model forward latency after a warmup."""
    if tokenizer is None:
        return None
    inputs = tokenizer("The quick brown fox jumps over the lazy dog.",
                       return_tensors="pt")["input_ids"]
    device = next(model.parameters()).device
    inputs = inputs.to(device)
    with torch.inference_mode():
        for _ in range(2):
            model(input_ids=inputs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iterations):
            model(input_ids=inputs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - start) / iterations


def evaluate(args, model, tokenizer, layers):
    case = args.case
    rank = args.rank
    if case in ("C", "D", "E") and not args.explicit_rank:
        manifest = json.loads((args.checkpoint_dir / "manifest.json").read_text())
        rank = max(manifest["ranks"])
    if case == "original":
        storage = original_storage(model, args.model_path, layers)
        config = None
    else:
        config = load_checkpoint(model, args.checkpoint_dir, case, args.backend, rank)
        storage = checkpoint_sizes(args.checkpoint_dir, config, case, rank)
        original_full = sum(path.stat().st_size for path in args.model_path.glob("*.safetensors"))
        routed_original = 2 * storage["routed_weight_count"]
        if original_full:
            estimated_full = original_full - routed_original + storage["actual_checkpoint_bytes"]
            storage.update({"original_model_checkpoint_bytes": original_full,
                            "estimated_full_model_checkpoint_bytes": estimated_full,
                            "whole_model_storage_reduction": 1 - estimated_full / original_full,
                            "expert_compression_ratio": routed_original / storage["actual_checkpoint_bytes"]})
    case_dir = args.output_dir / case / (f"rank_{rank}" if case in ("C", "D", "E") else "")
    case_dir.mkdir(parents=True, exist_ok=True)
    latency_ms = inference_latency(model, tokenizer)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = evaluate_fewshot(model, tokenizer, args.task, 0,
        eval_batch_size=args.eval_batch_size, output_path=str(case_dir / "lm_eval.txt"),
        limit=args.eval_limit or None)
    elapsed = time.perf_counter() - started
    summary = report_eval_summary(result, args.task, str(case_dir / "lm_eval.txt"),
                                  header=f"Activation bundle {case}")
    runtime = _resident(model) if config else {}
    metrics = {"case": case, "rank": rank if case in ("C", "D", "E") else 0,
               "request_signature": evaluation_signature(args, case, rank),
               "task": args.task, "eval_limit": args.eval_limit,
               "eval_batch_size": args.eval_batch_size, "backend": args.backend,
               "evaluation_wall_seconds": elapsed, "task_summary": summary,
               "inference_latency_ms_per_forward": latency_ms,
               "task_results": result.get("results", {}), "storage": storage,
               "runtime": runtime,
               "gpu_process_allocated_bytes": [torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())],
               "gpu_process_peak_allocated_bytes": [torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]}
    atomic_json(case_dir / "eval_metrics.json", metrics)
    report(args)
    print(f"[eval] saved {case_dir / 'eval_metrics.json'}", flush=True)


def offline_spectrum_plots(rows, checkpoint_dir, layers, rank, plot_dir):
    """Compare the three residual geometries, overall and per projection."""
    labels = ("aligned_residual", "rotation_correction", "original_residual")
    buckets = {}
    by_layer = {}
    for row in rows:
        if row.get("case") == "E" and int(row["rank"]) == rank:
            by_layer.setdefault(int(row["layer"]), []).append(row)
    for layer in layers:
        path = checkpoint_dir / f"spectrum_layer_{layer}.npz"
        if not path.is_file():
            continue
        with np.load(path) as spectra:
            for row in by_layer.get(layer, ()):
                projection, expert = row["projection"], int(row["expert"])
                for label in labels:
                    for kind in ("ordinary", "activation"):
                        name = f"{projection}_{expert}_{label}_{kind}_r{rank}"
                        if name not in spectra:
                            continue
                        values = spectra[name].astype(np.float64)
                        source = float(row[f"{label}_{kind}_source_energy"])
                        for group in ("all", projection):
                            buckets.setdefault((group, kind, label), []).append(
                                (values, source))
    if not buckets:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_dir.mkdir(exist_ok=True)
    for group in ("all", *KEYS):
        for kind in ("ordinary", "activation"):
            for cumulative in (False, True):
                fig, ax = plt.subplots(figsize=(8, 5))
                for label in labels:
                    arrays = buckets.get((group, kind, label), ())
                    if not arrays:
                        continue
                    size = min(len(values) for values, _ in arrays)
                    if cumulative:
                        curve = np.mean(np.stack([
                            np.cumsum(values[:size] ** 2) / max(source, 1e-30)
                            for values, source in arrays]), axis=0)
                    else:
                        curve = np.mean(np.stack([values[:size] for values, _ in arrays]), axis=0)
                    ax.plot(np.arange(1, size + 1), curve, label=label.replace("_", " "))
                if not cumulative:
                    ax.set_yscale("log")
                ax.set(xlabel="Rank", ylabel=("Cumulative energy retention" if cumulative
                                              else "Singular value"),
                       title=f"Offline GPA residuals: {group} ({kind})")
                ax.legend()
                fig.tight_layout()
                suffix = "cumulative_energy" if cumulative else "spectrum"
                fig.savefig(plot_dir / f"offline_residual_{group}_{kind}_{suffix}.png", dpi=160)
                plt.close(fig)


def report(args):
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    manifest = args.checkpoint_dir / "manifest.json"
    config = json.loads(manifest.read_text()) if manifest.exists() else None
    all_rows = []
    if config:
        for layer in config["layers"]:
            path = args.checkpoint_dir / f"per_expert_layer_{layer}.csv"
            if path.exists():
                with path.open(newline="") as handle:
                    all_rows.extend(csv.DictReader(handle))
        if all_rows:
            columns = dict.fromkeys(name for row in all_rows for name in row)
            save_csv(out / "per_expert.csv", [{key: row.get(key) for key in columns} for row in all_rows])
            grouped = {}
            fields = ("pre_bundle_bit_agreement", "bit_preservation", "base_weight_relative_error",
                      "base_activation_loss", "residual_weight_ratio", "residual_activation_ratio",
                      "activation_loss", "heldout_activation_loss",
                      "activation_relative_l2_error", "heldout_relative_l2_error",
                      "weight_relative_error", "svd_energy", "theoretical_tail_error",
                      "activation_svd_absolute_tail_error_fro",
                      "accepted_flip_ratio", "matrix_cosine_before", "matrix_cosine_after",
                      "row_cosine_before", "row_cosine_after",
                      "row_cosine_p10_before", "row_cosine_p50_before", "row_cosine_p90_before",
                      "row_cosine_p10_after", "row_cosine_p50_after", "row_cosine_p90_after",
                      "pairwise_bit_agreement_before", "pairwise_bit_agreement_after",
                      "majority_bit_preservation_before", "majority_bit_preservation_after",
                      "unanimous_bit_ratio_before", "unanimous_bit_ratio_after",
                      "conflicting_bit_ratio_before", "conflicting_bit_ratio_after",
                      "alignment_iterations", "alignment_gpa_loss",
                      "alignment_activation_loss", "alignment_initial_activation_loss",
                      "alignment_fp_center_weight_loss",
                      "alignment_fp_center_calibration_activation_loss",
                      "alignment_fp_center_heldout_activation_loss",
                      "alignment_fp_center_calibration_activation_error_fro",
                      "alignment_fp_center_heldout_activation_error_fro",
                      "gpa_polar_fallback_count", "gpa_zero_token_fallback_count",
                      "gpa_fitting_wall_seconds", "gpa_cache_load_wall_seconds",
                      "gpa_auto_objective_gap", "gpa_auto_aligned_relative_gap",
                      "gpa_qdwh_fallback_count",
                      "alignment_orthogonality_max_abs", "alignment_roundtrip_weight_rel_l2",
                      "alignment_norm_relative_error", "alignment_wall_seconds",
                      "alignment_butterfly_depth", "alignment_butterfly_angle_count",
                      "alignment_angle_storage_bytes",
                      "alignment_butterfly_initial_loss", "alignment_butterfly_best_loss",
                      "alignment_butterfly_initial_cosine", "alignment_butterfly_best_cosine",
                      "alignment_butterfly_optimization_seconds",
                      "alignment_orthogonality_rel_fro",
                      "alignment_frobenius_norm_preservation_error",
                      "alignment_singular_value_preservation_error",
                      "weight_relative_error_original",
                      "calibration_relative_l2_error_original",
                      "heldout_relative_l2_error_original",
                      "bit_preservation_before_refinement",
                      "bit_preservation_after_refinement",
                      *(f"{name}_energy_rank_{rank}" for name in
                        ("ordinary_svd", "activation_svd") for rank in
                        (32, 64, 128, 256, 512, 1024)))
            fields = tuple(dict.fromkeys((*fields, *(
                name for row in all_rows for name in row
                if name not in LOCO_EXECUTION_LABELS and
                (name.startswith(("aligned_residual_", "rotation_correction_", "original_residual_", "loco_"))
                 or name in ("weight_error_fro", "activation_error_fro", "base_weight_error_fro"))))))
            for row in all_rows:
                key = (row["case"], int(row["rank"]))
                grouped.setdefault(key, []).append(row)
            aggregate = []
            for (case, rank), subset in sorted(grouped.items()):
                item = {"case": case, "rank": rank, "matrix_count": len(subset)}
                for field in fields:
                    values = [float(row[field]) for row in subset if row.get(field) not in (None, "", "None")]
                    if values:
                        item[f"mean_{field}"] = sum(values) / len(values)
                aggregate.append(item)
            atomic_json(out / "analysis_summary.json", aggregate)
            by_projection = []
            for (case, rank), subset in sorted(grouped.items()):
                for projection in sorted({row["projection"] for row in subset}):
                    selected = [row for row in subset if row["projection"] == projection]
                    item = {"case": case, "rank": rank, "projection": projection,
                            "matrix_count": len(selected)}
                    for field in fields:
                        values = [float(row[field]) for row in selected if row.get(field) not in (None, "", "None")]
                        if values:
                            item[f"mean_{field}"] = sum(values) / len(values)
                    by_projection.append(item)
            atomic_json(out / "analysis_summary_by_projection.json", by_projection)
            loco_rows = [row for row in all_rows if row.get("loco_base_cosine") not in (None, "")]
            for filename, dimensions in (("loco_by_group.csv", ("layer", "projection", "group", "rank")),
                                         ("loco_by_layer.csv", ("layer", "rank"))):
                groups = {}
                for row in loco_rows:
                    key = tuple(row[name] for name in dimensions)
                    groups.setdefault(key, []).append(row)
                if not groups:
                    continue
                summaries = []
                for key, rows in groups.items():
                    summary = dict(zip(dimensions, key, strict=True), matrix_count=len(rows))
                    for field in fields:
                        values = [float(row[field]) for row in rows if row.get(field) not in (None, "", "None")]
                        if values:
                            summary[f"mean_{field}"] = sum(values) / len(values)
                    group_rows = {(row["projection"], row["group"]): row for row in rows}
                    for field in LOCO_EXECUTION_LABELS:
                        modes = sorted({row[field] for row in group_rows.values() if row.get(field)})
                        if modes:
                            summary[field] = ",".join(modes)
                    for field in ("candidate_flips", "accepted_flips", "loco_committed_flips",
                                  "loco_refine_rollback_count", "loco_bit_refine_rollback_count"):
                        counts = [int(row[field]) for row in group_rows.values()
                                  if row.get(field) not in (None, "", "None")]
                        if counts:
                            summary[field] = sum(counts)
                    summaries.append(summary)
                names = dict.fromkeys(name for row in summaries for name in row)
                save_csv(out / filename, [{name: row.get(name) for name in names} for row in summaries])
            if getattr(args, "loco_baseline_dir", None):
                _report_loco_comparison(args.loco_baseline_dir, config, all_rows, out)
            spectrum_paths = [args.checkpoint_dir / f"spectrum_layer_{layer}.npz"
                              for layer in config["layers"]]
            plot_dir = out / "plots"
            plot_paths = [plot_dir / "spectrum.png", plot_dir / "cumulative_energy.png"]
            refresh_plots = (any(not path.exists() for path in plot_paths) or
                             any(path.exists() and path.stat().st_mtime >
                                 min(plot.stat().st_mtime for plot in plot_paths if plot.exists())
                                 for path in spectrum_paths))
            spectra = {}
            if refresh_plots:
                source_energies = {row["spectrum_file"]:
                                   float(row["spectrum_source_energy"])
                                   for row in all_rows if row.get("spectrum_file") and
                                   row.get("spectrum_source_energy") not in (None, "")}
                for path in spectrum_paths:
                    if not path.exists():
                        continue
                    with np.load(path) as data:
                        for name in data.files:
                            case = name.split("_")[-1]
                            if name.endswith(f"_E_r{max(config['ranks'])}"):
                                case = "E"
                            if case in ("C", "D", "E"):
                                values = data[name].astype(np.float64)
                                energy = values ** 2
                                denominator = source_energies.get(f"{path.name}:{name}", energy.sum())
                                spectra.setdefault(case, []).append(energy / max(denominator, 1e-30))
            if spectra:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                plot_dir.mkdir(exist_ok=True)
                for filename, cumulative in (("spectrum.png", False),
                                             ("cumulative_energy.png", True)):
                    fig, ax = plt.subplots(figsize=(8, 5))
                    for case, arrays in spectra.items():
                        size = min(map(len, arrays))
                        mean = np.mean(np.stack([a[:size] for a in arrays]), axis=0)
                        ax.plot(np.arange(1, size + 1), mean.cumsum() if cumulative else mean,
                                label=case)
                    if not cumulative:
                        ax.set_yscale("log")
                    ax.set_xlabel("Rank")
                    ax.set_ylabel("Fraction of full residual energy" if cumulative
                                  else "Singular energy / full residual energy")
                    if config["svd_method"] == "randomized":
                        ax.set_title("Randomized truncated spectrum estimate")
                    ax.legend()
                    fig.tight_layout()
                    fig.savefig(plot_dir / filename, dpi=160)
                    plt.close(fig)
            if config.get("offline_gpa"):
                offline_spectrum_plots(all_rows, args.checkpoint_dir, config["layers"],
                                       max(config["ranks"]), plot_dir)
    summary_rows = []
    paths = ([out / case / "eval_metrics.json" for case in ("original", "A", "B")] +
             [out / case / f"rank_{rank}" / "eval_metrics.json"
              for case in ("C", "D", "E") for rank in
              (config["ranks"] if config else args.ranks)])
    for path in paths:
        if not path.exists():
            continue
        metrics = json.loads(path.read_text())
        case = metrics["case"]
        task_summary = metrics["task_summary"]
        row = {"case": case, "rank": metrics.get("rank", 0),
               "average_accuracy": task_summary["avg"],
               "average_acc_norm": task_summary["avg_norm"],
               "evaluation_wall_seconds": metrics["evaluation_wall_seconds"],
               "inference_latency_ms_per_forward": metrics.get(
                   "inference_latency_ms_per_forward")}
        for task, acc, norm in task_summary["tasks"]:
            row[f"{task}_acc"] = acc
            row[f"{task}_acc_norm"] = norm
        row.update(metrics["storage"])
        summary_rows.append(row)
    if summary_rows:
        fields = list(dict.fromkeys(key for row in summary_rows for key in row))
        save_csv(out / "summary.csv", [{key: row.get(key) for key in fields}
                                        for row in summary_rows])
        atomic_json(out / "summary.json", summary_rows)
    lines = ["# Activation-aware QJL binary bundling", "",
             f"Checkpoint: `{args.checkpoint_dir}`", "",
             f"Calibrated layer count: {len(config['layers']) if config else 0}", "",
             f"Per-expert records: {len(all_rows)}", ""]
    if config:
        total_seconds = 0.
        peaks, reserved_peaks = [], []
        execution_layers = []
        svd_counts = {}
        cpu_peaks = []
        cache_bytes = 0
        stage_totals = {}
        for layer in config["layers"]:
            path = args.checkpoint_dir / f"compression_layer_{layer}.json"
            if path.exists():
                item = json.loads(path.read_text())
                total_seconds += item["wall_seconds"]
                peaks.extend(item["gpu_peak_allocated_bytes"])
                reserved_peaks.extend(item.get("gpu_peak_reserved_bytes", []))
                if "loco_execution" in item:
                    execution_layers.append({"layer": layer, **item["loco_execution"]})
                cpu_peaks.append(item.get("cpu_peak_rss_bytes", 0))
                cache_bytes += item.get("covariance_cache_bytes", 0)
                if "loco_fitting_seconds" in item:
                    stage_totals["loco_fitting_seconds"] = stage_totals.get("loco_fitting_seconds", 0.) + item["loco_fitting_seconds"]
                stage_totals["checkpoint_io_seconds"] = (
                    stage_totals.get("checkpoint_io_seconds", 0.) +
                    item.get("checkpoint_io_seconds", 0.))
                for name, value in item.get("svd_calls", {}).items():
                    svd_counts[name] = svd_counts.get(name, 0) + value
                for name, value in item.get("stages", {}).items():
                    totals = svd_counts if name.endswith("_calls") else stage_totals
                    totals[name] = totals.get(name, 0) + value
        calibration_profile_path = args.cache_dir / "calibration_profile.json"
        calibration_profile = (json.loads(calibration_profile_path.read_text())
                               if calibration_profile_path.exists() else None)
        exclusive_stages = dict(stage_totals)
        # These are inclusive timers or aliases. Keep them separately so the
        # stage breakdown can be summed without counting child work twice.
        for parent, children in {
            "alignment_seconds": ("alignment_diagnostics_seconds", "gpa_fitting_seconds"),
            "covariance_eigendecomposition_and_projection_seconds": (
                "covariance_transformation_seconds", "covariance_eigendecomposition_seconds"),
            "residual_reoptimization_seconds": ("svd_E_seconds",),
        }.items():
            if parent in exclusive_stages:
                exclusive_stages[parent] = max(0., exclusive_stages[parent] -
                                               sum(stage_totals.get(child, 0.) for child in children))
        exclusive_stages.pop("activation_aware_residual_svd_seconds", None)
        atomic_json(out / "stage_profile.json", {"calibration": calibration_profile,
                    "compression_stage_seconds": exclusive_stages,
                    "compression_svd_calls": svd_counts,
                    "loco_layers": execution_layers,
                    "compression_inclusive_stage_seconds": stage_totals,
                    "compression_wall_seconds": total_seconds,
                    "compression_peak_gpu_bytes": max(peaks, default=0),
                    "compression_peak_gpu_reserved_bytes": max(reserved_peaks, default=0),
                    "compression_peak_cpu_rss_bytes": max(cpu_peaks, default=0),
                    "selected_covariance_cache_bytes": cache_bytes})
        if total_seconds:
            lines += [f"Compression time across completed layers: {total_seconds:.1f} s.",
                      f"Peak GPU allocation during compression: {max(peaks, default=0)} bytes.",
                      f"Peak GPU reserved during compression: {max(reserved_peaks, default=0)} bytes.",
                      f"Peak CPU RSS during compression: {max(cpu_peaks, default=0)} bytes.",
                      f"Selected covariance cache bytes: {cache_bytes}.", ""]
        if calibration_profile:
            lines += [f"Calibration backend: {calibration_profile['backend']}.",
                      f"Calibration cache bytes: {calibration_profile.get('cache_bytes', 0)}.", ""]
        if exclusive_stages:
            lines += ["| Compression stage | Seconds |", "|---|---:|"]
            lines += [f"| {name} | {seconds:.3f} |"
                      for name, seconds in sorted(exclusive_stages.items())]
            lines += [""]
    if summary_rows:
        lines += ["| Case | Mean accuracy | Mean acc_norm | Checkpoint bytes | BPW |",
                  "|---|---:|---:|---:|---:|"]
        for row in summary_rows:
            lines.append(f"| {row['case']} | {row['average_accuracy']:.4f} | "
                         f"{row['average_acc_norm']:.4f} | {row['actual_checkpoint_bytes']} | "
                         f"{row['effective_bpw']:.3f} |")
    else:
        lines += ["Evaluation has not been run."]
    if config and config.get("cases") == ["E"]:
        components = ("alignment rotations (no residual correction)"
                      if config.get("ranks") == [0] and not config.get("offline_gpa") else
                      "and original-space low-rank factors (no rotations)"
                      if config.get("offline_gpa") else
                      "alignment rotations, and low-rank factors")
        lines += ["", "Case E stores refined shared packed sketches, expert scales, "
                  f"{components}. Intermediate B/D "
                  "checkpoints are not saved. Calibration cache bytes are excluded "
                  "from inference checkpoint bytes. Original checkpoint bytes count "
                  "the whole BF16 model, while compressed checkpoint bytes count "
                  "routed weights of selected layers.", ""]
        if config.get("alignment") == "loco" or any("loco_base_cosine" in row for row in all_rows):
            lines += ["LoCO base metrics use the stored binary base and fitted row scale. "
                      "Final metrics also include the BF16 residual. "
                      "Held-out projection errors use routed input covariances. "
                      "SwiGLU errors use a shared cache of the first 128 valid routed inputs per expert.",
                      "Spectrum retention is relative to residual energy. Normalized tail energy is "
                      "relative to the original weight or routed activation energy. "
                      "Group, projection and global summaries use arithmetic means of available expert rows.",
                      "Rotation factors are shared on disk across residual ranks. Per-variant BPW charges "
                      "the actual rotation shard and the selected base and factor shards once.", ""]
    else:
        lines += ["", "A and B contain packed group sketches and expert scales only. "
                  "C and D use B's base; E uses a refined code. Calibration cache bytes "
                  "are excluded from inference checkpoint bytes. Original checkpoint "
                  "bytes count the whole BF16 model, while compressed checkpoint bytes "
                  "count routed weights of selected layers.", ""]
    (out / "REPORT.md").write_text("\n".join(lines))


def _report_loco_comparison(baseline, config, rows, output):
    baseline_config = json.loads((baseline / "checkpoint" / "manifest.json").read_text())
    wanted = {key: value for key, value in config.items()
              if key not in ("alignment", "loco", "loco_model_identity")}
    if config.get("alignment") != "loco" or baseline_config != wanted:
        raise ValueError("LoCO comparison requires the same Case E configuration with rotation rank zero")
    fields = ("pairwise_bit_agreement_after", "loco_base_cosine", "loco_base_weight_relative_l2",
              "loco_base_calibration_relative_l2", "loco_base_heldout_projection_relative_l2",
              "loco_final_heldout_projection_relative_l2", "loco_base_heldout_ffn_relative_l2",
              "loco_final_heldout_ffn_relative_l2", "loco_residual_weight_ratio",
              "loco_residual_activation_ratio", "loco_residual_reconstruction_relative_l2",
              *(f"loco_refined_activation_normalized_tail_rank_{rank}" for rank in loco.SPECTRUM_RANKS))

    def key(row):
        return tuple(row[name] for name in ("layer", "projection", "expert", "rank"))

    with (baseline / "per_expert.csv").open(newline="") as handle:
        control = {key(row): row for row in csv.DictReader(handle)}
    if not control or "loco_base_weight_relative_l2" not in next(iter(control.values())):
        raise ValueError("generate the baseline diagnostics with --alignment loco --rotation-rank 0")
    if set(control) != {key(row) for row in rows}:
        raise ValueError("LoCO comparison requires the same layers, ranks and experts in both reports")
    values = {}
    for row in rows:
        other = control[key(row)]
        if row["group"] != other["group"] or row.get("loco_heldout_ffn_tokens", "") != other.get(
                "loco_heldout_ffn_tokens", ""):
            raise ValueError("LoCO comparison group assignment or held-out sample counts differ")
        for field in fields:
            if row.get(field) not in (None, "", "None") and other.get(field) not in (None, "", "None"):
                pair = float(other[field]), float(row[field])
                for projection in (row["projection"], "all"):
                    values.setdefault((int(row["rank"]), projection, field), []).append(pair)
    comparisons = []
    for (rank, projection, field), pairs in sorted(values.items()):
        baseline_mean = sum(p[0] for p in pairs) / len(pairs)
        loco_mean = sum(p[1] for p in pairs) / len(pairs)
        comparisons.append(dict(residual_rank=rank, projection=projection, metric=field,
            count=len(pairs), baseline=baseline_mean, loco=loco_mean, delta=loco_mean - baseline_mean))
    save_csv(output / "loco_vs_identity.csv", comparisons)


def _execution_device_option(requested):
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but unavailable. Check the NVIDIA driver and PyTorch installation.")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


def main(argv=None):
    args = arguments(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if not args.gpa_only:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "report":
        manifest = args.checkpoint_dir / "manifest.json"
        if manifest.exists():
            config = json.loads(manifest.read_text())
            if (config.get("alignment", False) != _checkpoint_alignment(args) or
                    config.get("offline_gpa", False) != args.offline_gpa or
                    (args.alignment is True and config.get("alignment_block_size") !=
                     args.alignment_block_size) or
                    (args.alignment is True and any((
                        config.get("gpa_solver", "legacy") != args.gpa_solver,
                        config.get("gpa_objective", "weight") != args.gpa_objective,
                        config.get("gpa_svd_driver", "gesvdj") != args.gpa_svd_driver,
                        config.get("gpa_polar_backend", "svd") != args.gpa_polar_backend))) or
                    (args.alignment == "butterfly" and not
                     _butterfly_flags_match(config, args)) or
                    (_checkpoint_alignment(args) == "loco" and not _loco_flags_match(config, args))):
                raise ValueError("report alignment flags do not match checkpoint manifest")
        report(args)
        return
    if args.mode == "eval" and args.case != "original":
        config = json.loads((args.checkpoint_dir / "manifest.json").read_text())
        if (args.case == "E" and config.get("case_e_scale_convention") !=
                CASE_E_SCALE_CONVENTION):
            raise ValueError("Case E checkpoint uses the old QJL scaling convention; "
                             "recompress into a new checkpoint directory")
        if (config.get("alignment", False) != _checkpoint_alignment(args) or
                config.get("offline_gpa", False) != args.offline_gpa or
                (args.alignment is True and
                 config.get("alignment_block_size") != args.alignment_block_size) or
                (args.alignment is True and any((
                    config.get("gpa_solver", "legacy") != args.gpa_solver,
                    config.get("gpa_objective", "weight") != args.gpa_objective,
                    config.get("gpa_svd_driver", "gesvdj") != args.gpa_svd_driver,
                    config.get("gpa_polar_backend", "svd") != args.gpa_polar_backend))) or
                (args.alignment == "butterfly" and not
                 _butterfly_flags_match(config, args)) or
                (_checkpoint_alignment(args) == "loco" and not _loco_flags_match(config, args))):
            raise ValueError("evaluation alignment flags do not match checkpoint manifest")
    args.model_path = ensure_model_snapshot(args.model_path)
    args.model_spec = model_spec_from_path(args.model_path)
    if not args.spectrum_layers_explicit:
        n_layers = args.model_spec["num_layers"]
        args.spectrum_layers = sorted({0, n_layers // 2, n_layers - 1})
    if args.model_spec["num_experts"] % args.group_size:
        raise ValueError(f"group size {args.group_size} does not divide "
                         f"{args.model_spec['num_experts']} routed experts")
    if args.mode == "eval" and args.case != "original":
        if config.get("model_path") != str(args.model_path.resolve()):
            raise ValueError("checkpoint model path differs from requested model")
        source = config.get("calibration_source") or {}
        if source.get("model_identity") is not None and source["model_identity"] != _model_identity(args.model_path):
            raise ValueError("checkpoint model revision differs from requested model")
        if config.get("alignment") == "loco" and config["loco_model_identity"] != _model_identity(args.model_path):
            raise ValueError("LoCO checkpoint model revision differs from requested model")
        if config.get("architecture") != _architecture(args).get("architecture"):
            raise ValueError("checkpoint model architecture differs from requested model")
    if args.mode == "sweep":
        cache_manifest = args.cache_dir / "calibration_manifest.json"
        if args.calibration_jsonl is None and cache_manifest.exists():
            cached = json.loads(cache_manifest.read_text())
            paths = [Path(cached[f"{split}_jsonl"]) for split in ("calibration", "heldout")]
            if all(path.is_file() for path in paths):
                args.calibration_jsonl, args.heldout_jsonl = paths
        if args.calibration_jsonl is None and not cache_manifest.exists():
            prepare_default_texts(args)
        cache_ready = cache_complete(args, select(args.layers, args.model_spec["num_layers"]))
        # Separate processes release all GPU allocations between cases.
        import subprocess
        common = [sys.executable, str(Path(__file__).resolve()), "--model-path", str(args.model_path),
                  "--output-dir", str(args.output_dir), "--checkpoint-dir", str(args.checkpoint_dir),
                  "--cache-dir", str(args.cache_dir), "--layers", args.layers,
                  "--gpu-memory-fraction", str(args.gpu_memory_fraction),
                  "--qjl-d-factor", str(args.qjl_d_factor), "--group-size", str(args.group_size),
                  "--pairing", args.pairing, "--ranks", ",".join(map(str, args.ranks)),
                  "--projection-seed", str(args.projection_seed), "--pairing-seed", str(args.pairing_seed),
                  "--bundle-seed", str(args.bundle_seed), "--ridge", str(args.ridge),
                  "--svd-method", args.svd_method,
                  "--svd-oversample", str(args.svd_oversample),
                  "--svd-niter", str(args.svd_niter), "--svd-seed", str(args.svd_seed),
                  "--row-chunk", str(args.row_chunk),
                  "--refine-row-chunk", str(args.refine_row_chunk),
                  "--refine-sweeps", str(args.refine_sweeps), "--refine-block", str(args.refine_block),
                  "--task", args.task, "--eval-limit", str(args.eval_limit),
                  "--eval-batch-size", str(args.eval_batch_size), "--backend", args.backend,
                  "--cases", ",".join(args.cases),
                  "--diagnostics", args.diagnostics,
                  "--calibration-backend", args.calibration_backend,
                  "--hidden-cache", args.hidden_cache,
                  "--calibration-device", args.calibration_device, "--device", args.device,
                  "--loco-layer-residency", args.loco_layer_residency,
                  "--loco-memory-mode", args.loco_memory_mode,
                  "--loco-expert-chunk-size", str(args.loco_expert_chunk_size)]
        if args.alignment is True:
            common += ["--alignment", "True", "--alignment_block_size", str(args.alignment_block_size)]
            common += ["--gpa-solver", args.gpa_solver, "--gpa-svd-driver", args.gpa_svd_driver,
                       "--gpa-polar-backend", args.gpa_polar_backend,
                       "--gpa-objective", args.gpa_objective]
            if args.gpa_cache_dir:
                common += ["--gpa-cache-dir", str(args.gpa_cache_dir)]
            if args.offline_gpa:
                common += ["--offline-gpa", "True"]
        elif args.alignment == "butterfly":
            common += ["--alignment", "butterfly", "--butterfly_depth",
                       str(args.butterfly_depth), "--butterfly_steps",
                       str(args.butterfly_steps), "--butterfly_lr", str(args.butterfly_lr),
                       "--butterfly-patience", str(args.butterfly_patience),
                       "--butterfly-improvement-tol", str(args.butterfly_improvement_tol),
                       "--butterfly-optimizer", args.butterfly_optimizer,
                       "--butterfly-max-sweeps", str(args.butterfly_max_sweeps),
                       "--butterfly-sweep-tol", str(args.butterfly_sweep_tol)]
            if not args.butterfly_early_stopping:
                common.append("--no-butterfly-early-stopping")
        elif args.alignment == "loco":
            common += ["--alignment", "loco", "--loco-cache-dir", str(args.loco_cache_dir)]
            for name, value in _loco_options(args).items():
                common += [_loco_flag(name), str(value)]
        common += ["--spectrum-analysis", args.spectrum_analysis,
                   "--spectrum-layers", ",".join(map(str, args.spectrum_layers))]
        if not args.length_bucketing:
            common.append("--no-length-bucketing")
        if args.profile:
            common.append("--profile")
        if args.calibration_jsonl is not None:
            common += ["--calibration-jsonl", str(args.calibration_jsonl)]
        if args.heldout_jsonl is not None:
            common += ["--heldout-jsonl", str(args.heldout_jsonl)]
        common += ["--calibration-size", str(args.calibration_size),
                   "--heldout-size", str(args.heldout_size),
                   "--calibration-batch-size", str(args.calibration_batch_size),
                   "--max-length", str(args.max_length)]
        if args.refine_all_bits:
            common.append("--refine-all-bits")
        if args.resume:
            common.append("--resume")
        if not cache_ready:
            if args.calibration_jsonl is None or args.heldout_jsonl is None:
                raise FileNotFoundError("calibration cache missing; pass both JSONL paths or run calibrate")
            subprocess.run(common + ["--mode", "calibrate"], check=True)
        subprocess.run(common + ["--mode", "compress"], check=True)
        if not args.skip_eval:
            for case in args.cases:
                ranks = args.ranks if case in ("C", "D", "E") else [0]
                for rank in ranks:
                    if args.resume and completed_eval_matches(args, case, rank):
                        print(f"[eval] compatible result reused: {eval_result_path(args, case, rank)}", flush=True)
                        continue
                    subprocess.run(common + ["--mode", "eval", "--case", case,
                                             "--rank", str(rank)], check=True)
        subprocess.run(common + ["--mode", "report"], check=True)
        return
    if args.mode == "calibrate":
        cache_manifest = args.cache_dir / "calibration_manifest.json"
        if args.calibration_jsonl is None and cache_manifest.exists():
            cached = json.loads(cache_manifest.read_text())
            paths = [Path(cached[f"{split}_jsonl"]) for split in ("calibration", "heldout")]
            if all(path.is_file() for path in paths):
                args.calibration_jsonl, args.heldout_jsonl = paths
        if args.calibration_jsonl is None:
            prepare_default_texts(args)
        selected = select(args.layers, args.model_spec["num_layers"])
        if args.resume and cache_complete(args, selected) and not _pending_loco_probes(args, selected):
            print("[calibrate] compatible covariance cache reused", flush=True)
            return
    if args.mode == "eval" and args.resume:
        rank = args.rank
        if args.case in ("C", "D", "E") and not args.explicit_rank:
            rank = max(json.loads((args.checkpoint_dir / "manifest.json").read_text())["ranks"])
        if completed_eval_matches(args, args.case, rank):
            print(f"[eval] compatible result reused: {eval_result_path(args, args.case, rank)}",
                  flush=True)
            return
    if args.gpa_only and args.gpa_objective == "activation-simple":
        if not cache_complete(args, select(args.layers, args.model_spec["num_layers"])):
            raise FileNotFoundError("compatible calibration covariance shards are required for activation-simple GPA-only")
    incomplete_layers = None
    if args.mode == "compress" and not args.gpa_only:
        selected = select(args.layers, args.model_spec["num_layers"])
        if not cache_complete(args, selected):
            raise FileNotFoundError("compatible calibration and held-out covariance shards are required")
        if args.resume and _checkpoint_alignment(args) == "loco":
            manifest, config = _compression_manifest(args, selected)
            if manifest.is_file():
                incomplete_layers = [layer for layer in selected if not _completed_loco_layer(
                    _layer_paths(args.checkpoint_dir, layer, config), layer, config)]
                if not incomplete_layers:
                    print(f"[compress] {len(selected)} compatible LoCO layer checkpoints reused", flush=True)
                    report(args)
                    return
    if args.mode == "calibrate":
        _execution_device_option(args.calibration_device)
        args.staged_calibration = True
        model, tokenizer = load_model(args.model_path, args.gpu_memory_fraction, device_map="cpu")
    else:
        _execution_device_option(args.device)
        args.staged_compression = args.mode == "compress" and args.alignment == "loco"
        cpu_storage = args.device == "cpu" or args.staged_compression
        if cpu_storage:
            model, tokenizer = load_model(args.model_path, args.gpu_memory_fraction, device_map="cpu")
        else:
            model, tokenizer = load_model(args.model_path, args.gpu_memory_fraction)
    validate_model(model)
    layers = ([args.model_spec["num_layers"] // 2]
              if args.mode in ("alignment-study", "alignment-compare") and args.layers == "all" else
              select(args.layers, len(model.model.layers)))
    if args.mode == "alignment-study":
        alignment_study(args, model, layers)
        return
    if args.mode == "alignment-compare":
        alignment_compare(args, model, layers)
        return
    if args.gpa_only:
        cache_gpa(args, model, layers)
    elif args.mode == "calibrate":
        calibrate(args, model, tokenizer, layers)
    elif args.mode == "compress":
        probe_layers = layers if incomplete_layers is None else incomplete_layers
        if _pending_loco_probes(args, probe_layers):
            _restore_calibration_paths(args)
            calibration_args = argparse.Namespace(**vars(args))
            calibration_args.resume = True
            calibration_args.staged_calibration = True
            calibrate(calibration_args, model, tokenizer, layers, probe_layers=probe_layers)
        compress(args, model, layers)
    else:
        evaluate(args, model, tokenizer, layers)


if __name__ == "__main__":
    main()
