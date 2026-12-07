#!/usr/bin/env python3
"""Small, cache-free Case E comparison on one real Qwen expert group."""

import argparse
import copy
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from rescode.qjl.activation_alignment import rotate_covariance, rotate_rows
from rescode.qjl.activation_bundle_model import (compress_layer, unscaled_base)
from rescode.qjl.codebook_model import bank_for
from rescode.qjl.core import unpack_signs
from rescode.qjl.gpa_solvers import polar_factor

MODEL = Path("/home/jaewoo/models/Qwen1.5-MoE-A2.7B-Chat")
REVISION = "ec052fda178e241c7c443468d2fa1db6618996be"
EXPERTS = (0, 2, 22)  # A similarity group in the recorded layer-0 Gate run.
MODES = (("legacy", "legacy", "svd"),
         ("qr_svd", "qr-reduced", "svd"),
         ("qr_qdwh", "qr-reduced", "qdwh"),
         ("hybrid", "qr-hybrid", "qdwh"))
KEYS = ("gate", "up", "down")


def sample_texts(split, count):
    stream = load_dataset("wikitext", "wikitext-103-raw-v1", split=split,
                          streaming=True)
    texts = []
    for row in stream:
        value = row["text"].strip()
        if len(value) > 120:
            texts.append(value)
        if len(texts) == count:
            return texts
    raise RuntimeError(f"not enough Wikitext samples in {split}")


def capture_inputs(model, tokenizer, texts):
    class Captured(Exception):
        pass

    outputs = []

    def hook(_module, args):
        outputs.append(args[0].detach().reshape(-1, args[0].shape[-1]).cpu())
        raise Captured()

    handle = model.model.layers[0].mlp.register_forward_pre_hook(hook)
    try:
        for value in texts:
            tokens = tokenizer(value, return_tensors="pt", truncation=True,
                               max_length=192).to("cuda")
            with torch.no_grad():
                try:
                    model(**tokens)
                except Captured:
                    pass
    finally:
        handle.remove()
    return torch.cat(outputs).float().cuda()


def covariance(x):
    return x.T @ x / x.shape[0]


@torch.no_grad()
def expert_hidden(x, expert):
    gate = expert.gate_proj.weight.float()
    up = expert.up_proj.weight.float()
    return F.silu(x @ gate.T) * (x @ up.T)


@torch.no_grad()
def expert_output(x, matrices):
    gate, up, down = (matrices[key] for key in KEYS)
    return (F.silu(x @ gate.T) * (x @ up.T)) @ down.T


def reconstruct(factors, refined, banks, config, originals):
    effective, aligned, rotations = {}, {}, {}
    for key in KEYS:
        part = refined[256]["projections"][key]
        cols = originals[0][key].shape[1]
        g = bank_for(banks, cols, config["qjl_d_factor"],
                     config["projection_seed"]).get(cols, torch.device("cuda"))
        bits = unpack_signs(part["sketches"][0].cuda(), part["d"])
        base = unscaled_base(bits, g, qjl_correction=False)
        for local in range(len(EXPERTS)):
            q = part["rotations"].get(local)
            q = q.cuda() if q is not None else None
            scale = part["scales"][local].cuda().float()
            uv = factors["E"][256]["projections"][key][local]
            approximation = (scale[:, None] * base +
                             uv["u"].cuda().float() @ uv["v"].cuda().float())
            effective[local, key] = rotate_rows(approximation, q, inverse=True).cpu()
            aligned[local, key] = rotate_rows(originals[local][key], q).cpu()
            rotations[local, key] = q.cpu() if q is not None else None
    return effective, aligned, rotations


def rel_norm(numerator, denominator):
    return float(numerator.norm() / denominator.norm().clamp_min(1e-30))


@torch.no_grad()
def polar_comparison(originals):
    comparison = {}
    for key in ("gate", "down"):
        z = torch.stack([F.normalize(expert[key], dim=1) for expert in originals])
        reduced = z.shape[-1] > z.shape[-2]
        if reduced:
            _, triangular = torch.linalg.qr(z.transpose(-1, -2), mode="complete")
            z = triangular[..., :z.shape[-2], :].transpose(-1, -2).contiguous()
        cross = z.transpose(-1, -2) @ z[0]
        factors = {}
        methods = {}
        for backend in ("svd", "qdwh"):
            q, metadata = polar_factor(cross, "gesvdj", backend)
            identity = torch.eye(q.shape[-1], device=q.device)
            methods[backend] = {
                "objective_sum": float((cross * q).sum()),
                "orthogonality_max": float(((q.transpose(-1, -2) @ q - identity)
                                            .norm(dim=(-1, -2)) / math.sqrt(q.shape[-1])).max()),
                "fallback_count": metadata["gpa_qdwh_fallback_count"],
                "qdwh_iterations": metadata.get("gpa_qdwh_iterations"),
            }
            factors[backend] = q
        comparison[key] = {
            "matrix_shape": list(cross.shape), "qr_reduced": reduced,
            "polar_relative_difference": rel_norm(factors["qdwh"] - factors["svd"],
                                                   factors["svd"]),
            **methods,
        }
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=MODEL)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/activation_bundle/gpa_hybrid_validation_layer0.json")
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    cal_texts = sample_texts("train", 4)
    held_texts = sample_texts("validation", 2)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map="cuda:0",
        low_cpu_mem_usage=True, trust_remote_code=True, attn_implementation="sdpa")
    model.eval()
    experts = [copy.deepcopy(model.model.layers[0].mlp.experts[i]).cpu()
               for i in EXPERTS]
    cal_x = capture_inputs(model, tokenizer, cal_texts)
    held_x = capture_inputs(model, tokenizer, held_texts)
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    block = nn.Module()
    block.experts = nn.ModuleList(experts).cuda()
    originals = [{key: getattr(expert, key + "_proj").weight.detach().float()
                  for key in KEYS} for expert in block.experts]
    polar = polar_comparison(originals)
    calibrations, heldout = {"experts": {}}, {"experts": {}}
    inputs = {}
    for local, expert in enumerate(block.experts):
        calibrations["experts"][local] = {}
        heldout["experts"][local] = {}
        for label, x in (("cal", cal_x), ("held", held_x)):
            hidden = expert_hidden(x, expert)
            inputs[local, label, "gate"] = x
            inputs[local, label, "up"] = x
            inputs[local, label, "down"] = hidden
            target = calibrations if label == "cal" else heldout
            for key in KEYS:
                value = inputs[local, label, key]
                target["experts"][local][key] = {
                    "covariance": covariance(value), "count": value.shape[0]}

    config = {"format": "activation-aware-qjl-group-v1", "layers": [0],
              "qjl_d_factor": 2., "rank": 256, "ranks": [256],
              "group_size": 3, "pairing": "similarity", "projection_seed": 0,
              "pairing_seed": 0, "bundle_seed": 0, "ridge": 1e-4,
              "svd_method": "exact", "refine_sweeps": 1, "refine_block": 32,
              "refine_row_chunk": 256, "conflict_only": True, "row_chunk": 64,
              "cases": ["E"], "alignment": True, "alignment_block_size": 2048,
              "offline_gpa": False, "diagnostics": "minimal",
              "spectrum_analysis": "none", "gpa_cache_dir": None}
    results, states = {}, {}
    for name, solver, backend in MODES:
        options = dict(config, gpa_solver=solver, gpa_svd_driver="gesvdj",
                       gpa_polar_backend=backend)
        banks, profile = {}, {}
        torch.cuda.synchronize()
        started = time.perf_counter()
        _, factors, refined, records, _ = compress_layer(
            block, 0, calibrations, options, banks, heldout, profile=profile)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        effective, aligned, rotations = reconstruct(factors, refined, banks,
                                                    options, originals)
        states[name] = (effective, aligned, rotations)
        by_projection = {}
        for key in KEYS:
            record = next(row for row in records if row["projection"] == key)
            orth = []
            for local in range(1, len(EXPERTS)):
                q = rotations[local, key][0, :originals[local][key].shape[1],
                                          :originals[local][key].shape[1]].float().cuda()
                identity = torch.eye(q.shape[0], device=q.device)
                orth.append(float((q.T @ q - identity).norm() / math.sqrt(q.shape[0])))
            by_projection[key] = {
                "gpa_objective": record["alignment_gpa_loss"],
                "gpa_iterations": record["alignment_iterations"],
                "gpa_converged": record["alignment_converged"],
                "q_stored_orthogonality_max": max(orth),
            }
        congruence = []
        for key in KEYS:
            q = rotations[1, key]
            x = inputs[1, "cal", key]
            direct = covariance(rotate_rows(x, q.cuda()))
            transformed = rotate_covariance(
                calibrations["experts"][1][key]["covariance"], q.cuda())
            congruence.append(rel_norm(direct - transformed, direct))
        results[name] = {
            "projections": by_projection,
            "gpa_fitting_seconds": profile["gpa_fitting_seconds"],
            "compression_seconds": elapsed,
            "covariance_congruence_max_relative_error": max(congruence),
        }
        print(name, results[name]["gpa_fitting_seconds"], flush=True)

    legacy_effective, legacy_aligned, _ = states["legacy"]
    legacy_outputs = [expert_output(held_x, {key: legacy_effective[local, key].cuda()
                                          for key in KEYS}) for local in range(len(EXPERTS))]
    true_outputs = [expert_output(held_x, originals[local])
                    for local in range(len(EXPERTS))]
    for name, (effective, aligned, _) in states.items():
        all_output = [expert_output(held_x, {key: effective[local, key].cuda()
                                            for key in KEYS}) for local in range(len(EXPERTS))]
        output_error = torch.cat([(a - b).flatten() for a, b in zip(all_output, true_outputs)])
        output_target = torch.cat([b.flatten() for b in true_outputs])
        output_legacy_delta = torch.cat([(a - b).flatten()
                                         for a, b in zip(all_output, legacy_outputs)])
        results[name]["ffn_output_relative_l2"] = rel_norm(output_error, output_target)
        results[name]["ffn_output_difference_from_legacy"] = rel_norm(
            output_legacy_delta, output_target)
        for key in KEYS:
            aligned_gaps, effective_gaps, error_cosines = [], [], []
            for local in range(len(EXPERTS)):
                original = originals[local][key]
                w = effective[local, key].cuda()
                old = legacy_effective[local, key].cuda()
                aligned_gaps.append(rel_norm(aligned[local, key].cuda() -
                                              legacy_aligned[local, key].cuda(),
                                              legacy_aligned[local, key].cuda()))
                x = inputs[local, "held", key]
                effective_gaps.append(rel_norm(x @ (w - old).T, x @ old.T))
                error_cosines.append(float(F.cosine_similarity(
                    (original - w).flatten(), (original - old).flatten(), dim=0)))
            results[name]["projections"][key].update({
                "aligned_wq_difference_from_legacy": sum(aligned_gaps) / len(aligned_gaps),
                "effective_weight_activation_l2_difference_from_legacy":
                    sum(effective_gaps) / len(effective_gaps),
                "reconstruction_error_cosine_with_legacy":
                    sum(error_cosines) / len(error_cosines),
            })

    report = {"model_revision": REVISION, "layer": 0, "experts": EXPERTS,
              "calibration_tokens": cal_x.shape[0], "heldout_tokens": held_x.shape[0],
              "calibration_text_sha256": hashlib.sha256("\n".join(cal_texts).encode()).hexdigest(),
              "heldout_text_sha256": hashlib.sha256("\n".join(held_texts).encode()).hexdigest(),
              "settings": config, "polar_comparison": polar, "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
