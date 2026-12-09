"""Global FP32 expert alignment, output clustering, and low-rank decomposition.

MC-SMoE's Hungarian weight matching is extended to SwiGLU by matching both
input projections and the output projection with one neuron permutation.
All metrics use weights as row samples for linear CKA.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import pdist

from .activation_alignment import block_gpa, right_rotate

PROJECTIONS = ("gate", "up", "down")


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def neuron_permutation(reference, target):
    """Match target neurons to reference (rows of gate/up, columns of down)."""
    rg, ru, rd = (reference[k].float() for k in PROJECTIONS)
    tg, tu, td = (target[k].float() for k in PROJECTIONS)
    score = rg @ tg.T + ru @ tu.T + rd.T @ td
    row, col = linear_sum_assignment(score.cpu().numpy(), maximize=True)
    if not np.array_equal(row, np.arange(score.shape[0])):
        raise RuntimeError("Hungarian assignment did not cover every neuron")
    return torch.from_numpy(col.copy()).long()


def permute_expert(weights, permutation):
    p = permutation.to(weights["gate"].device)
    return {"gate": weights["gate"].index_select(0, p),
            "up": weights["up"].index_select(0, p),
            "down": weights["down"].index_select(1, p)}


def expert_output(weights, x):
    return F.linear(F.silu(F.linear(x, weights["gate"])) *
                    F.linear(x, weights["up"]), weights["down"])


def align_layer(weights, method, block_size=256, solver="legacy", polar_backend="svd"):
    """Weights are expert -> projection -> tensor; return aligned weights and Q."""
    n = len(weights)
    if method == "none":
        return weights, {k: [None] * n for k in PROJECTIONS}, {"seconds": 0.0}
    device = weights[0]["gate"].device
    synchronize(device)
    start = time.perf_counter()
    if method == "permutation":
        permutations = [torch.arange(weights[0]["gate"].shape[0])]
        aligned = [weights[0]]
        for i in range(1, n):
            p = neuron_permutation(weights[0], weights[i])
            permutations.append(p)
            aligned.append(permute_expert(weights[i], p))
        rotations = {k: [None] * n for k in PROJECTIONS}
        metadata = {"permutations": permutations}
    elif method == "gpa":
        rotations, aligned, metadata = {}, [dict() for _ in weights], {}
        for key in PROJECTIONS:
            matrices = [item[key] for item in weights]
            size = matrices[0].shape[1] if block_size == 0 else block_size
            q, info = block_gpa(matrices, size, solver=solver,
                                polar_backend=polar_backend, objective="weight")
            rotations[key] = q
            for i, (w, rotation) in enumerate(zip(matrices, q)):
                aligned[i][key] = right_rotate(w, rotation)
            metadata[key] = info
    else:
        raise ValueError(f"unknown alignment: {method}")
    synchronize(device)
    metadata["seconds"] = time.perf_counter() - start
    return aligned, rotations, metadata


def group_experts(mean_outputs, target):
    """HC-SMoE all-expert mean outputs, Euclidean distance, average linkage."""
    x = torch.as_tensor(mean_outputs, dtype=torch.float32).cpu().numpy()
    if x.ndim != 2 or not 1 <= target <= len(x):
        raise ValueError("invalid expert output matrix or target group count")
    if target == len(x):
        return [[i] for i in range(len(x))]
    labels = cut_tree(linkage(pdist(x, metric="euclidean"), method="average"),
                      n_clusters=[target]).reshape(-1)
    groups = [[i for i in range(len(x)) if labels[i] == label]
              for label in dict.fromkeys(labels)]
    return sorted(groups, key=lambda g: g[0])


def weighted_base(weights, frequencies):
    """Zero frequency groups use an unweighted FP32 mean."""
    frequency = torch.as_tensor(frequencies, dtype=torch.float32,
                                device=weights[0].device)
    if float(frequency.sum()) == 0:
        frequency = torch.ones_like(frequency)
    return sum(w.float() * f for w, f in zip(weights, frequency)) / frequency.sum()


def decompose_group(weights, rotations, groups, frequencies, max_rank,
                    original_weights=None):
    """One exact SVD per nonsingleton residual, reused by every requested rank."""
    result = {"groups": groups, "bases": {}, "experts": {}, "spectra": {}}
    for key in PROJECTIONS:
        result["bases"][key] = {}
        result["spectra"][key] = {}
        for gid, group in enumerate(groups):
            if len(group) == 1:
                i = group[0]
                original = weights if original_weights is None else original_weights
                if original_weights is None and rotations[key][i] is not None:
                    original_weight = right_rotate(weights[i][key],
                        rotations[key][i].transpose(-1, -2))
                else:
                    original_weight = original[i][key]
                result["bases"][key][gid] = original_weight.float().cpu()
                result["experts"].setdefault(i, {})[key] = {
                    "group": gid, "singleton": True, "rotation": None,
                    "u": None, "v": None}
                continue
            base = weighted_base([weights[i][key] for i in group],
                                 [frequencies[i] for i in group])
            result["bases"][key][gid] = base.cpu()
            for i in group:
                residual = weights[i][key].float() - base
                u, s, vh = torch.linalg.svd(residual, full_matrices=False)
                r = min(max_rank, s.numel())
                result["experts"].setdefault(i, {})[key] = {
                    "group": gid, "singleton": False,
                    "rotation": None if rotations[key][i] is None else rotations[key][i].cpu(),
                    "u": (u[:, :r] * s[:r]).to(torch.bfloat16).cpu(),
                    "v": vh[:r].to(torch.bfloat16).cpu()}
                result["spectra"][key][i] = s.cpu().numpy()
    return result


def reconstruct_projection(state, key, expert, rank, *, dtype=torch.float32, device="cpu"):
    part = state["experts"][expert][key]
    w = state["bases"][key][part["group"]].to(device=device, dtype=torch.float32).clone()
    if not part["singleton"] and rank:
        u, v = part["u"][:, :rank].to(device=device, dtype=torch.float32), part["v"][:rank].to(device=device, dtype=torch.float32)
        w.addmm_(u, v)
    q = part["rotation"]
    if q is not None:
        w = right_rotate(w, q.to(device).transpose(-1, -2))
    return w.to(dtype)


def compressed_projection(state, key, expert, rank, x):
    part = state["experts"][expert][key]
    q = part["rotation"]
    if q is not None:
        x = right_rotate(x, q.to(x.device)).to(x.dtype)
    base = state["bases"][key][part["group"]].to(x.device, x.dtype)
    y = F.linear(x, base)
    if rank and not part["singleton"]:
        u = part["u"][:, :rank].to(x.device, x.dtype)
        v = part["v"][:rank].to(x.device, x.dtype)
        y = y + F.linear(F.linear(x, v), u)
    return y


def compressed_expert_output(state, expert, rank, x):
    gate = compressed_projection(state, "gate", expert, rank, x)
    up = compressed_projection(state, "up", expert, rank, x)
    return compressed_projection(state, "down", expert, rank, F.silu(gate) * up)


def storage_bytes(state, rank, dtype_bytes=2):
    base = sum(t.numel() * dtype_bytes for values in state["bases"].values()
               for t in values.values())
    residual = sum((part["u"][:, :rank].numel() + part["v"][:rank].numel()) * dtype_bytes
                   for parts in state["experts"].values() for part in parts.values()
                   if not part["singleton"])
    rotation = sum(part["rotation"].numel() * 4
                   for parts in state["experts"].values() for part in parts.values()
                   if part["rotation"] is not None)
    return {"base_bytes": base, "residual_bytes": residual,
            "rotation_bytes": rotation, "total_bytes": base + residual + rotation}


def similarity_metrics(weights, reference_center=None, top_k=16):
    """CKA treats matrix rows as samples; top-k singular subspaces use |UᵀU|²/k."""
    x = [w.float().cpu() for w in weights]
    n = len(x)
    cosine = np.eye(n)
    cka = np.eye(n)
    distance = np.zeros((n, n))
    normalized = np.zeros((n, n))
    left = np.eye(n)
    right = np.eye(n)
    norms = [torch.linalg.vector_norm(w) for w in x]
    centered = [w - w.mean(0, keepdim=True) for w in x]
    sample_grams = [z @ z.T for z in centered]
    gram_norm = [torch.linalg.vector_norm(g) for g in sample_grams]
    vectors = []
    for w in x:
        if max(w.shape) <= 512:
            u, _, vh = torch.linalg.svd(w, full_matrices=False)
        else:
            # A deterministic truncated SVD keeps 64-expert diagnostics tractable.
            with torch.random.fork_rng():
                torch.manual_seed(0)
                u, _, v = torch.svd_lowrank(w, q=min(min(w.shape), top_k + 8), niter=2)
            vh = v.T
        vectors.append((u, vh))
    for i in range(n):
        for j in range(i + 1, n):
            a, b = x[i], x[j]
            dot = float((a * b).sum())
            cosine[i, j] = cosine[j, i] = dot / max(float(norms[i] * norms[j]), 1e-30)
            cka[i, j] = cka[j, i] = float((sample_grams[i] * sample_grams[j]).sum()) / max(float(gram_norm[i] * gram_norm[j]), 1e-30)
            d = float(torch.linalg.vector_norm(a - b))
            distance[i, j] = distance[j, i] = d
            normalized[i, j] = normalized[j, i] = d / max(float((norms[i] + norms[j]) / 2), 1e-30)
            ui, vi = vectors[i]; uj, vj = vectors[j]
            kl = min(top_k, ui.shape[1], uj.shape[1]); kr = min(top_k, vi.shape[0], vj.shape[0])
            left[i, j] = left[j, i] = float((ui[:, :kl].T @ uj[:, :kl]).square().sum() / kl)
            right[i, j] = right[j, i] = float((vi[:kr] @ vj[:kr].T).square().sum() / kr)
    center = torch.stack(x).mean(0)
    fixed = center if reference_center is None else reference_center.float().cpu()
    return {"cosine": cosine, "cka": cka, "frobenius": distance,
            "normalized_frobenius": normalized, "left_topk": left, "right_topk": right,
            "distance_own_center": [float(torch.linalg.vector_norm(w - center)) for w in x],
            "distance_fixed_center": [float(torch.linalg.vector_norm(w - fixed)) for w in x]}
