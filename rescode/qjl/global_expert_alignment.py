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


def neuron_permutation(reference, target, device=None):
    """Match target neurons to reference (rows of gate/up, columns of down)."""
    if device is None:
        device = reference["gate"].device
    rg, ru, rd = (reference[k].to(device=device, dtype=torch.float32) for k in PROJECTIONS)
    tg, tu, td = (target[k].to(device=device, dtype=torch.float32) for k in PROJECTIONS)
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


def apply_rotation(x, rotation, *, transpose=False):
    """Apply dense block GPA or an FP32 (P, R) subspace rotation on the right."""
    if rotation is None:
        return x
    if isinstance(rotation, torch.Tensor):
        q = rotation.transpose(-1, -2) if transpose else rotation
        return right_rotate(x, q.to(x.device)).to(x.dtype)
    working = x.float() if x.dtype in (torch.bfloat16, torch.float16) else x
    p = rotation["p"].to(device=x.device, dtype=working.dtype)
    r = rotation["r"].to(device=x.device, dtype=working.dtype)
    if p.numel() == 0:
        return x
    r = r.T if transpose else r
    projected = working @ p
    return (working + ((projected @ r) - projected) @ p.T).to(x.dtype)


def rotation_storage_bytes(rotation):
    if rotation is None:
        return 0
    if isinstance(rotation, torch.Tensor):
        return rotation.numel() * rotation.element_size()
    return sum(rotation[name].numel() * rotation[name].element_size()
               for name in ("p", "r"))


def rotation_macs(rotation):
    if rotation is None:
        return 0
    if isinstance(rotation, torch.Tensor):
        return rotation.numel()
    n, rank = rotation["p"].shape
    return 2 * n * rank + rank * rank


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
                    "rotation": (None if rotations[key][i] is None else
                                 {name: value.cpu() for name, value in rotations[key][i].items()}
                                 if isinstance(rotations[key][i], dict) else
                                 rotations[key][i].cpu()),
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
    w = apply_rotation(w, part["rotation"], transpose=True)
    return w.to(dtype)


def compressed_projection(state, key, expert, rank, x):
    part = state["experts"][expert][key]
    x = apply_rotation(x, part["rotation"]).to(x.dtype)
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
    rotation = sum(rotation_storage_bytes(part["rotation"])
                   for parts in state["experts"].values() for part in parts.values())
    return {"base_bytes": base, "residual_bytes": residual,
            "rotation_bytes": rotation, "total_bytes": base + residual + rotation}


def _chunked_pairwise_dot(tensors, chunk=65536):
    """Compute all pairwise dot products with bounded temporary storage."""
    flat = [t.reshape(-1) for t in tensors]
    n, length = len(flat), flat[0].numel()
    result = torch.zeros(n, n, dtype=torch.float64)
    for start in range(0, length, chunk):
        block = torch.stack([t[start:start + chunk] for t in flat]).double()
        result.addmm_(block, block.T)
    return result


def _cosine_from_dot(dot, norms):
    return (dot / (norms[:, None] * norms[None, :]).clamp_min(1e-30)).numpy()


def weight_cosine(weights):
    """Pairwise flattened weight cosine using the alignment diagnostic's dot products."""
    dot = _chunked_pairwise_dot(weights)
    return _cosine_from_dot(dot, dot.diag().clamp_min(0).sqrt())


def similarity_metrics(weights, reference_center=None, top_k=16, *, exact_svd=False):
    """Rows are CKA samples; top-k subspace overlap uses |UᵀU|²/k."""
    x = [w.float().cpu() for w in weights]
    n = len(x)
    dot = _chunked_pairwise_dot(x)
    norms = dot.diag().clamp_min(0).sqrt()
    cosine = _cosine_from_dot(dot, norms)
    distance = (norms.square()[:, None] + norms.square()[None, :] - 2 * dot).clamp_min(0).sqrt().numpy()
    normalized = distance / ((norms[:, None] + norms[None, :]).numpy() / 2).clip(min=1e-30)
    np.fill_diagonal(distance, 0)
    np.fill_diagonal(normalized, 0)
    centered = [w - w.mean(0, keepdim=True) for w in x]
    sample_grams = [z @ z.T for z in centered]
    gram_dot = _chunked_pairwise_dot(sample_grams)
    gram_norm = gram_dot.diag().clamp_min(0).sqrt()
    cka = (gram_dot / (gram_norm[:, None] * gram_norm[None, :]).clamp_min(1e-30)).numpy()
    del sample_grams, gram_dot
    left = np.eye(n)
    right = np.eye(n)
    vectors = []
    for w in x:
        if exact_svd or max(w.shape) <= 512:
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
            ui, vi = vectors[i]; uj, vj = vectors[j]
            kl = min(top_k, ui.shape[1], uj.shape[1]); kr = min(top_k, vi.shape[0], vj.shape[0])
            left[i, j] = left[j, i] = float((ui[:, :kl].T @ uj[:, :kl]).square().sum() / kl)
            right[i, j] = right[j, i] = float((vi[:kr] @ vj[:kr].T).square().sum() / kr)
    center = sum(x) / n
    fixed = center if reference_center is None else reference_center.float().cpu()
    return {"cosine": cosine, "cka": cka, "frobenius": distance,
            "normalized_frobenius": normalized, "left_topk": left, "right_topk": right,
            "distance_own_center": np.array([float(torch.linalg.vector_norm(w - center)) for w in x]),
            "distance_fixed_center": np.array([float(torch.linalg.vector_norm(w - fixed)) for w in x])}
