"""Orthogonal subspace approximation of cached Full GPA rotations."""
from __future__ import annotations

import torch

from .global_expert_alignment import apply_rotation, rotation_macs, rotation_storage_bytes


@torch.no_grad()
def deviation_basis(q, max_rank, *, svd_driver="gesvd"):
    """SVD(Q-I) once; callers reuse its left singular vectors for every rank."""
    if q.ndim == 3 and q.shape[0] == 1:
        q = q[0]
    if q.ndim != 2 or q.shape[0] != q.shape[1] or q.dtype != torch.float32:
        raise ValueError("Full GPA rotation must be a square FP32 matrix")
    if not 0 <= max_rank <= q.shape[0]:
        raise ValueError("rotation rank exceeds projection input width")
    delta = q - torch.eye(q.shape[0], device=q.device, dtype=q.dtype)
    if not bool(torch.count_nonzero(delta)):
        return q.new_zeros((q.shape[0], 0)), q.new_zeros(q.shape[0])
    kwargs = {"driver": svd_driver} if q.is_cuda else {}
    u, singular, _ = torch.linalg.svd(delta, full_matrices=False, **kwargs)
    return u[:, :max_rank].contiguous(), singular


@torch.no_grad()
def approximate_rotation(q, basis, rank):
    """Return only FP32 P and polar(P.T Q P); rank zero is identity."""
    if q.ndim == 3 and q.shape[0] == 1:
        q = q[0]
    if rank < 0 or rank > basis.shape[1]:
        raise ValueError("rotation rank is outside the cached basis")
    if rank == 0 or basis.shape[1] == 0:
        return None
    p = basis[:, :rank].contiguous()
    b = p.T @ q @ p
    u, _, vh = torch.linalg.svd(b, full_matrices=False)
    return {"p": p.contiguous(), "r": (u @ vh).contiguous()}


@torch.no_grad()
def rotation_diagnostics(q, weight, factors, singular, *, elapsed_seconds=0.0):
    """Metrics use the actual emitted factorized rotation, in FP32."""
    if q.ndim == 3 and q.shape[0] == 1:
        q = q[0]
    n = q.shape[0]
    identity = torch.eye(n, device=q.device, dtype=q.dtype)
    qhat = apply_rotation(identity, factors)
    delta = q - identity
    error = q - qhat
    aligned = weight @ q
    approx_aligned = apply_rotation(weight, factors)
    gram = weight @ weight.T
    approx_gram = approx_aligned @ approx_aligned.T
    energy = singular.square()
    rank = 0 if factors is None else factors["p"].shape[1]
    if factors is None:
        p_orth = r_orth = leakage = 0.0
    else:
        p, r = factors["p"], factors["r"]
        eye_r = torch.eye(rank, device=q.device, dtype=q.dtype)
        p_orth = float(torch.linalg.vector_norm(p.T @ p - eye_r) / rank ** .5)
        r_orth = float(torch.linalg.vector_norm(r.T @ r - eye_r) / rank ** .5)
        # Off-subspace response to inputs from the selected subspace.
        response = delta @ p
        leakage = float(torch.linalg.vector_norm(response - p @ (p.T @ response)) /
                        torch.linalg.vector_norm(delta).clamp_min(1e-30))
    return {
        "rotation_rank": rank, "rotation_dimension": n,
        "deviation_frobenius": float(torch.linalg.vector_norm(delta)),
        "deviation_energy_retention": float(energy[:rank].sum() /
            energy.sum().clamp_min(1e-30)) if bool(energy.sum()) else 1.0,
        "relative_rotation_error": float(torch.linalg.vector_norm(error) /
            torch.linalg.vector_norm(q).clamp_min(1e-30)),
        "relative_deviation_error": float(torch.linalg.vector_norm(error) /
            torch.linalg.vector_norm(delta).clamp_min(1e-30)),
        "aligned_weight_relative_l2": float(torch.linalg.vector_norm(aligned - approx_aligned) /
            torch.linalg.vector_norm(aligned).clamp_min(1e-30)),
        "p_orthogonality_error": p_orth, "r_orthogonality_error": r_orth,
        "qhat_orthogonality_error": float(torch.linalg.vector_norm(qhat.T @ qhat - identity) /
            n ** .5),
        "gram_preservation_relative_error": float(torch.linalg.vector_norm(approx_gram - gram) /
            torch.linalg.vector_norm(gram).clamp_min(1e-30)),
        "subspace_leakage_relative": leakage,
        "rotation_storage_bytes": rotation_storage_bytes(factors),
        "rotation_macs_per_token": rotation_macs(factors),
        "dense_rotation_macs_per_token": n * n if rank else 0,
        "approximation_seconds": elapsed_seconds,
    }
