"""Weight-aware orthogonal subspace fit for a cached Full GPA rotation."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import torch

from .global_expert_alignment import rotation_macs, rotation_storage_bytes

ALGORITHM = "svd(W(Q-I))-right-subspace-weighted-polar-v1"


def _elapsed(start, tensor):
    if tensor.is_cuda:
        torch.cuda.synchronize(tensor.device)
    return time.perf_counter() - start


def _relative(error, reference):
    return error / max(reference, 1e-30)


def _norm_sq(matrix):
    return float(torch.linalg.vector_norm(matrix)) ** 2


@dataclass
class WeightRotationFit:
    weight: torch.Tensor
    deviation: torch.Tensor
    basis: torch.Tensor
    singular: torch.Tensor
    cumulative: torch.Tensor
    energy_total: float
    projected_weight: torch.Tensor
    projected_target: torch.Tensor
    cross: torch.Tensor
    q_deviation: torch.Tensor | None
    q_response: torch.Tensor
    projected_q_deviation: torch.Tensor
    gram_norm: float
    weight_norm: float
    target_norm: float
    deviation_norm: float
    q_norm: float
    q_deviation_norm: float
    svd_seconds: float
    setup_seconds: float

    def factors(self, rank):
        if not 0 <= rank <= self.weight.shape[1]:
            raise ValueError("rotation rank exceeds projection input width")
        if not rank or self.basis.shape[1] == 0:
            return None
        if rank > self.basis.shape[1]:
            raise ValueError("rotation rank exceeds prepared basis")
        u, _, vh = torch.linalg.svd(self.cross[:rank, :rank], full_matrices=False)
        return {"p": self.basis[:, :rank].contiguous(), "r": (u @ vh).contiguous()}


@torch.no_grad()
def prepare_weight_rotation(weight, q, max_rank, *, svd_driver="gesvd"):
    """Compute one exact economy SVD and prepare the shared rank prefixes."""
    if weight.ndim != 2 or weight.dtype != torch.float32:
        raise ValueError("weight must be an FP32 matrix")
    m, n = weight.shape
    if not 0 <= max_rank <= n:
        raise ValueError("rotation rank exceeds projection input width")
    if q is not None:
        q = q[0] if q.ndim == 3 and q.shape[0] == 1 else q
        if q.shape != (n, n) or q.dtype != torch.float32 or q.device != weight.device:
            raise ValueError("expected a square FP32 rotation matching the weight input")
    start = time.perf_counter()
    if q is None:
        delta = None
        target = weight
        deviation = torch.zeros_like(weight)
    else:
        delta = q.clone()
        delta.diagonal().sub_(1)
        target = weight @ q
        deviation = target - weight
    basis = weight.new_empty((n, 0))
    singular = weight.new_zeros(min(m, n))
    seconds = 0.0
    if bool(torch.count_nonzero(deviation)):
        started = time.perf_counter()
        kwargs = {"driver": svd_driver} if weight.is_cuda else {}
        _, singular, vh = torch.linalg.svd(deviation, full_matrices=False, **kwargs)
        seconds = _elapsed(started, weight)
        thin = vh.T
        if max_rank > thin.shape[1]:
            complement = torch.linalg.qr(thin, mode="complete").Q[:, thin.shape[1]:max_rank]
            basis = torch.cat((thin, complement), dim=1).contiguous()
        else:
            basis = thin[:, :max_rank].contiguous()
    a = weight @ basis
    c = target @ basis
    response = delta @ basis if delta is not None else basis
    energy = singular.double().square().cumsum(0).cpu()
    total = float(energy[-1])
    cumulative = energy / total if total else energy
    return WeightRotationFit(
        weight, deviation, basis, singular, cumulative, total, a, c, a.T @ c, delta, response,
        basis.T @ response, math.sqrt(_norm_sq(weight @ weight.T)) if basis.numel() else 0.0,
        math.sqrt(_norm_sq(weight)), math.sqrt(_norm_sq(target)),
        math.sqrt(_norm_sq(deviation)), math.sqrt(_norm_sq(q)) if q is not None else math.sqrt(n),
        math.sqrt(_norm_sq(delta)) if delta is not None else 0.0,
        seconds, _elapsed(start, weight) - seconds,
    )


def _fit_error(total_norm, update_norm_sq, cross, left, right, reference):
    """Use the projected error expansion, evaluating rows directly near cancellation."""
    squared = total_norm ** 2 + update_norm_sq - 2 * float(cross.double().sum())
    if squared > total_norm ** 2 * 1e-5:
        return math.sqrt(squared)
    # Direct residual in row blocks for nearly exact fits, without forming Q_hat.
    squared = 0.0
    for i in range(0, reference.shape[0], 128):
        sl = slice(i, i + 128)
        squared += _norm_sq(reference[sl] - left[sl] @ right)
    return math.sqrt(squared)


@torch.no_grad()
def weight_rotation_diagnostics(fit, factors, q_singular):
    """Compute errors using small Gram matrices and the cached projected response."""
    n = fit.weight.shape[1]
    rank = 0 if factors is None else factors["p"].shape[1]
    weight_error, q_error = fit.deviation_norm, fit.q_deviation_norm
    p_error = r_error = qhat_error = gram_error = leakage = q_retention = 0.0
    if factors is not None:
        p, r = factors["p"], factors["r"]
        a = fit.projected_weight[:, :rank]
        eye = torch.eye(rank, dtype=p.dtype, device=p.device)
        g = p.T @ p
        k = r - eye
        ak = a @ k
        pdp = fit.projected_q_deviation[:rank, :rank]
        dp = fit.projected_target[:, :rank] - a
        kd, gd = k.double(), g.double()
        weight_update_sq = float(((ak.T @ ak).double() * gd).sum())
        q_update_sq = float(((kd.T @ gd @ kd) * gd).sum())
        weight_error = _fit_error(fit.deviation_norm, weight_update_sq, ak * dp,
                                  ak, p.T, fit.deviation)
        q_error = _fit_error(fit.q_deviation_norm, q_update_sq, k * pdp,
                             p @ k, p.T, fit.q_deviation)
        response = fit.q_response[:, :rank]
        leakage = _relative(float(torch.linalg.vector_norm(response - p @ pdp)),
                            fit.q_deviation_norm)
        q_retention = _relative(_norm_sq(pdp), fit.q_deviation_norm ** 2)
        p_error = float(torch.linalg.vector_norm(g - eye)) / math.sqrt(rank)
        r_error = float(torch.linalg.vector_norm(r.T @ r - eye)) / math.sqrt(rank)
        # Q_hat.T Q_hat - I = P H P.T, and W(Q_hat Q_hat.T-I)W.T = A J A.T.
        # Form the small defects in FP64 to avoid cancellation near orthogonality.
        h = kd + kd.T + kd.T @ gd @ kd
        j = kd + kd.T + kd @ gd @ kd.T
        ag = (a.T @ a).double()
        hg, ja = h @ gd, j @ ag
        qhat_error = math.sqrt(max(0., float((hg * hg.T).sum()))) / math.sqrt(n)
        gram_error = _relative(math.sqrt(max(0., float((ja * ja.T).sum()))), fit.gram_norm)
    cumulative, total = fit.cumulative, fit.energy_total
    retained = float(cumulative[min(rank, len(cumulative)) - 1]) if rank else 0.
    result = {
        "rotation_rank": rank, "rotation_dimension": n,
        "deviation_frobenius": fit.q_deviation_norm,
        "deviation_energy_retention": (
            float(q_singular[:rank].square().sum() / q_singular.square().sum())
            if bool(torch.count_nonzero(q_singular)) else 1.0),
        "q_minus_i_projected_energy_retention": q_retention,
        "weight_deviation_energy_retention": retained,
        "weight_deviation_stable_rank": 1.0 / float(cumulative[0]) if total else 0.,
        "weight_deviation_relative_norm": _relative(fit.deviation_norm, fit.weight_norm),
        "weight_deviation_truncated_svd_relative_error": math.sqrt(max(0., 1 - retained)) if total else 0.,
        "relative_rotation_error": _relative(q_error, fit.q_norm),
        "relative_deviation_error": _relative(q_error, fit.q_deviation_norm),
        "aligned_weight_relative_l2": _relative(weight_error, fit.target_norm),
        "weight_deviation_approximation_relative_error": _relative(weight_error, fit.deviation_norm),
        "p_orthogonality_error": p_error, "r_orthogonality_error": r_error,
        "qhat_orthogonality_error": qhat_error,
        "gram_preservation_relative_error": gram_error,
        "subspace_leakage_relative": leakage,
        "rotation_storage_bytes": rotation_storage_bytes(factors),
        "rotation_macs_per_token": rotation_macs(factors),
        "dense_rotation_macs_per_token": n * n if rank else 0,
    }
    for percent in (80, 90, 95):
        result[f"weight_deviation_rank_for_{percent}pct"] = (
            int(torch.searchsorted(cumulative, percent / 100.)) + 1 if total else 0)
    return result, cumulative
