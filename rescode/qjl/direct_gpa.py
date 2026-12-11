"""Fixed-anchor GPA with a directly optimized orthogonal rotation subspace."""
from dataclasses import dataclass
import math
import time

import torch
import torch.nn.functional as F

from .global_expert_alignment import apply_rotation, rotation_macs, rotation_storage_bytes

ALGORITHM = "fixed-anchor-stiefel-procrustes-v1"
NORM_EPS = 1e-12


@dataclass(frozen=True)
class DirectGPASettings:
    outer_iters: int = 20
    inner_iters: int = 5
    tol: float = 1e-5
    lr: float = .1
    line_search_steps: int = 10
    seed: int = 42
    expert_chunk_size: int = 4
    support_init: str = "gradient"

    def __post_init__(self):
        if (min(self.outer_iters, self.inner_iters, self.line_search_steps, self.expert_chunk_size) < 1
                or not math.isfinite(self.tol) or self.tol < 0
                or not math.isfinite(self.lr) or self.lr <= 0
                or not 0 <= self.seed < 2**63 or self.support_init != "gradient"):
            raise ValueError("invalid Direct GPA settings")


@dataclass
class DirectGPAResult:
    rotations: list
    experts: list
    profile: dict
    history: list


def _elapsed(start, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - start


def _sym(matrix):
    return (matrix + matrix.T) * .5


def _qf(matrix, stats):
    stats["qr_calls"] += 1
    return torch.linalg.qr(matrix, mode="reduced").Q


def _svd(matrix, driver):
    kwargs = {"driver": driver} if matrix.is_cuda else {}
    return torch.linalg.svd(matrix, full_matrices=False, **kwargs)


def support_gradient(z, p, delta, error):
    """Euclidean gradient of the squared FP32 expert loss with fixed R and M."""
    return 2 * (z.T @ ((error @ p) @ delta.T) + error.T @ ((z @ p) @ delta))


def _procrustes(z, center, p, identity, stats, driver):
    stats["procrustes_calls"] += 1
    started = time.perf_counter()
    zp = z @ p
    u, _, vh = _svd(zp.T @ (center @ p), driver)
    r = u @ vh
    stats["procrustes_seconds"] += _elapsed(started, z.device)
    aligned = z + (zp @ (r - identity)) @ p.T
    return r, aligned, _squared_error(aligned, center)


def _squared_error(value, reference):
    return float((value - reference).square().sum(dtype=torch.float64))


def _initial_support(z, center, rank, generator, stats, driver):
    d = z.shape[1]
    if rank == d:
        return torch.eye(d, device=z.device), "ambient"

    def skew(v):
        return z.T @ (center @ v) - center.T @ (z @ v)

    width = min(max(2, d - 1), rank + 8)
    sample = torch.randn(d, width, generator=generator, device=z.device)
    sketch = _qf(skew(sample), stats)
    # The small range contains both directions of the leading skew pairs when
    # they fit. For odd r only r columns are retained.
    u, s, _ = _svd(skew(sketch), driver)
    strong = min(rank, int((s > max(1e-6, float(s[0]) * 1e-5)).sum()))
    if strong == rank and rank > 1:
        return u[:, :rank].contiguous(), "none"

    # For a rank-one reflection the loss change is 4 p^T sym(Z^T M) p.
    # Look for its negative directions when the skew sketch cannot supply them.
    def symmetric_cross(v):
        return .5 * (z.T @ (center @ v) + center.T @ (z @ v))

    # Include matched Krylov pairs so that a single reflection can be
    # isolated from the identity component even in a wide ambient space.
    half = width // 2
    seeds = sample[:, :half]
    search = _qf(torch.cat((seeds, symmetric_cross(seeds), sample[:, 2 * half:]), dim=1), stats)
    _, vectors = torch.linalg.eigh(_sym(search.T @ symmetric_cross(search)))
    reflection = search @ vectors[:, :rank]
    if not strong:
        return reflection, "symmetric_ritz"
    gradient = _qf(torch.cat((u[:, :strong], reflection), dim=1), stats)[:, :rank].contiguous()
    identity = torch.eye(rank, device=z.device)
    if (_procrustes(z, center, reflection, identity, stats, driver)[2]
            < _procrustes(z, center, gradient, identity, stats, driver)[2]):
        return reflection, "symmetric_ritz"
    return gradient, "gradient_with_symmetric_completion" if strong < rank else "none"


def _expert_update(z, center, p, r, identity, settings, stats, driver):
    aligned = apply_rotation(z, {"p": p, "r": r})
    loss = _squared_error(aligned, center)
    trial_r, trial_aligned, trial_loss = _procrustes(z, center, p, identity, stats, driver)
    if trial_loss <= loss:
        r, aligned, loss = trial_r, trial_aligned, trial_loss

    if p.shape[1] == p.shape[0]:
        return p, r, aligned, loss, 0
    procrustes_before = stats["procrustes_seconds"]
    started = time.perf_counter()
    accepted = 0
    for _ in range(settings.inner_iters):
        grad = support_gradient(z, p, r - identity, aligned - center)
        tangent = grad - p @ _sym(p.T @ grad)
        if float(tangent.norm()) <= 1e-10:
            break
        step = settings.lr
        for _ in range(settings.line_search_steps):
            trial_p = _qf(p - step * tangent, stats)
            # QR can change basis signs. Refit R in the new coordinates.
            trial_r, trial_aligned, trial_loss = _procrustes(
                z, center, trial_p, identity, stats, driver)
            if trial_loss < loss:
                p, r, aligned, loss = trial_p, trial_r, trial_aligned, trial_loss
                accepted += 1
                break
            stats["rejected_p_updates"] += 1
            step *= .5
        else:
            break
    stats["p_optimization_seconds"] += max(
        0., _elapsed(started, z.device) - (stats["procrustes_seconds"] - procrustes_before))
    return p, r, aligned, loss, accepted


def _staged(weights, size, device):
    for start in range(0, len(weights), size):
        block = [weight.to(device) for weight in weights[start:start + size]]
        yield from enumerate(block, start)
        del block


@torch.no_grad()
def identity_objective(weights):
    """Energy-normalized variance of row-normalized identity-aligned weights."""
    if not weights:
        return None
    normalized = [F.normalize(w.float(), dim=1, eps=NORM_EPS) for w in weights]
    center = sum(normalized) / len(normalized)
    return (sum(_squared_error(z, center) for z in normalized)
            / max(sum(float(z.square().sum(dtype=torch.float64)) for z in normalized), 1e-30))


@torch.no_grad()
def fit_direct_gpa(weights, rank, *, device, settings=DirectGPASettings(), svd_driver="gesvd"):
    """Fit one center over ordered active experts, with expert zero fixed as anchor.

    CPU storage holds normalized weights and accepted factors. The device holds
    one expert chunk, the shared center and the current candidate workspace.
    """
    if (len(weights) < 2 or not 1 <= rank <= weights[0].shape[1]
            or any(w.ndim != 2 or w.shape != weights[0].shape for w in weights)):
        raise ValueError("Direct GPA requires two or more equal matrices and a valid rank")
    device = torch.device(device)
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    normalized = [F.normalize(w.float().cpu(), dim=1, eps=NORM_EPS) for w in weights]
    identity_cpu = torch.eye(rank)
    identity = identity_cpu.to(device)
    n = len(normalized)
    original_center = sum(normalized) / n
    denom = max(sum(float(z.square().sum(dtype=torch.float64)) for z in normalized), 1e-30)
    initial_losses = [_squared_error(z, original_center) for z in normalized]
    objective = sum(initial_losses) / denom
    before = objective
    center = normalized[0].to(device)
    anchor = center
    generator = torch.Generator(device=device).manual_seed(settings.seed)
    stats = [{"initialization_seconds": 0., "p_optimization_seconds": 0.,
              "procrustes_seconds": 0., "accepted_p_updates": 0, "rejected_p_updates": 0,
              "qr_calls": 0, "procrustes_calls": 0,
              "rolled_back_p_updates": 0, "initialization_fallback": "anchor",
              "initial_alignment_loss": loss / max(float(z.square().sum(dtype=torch.float64)), 1e-30)}
             for z, loss in zip(normalized, initial_losses)]
    initial_supports = [None]
    states = [None]
    initialization_started = time.perf_counter()
    for i, z in _staged(normalized[1:], settings.expert_chunk_size, device):
        record = stats[i + 1]
        start = time.perf_counter()
        p, fallback = _initial_support(z, center, rank, generator, record, svd_driver)
        cpu_p = p.cpu()
        initial_supports.append(cpu_p)
        states.append((cpu_p, identity_cpu))
        record.update(initialization_fallback=fallback,
                      initialization_seconds=_elapsed(start, device))
        del p, cpu_p
    del z
    initialization_seconds = _elapsed(initialization_started, device)
    history = [{"outer_iteration": 0, "objective": objective, "relative_improvement": 0.,
                "elapsed_seconds": _elapsed(started, device), "accepted": True}]
    converged = False
    stop_reason = "max_iterations"
    for iteration in range(1, settings.outer_iters + 1):
        summed = anchor.clone()
        fixed_center_loss = _squared_error(anchor, center)
        pending = [None]
        accepted_updates = [0]
        for j, z in _staged(normalized[1:], settings.expert_chunk_size, device):
            i = j + 1
            p, r = (factor.to(device) for factor in states[i])
            p, r, aligned, loss, updates = _expert_update(
                z, center, p, r, identity, settings, stats[i], svd_driver)
            summed.add_(aligned)
            fixed_center_loss += loss
            pending.append((p.cpu(), r.cpu()))
            accepted_updates.append(updates)
            del p, r, aligned
        del z
        new_center = summed / n
        # SSE about the new mean equals SSE about the previous center minus
        # n times the squared displacement between centers.
        candidate = max(0., fixed_center_loss - n * _squared_error(new_center, center)) / denom
        accepted = candidate <= objective
        improvement = (objective - candidate) / max(objective, 1e-30) if accepted else 0.
        if accepted:
            states, center, objective = pending, new_center, candidate
            for record, count in zip(stats, accepted_updates):
                record["accepted_p_updates"] += count
        else:
            for record, count in zip(stats, accepted_updates):
                record["rolled_back_p_updates"] += count
            if iteration == 1:
                # Keep anchor-seeded supports but use the identity solution's
                # mean before retrying a globally rejected anchor-center step.
                center = original_center.to(device)
            else:
                stop_reason = "objective_increase"
        history.append({"outer_iteration": iteration, "objective": objective,
                        "relative_improvement": improvement, "elapsed_seconds": _elapsed(started, device),
                        "candidate_objective": candidate, "accepted": accepted})
        if accepted and improvement <= settings.tol:
            converged, stop_reason = True, "tolerance"
            break
        if not accepted and iteration > 1:
            break

    rotations = [None]
    for index, state in enumerate(states[1:], start=1):
        p, r = state
        stats[index]["support_overlap"] = float((initial_supports[index].T @ p).square().sum()) / rank
        rotations.append(None if torch.equal(r, identity_cpu) else {"p": p, "r": r})
    for i, z in _staged(normalized, settings.expert_chunk_size, device):
        aligned = apply_rotation(z, rotations[i])
        stats[i]["final_alignment_loss"] = _squared_error(aligned, center) / max(
            float(z.square().sum(dtype=torch.float64)), 1e-30)
    profile = {"objective_before": before, "objective_after": objective,
               "outer_iterations": len(history) - 1, "converged": converged, "stop_reason": stop_reason,
               "initialization_seconds": initialization_seconds,
               "alignment_seconds": _elapsed(started, device),
               "execution_device": str(device),
               "backend": "sequential", "memory_mode_requested": "staged",
               "memory_mode_used": "staged", "active_expert_count": n,
               "batch_size_requested": settings.expert_chunk_size, "batch_size_used": 1,
               "profile_mode": "reference", "svd_driver": svd_driver,
               "oom_retry_count": 0, "svd_fallback_count": 0,
               "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
               "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0}
    for field in ("accepted_p_updates", "rejected_p_updates", "rolled_back_p_updates",
                  "p_optimization_seconds", "procrustes_seconds", "procrustes_calls", "qr_calls"):
        profile[field] = sum(row[field] for row in stats)
    profile["procrustes_expert_solves"] = profile["procrustes_calls"]
    return DirectGPAResult(rotations, stats, profile, history)


@torch.no_grad()
def factor_diagnostics(weight, rotation, *, svd_driver="gesvd"):
    """Orthogonality and Gram defects from small factors, without constructing Q."""
    result = dict(factor_rank=0, effective_rotation_rank=0, p_orthogonality_error=0.,
                  r_orthogonality_error=0., qhat_orthogonality_error=0.,
                  gram_preservation_relative_error=0., rotation_roundtrip_relative_error=0.,
                  rotation_storage_bytes=rotation_storage_bytes(rotation),
                  rotation_macs_per_token=rotation_macs(rotation))
    if rotation is None:
        return result
    p, r = (rotation[key].to(weight.device) for key in ("p", "r"))
    rank = r.shape[0]
    eye = torch.eye(rank, dtype=torch.float64, device=weight.device)
    pd, rd = p.double(), r.double()
    gram = pd.T @ pd
    delta = rd - eye
    q_defect = delta + delta.T + delta.T @ gram @ delta
    gram_defect = delta + delta.T + delta @ gram @ delta.T

    def lifted_norm(defect, basis_gram):
        product = defect @ basis_gram
        return (product * product.T).sum().clamp_min(0).sqrt()

    projected = (weight @ p).double()
    gram_norm = torch.linalg.vector_norm(weight @ weight.T).clamp_min(1e-30)
    rotated = apply_rotation(weight, rotation)
    roundtrip = apply_rotation(rotated, rotation, transpose=True)
    kwargs = {"driver": svd_driver} if r.is_cuda else {}
    sd = torch.linalg.svdvals(r - eye.float(), **kwargs)
    numerically_nonzero = sd > max(1., float(sd[0])) * rank * torch.finfo(r.dtype).eps
    result.update(factor_rank=rank, effective_rotation_rank=int(numerically_nonzero.sum()),
                  p_orthogonality_error=float((gram - eye).norm()) / math.sqrt(rank),
                  r_orthogonality_error=float((rd.T @ rd - eye).norm()) / math.sqrt(rank),
                  qhat_orthogonality_error=float(lifted_norm(q_defect, gram)) / math.sqrt(p.shape[0]),
                  gram_preservation_relative_error=float(
                      lifted_norm(gram_defect, projected.T @ projected) / gram_norm),
                  rotation_roundtrip_relative_error=float(
                      (roundtrip - weight).norm() / weight.norm().clamp_min(1e-30)))
    return result
