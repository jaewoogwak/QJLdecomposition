"""Fixed-anchor GPA using a single exact low-rank Cayley transform.

This chart covers determinant-positive rotations without an eigenvalue of -1.
Near a pi rotation the required skew parameters can become large.
"""

from collections import defaultdict
from dataclasses import dataclass
import math
import time

import torch
import torch.nn.functional as F

from .support import DirectGPAResult, _Profile, _normalize, _oom
from .loco_rotation import LocoRuntime, apply_loco, cayley_system, solve_cayley
from .loco_residency import available, move

ALGORITHM = "fixed-anchor-single-cayley-woodbury-adam-v1"


@dataclass(frozen=True)
class LocoSettings:
    outer_iters: int = 20
    inner_steps: int = 25
    lr: float = .01
    tol: float = 1e-5
    init: str = "random"
    seed: int = 42
    expert_chunk_size: int = 4
    memory_mode: str = "auto"
    profile: str = "minimal"
    gpu_memory_fraction: float = .94

    def __post_init__(self):
        if (min(self.outer_iters, self.inner_steps, self.expert_chunk_size) < 1
                or not math.isfinite(self.lr) or self.lr <= 0
                or not math.isfinite(self.tol) or self.tol < 0
                or self.init not in ("random", "skewgrad")
                or self.memory_mode not in ("auto", "resident", "staged")
                or self.profile not in ("minimal", "detailed")
                or not 0 <= self.seed < 2**63
                or not 0 < self.gpu_memory_fraction <= 1):
            raise ValueError("invalid LoCO settings")


@dataclass
class LocoResult(DirectGPAResult):
    centroid: torch.Tensor | None = None
    normalized_weights: torch.Tensor | None = None


def capped_rank(rank, dimension):
    if rank < 0 or rank % 2:
        raise ValueError("LoCO rotation rank must be a nonnegative even integer")
    return min(rank, dimension - dimension % 2)


def _runtime(u, v, profile=None):
    x, y, eye, system = cayley_system(u, v)
    if profile is None:
        h = solve_cayley(system, eye)
    else:
        with profile.measure("linear_solve_seconds"):
            h = solve_cayley(system, eye)
    return LocoRuntime(x, y, h)


def loco_reduced_loss(z, center, u, v, profile=None):
    runtime = _runtime(u, v, profile)
    cross = (z @ runtime.x).mT @ (center @ runtime.y)
    return -(runtime.h * cross).sum(dim=(-2, -1))


def _random_u(dimension, half_rank, ids, seed):
    # CPU generators keyed by expert ID make initialization independent of
    # batching, storage placement, and OOM retries.
    return torch.stack([
        torch.randn(dimension, half_rank,
                    generator=torch.Generator().manual_seed((seed + i) % 2**63))
        / math.sqrt(dimension) for i in ids])


def _skewgrad(z, center, fallback, sketch, profile):
    """Randomized range of K then matched real/imaginary Ritz skew planes."""
    def skew(v):
        return z.mT @ (center @ v) - center.T @ (z @ v)

    # Z.T @ M is never materialized. Ritz eigenvectors of iK occur in
    # conjugate pairs, whose real and imaginary parts span a skew plane.
    with profile.measure("initialization_qr_seconds"):
        basis = torch.linalg.qr(skew(sketch), mode="reduced").Q
        profile.counts["qr_calls"] += 1
    reduced = basis.mT @ skew(basis)
    reduced = (reduced - reduced.mT) * .5
    with profile.measure("initialization_eigh_seconds"):
        values, vectors = torch.linalg.eigh(1j * reduced)
        profile.counts["initialization_eigh_calls"] += 1
    k = fallback.shape[-1]
    values, vectors = values[..., -k:], vectors[..., -k:]
    valid = values > values.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) * 1e-5
    directions = math.sqrt(2) * (basis @ vectors.real)
    return torch.where(valid.unsqueeze(-2), directions, fallback)


def _move(tensor, device, profile):
    if tensor.device == device or tensor.is_cuda and device == torch.device("cuda"):
        return tensor
    with profile.measure("transfer_seconds", essential=True):
        # CPU to CUDA is ordered on the current stream. CUDA to CPU must be
        # complete before the next outer iteration can read staged snapshots.
        return move(tensor, device, non_blocking=device.type == "cuda")


@dataclass
class _AdamSnapshot:
    factors: tuple
    moments: tuple | None = None


def _adam_candidate(z, center, snapshot, settings, profile, storage):
    """Create a private Adam candidate. Accepted state stays immutable."""
    params = [_move(value, z.device, profile).clone().requires_grad_()
              for value in snapshot.factors]
    optimizer = torch.optim.Adam(params, lr=settings.lr, weight_decay=0, foreach=False)
    if snapshot.moments is not None:
        for param, state in zip(params, snapshot.moments, strict=True):
            optimizer.state[param] = {key: (value.clone() if key == "step" else
                                           _move(value, z.device, profile).clone())
                                      for key, value in state.items()}
    finite = torch.ones((), dtype=torch.bool, device=z.device)
    for _ in range(settings.inner_steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.enable_grad(), profile.measure("optimization_forward_seconds", essential=True):
            # Sum, rather than mean, so an expert's gradient is independent
            # of the number of other experts in the same batch.
            loss = loco_reduced_loss(z, center, *params, profile=profile).sum()
        finite &= loss.detach().isfinite()
        with profile.measure("optimization_backward_seconds", essential=True):
            loss.backward()
        with profile.measure("adam_seconds"):
            optimizer.step()
    u, v = (param.detach() for param in params)
    finite &= u.isfinite().all() & v.isfinite().all()
    for state in optimizer.state.values():
        finite &= state["exp_avg"].isfinite().all() & state["exp_avg_sq"].isfinite().all()
    with profile.measure("centroid_update_seconds", essential=True):
        aligned = apply_loco(z, _runtime(u, v))
    moments = tuple({key: (value.detach() if key == "step" else
                           _move(value.detach(), storage, profile))
                      for key, value in optimizer.state[param].items()} for param in params)
    candidate = _AdamSnapshot(tuple(_move(value, storage, profile) for value in (u, v)), moments)
    return candidate, aligned, finite


def _sse(values, center):
    return (values - center).square().sum(dtype=torch.float64)


def _merge_center(mean, sse, count, block):
    """Parallel Welford merge of FP32 means with FP64 nonnegative SSE sums."""
    size = len(block)
    average = block.mean(0)
    shift = average - mean
    total = count + size
    between = shift.square().sum(dtype=torch.float64) * (count * size / total)
    return mean + shift * (size / total), sse + _sse(block, average) + between, total


def _workspace(shape, rank, active, batch, mode):
    m, d = shape
    # Accepted and pending factors plus two Adam moments per factor. Also
    # allow for one differentiable solve and one aligned centroid chunk.
    resident = active * (m * d + 6 * d * rank) if mode == "resident" else 0
    workspace = 6 * m * d + batch * (4 * m * d + (16 * d + 8 * m) * rank + 14 * rank**2)
    return int(4 * (resident + workspace) * 1.25) + 128 * 1024**2


def _plan(weights, rank, device, settings, max_batch, memory_mode):
    modes = ("resident", "staged") if memory_mode == "auto" else (memory_mode,)
    budget = available(device, settings.gpu_memory_fraction)
    for batch in range(max_batch, 0, -1):
        for mode in modes:
            needed = _workspace(weights[0].shape, rank, len(weights), batch, mode)
            if needed <= budget:
                return mode, batch, needed
    raise MemoryError("LoCO cannot fit an expert batch of 1 within the GPU workspace budget")


@torch.no_grad()
def _fit(weights, rank, device, settings, ids, mode, batch, stop, *, started,
         centroid_init="anchor", target=None, starting=None, normalized_input=False,
         return_center=False, reset_peak_memory=True, return_normalized=False):
    profile = _Profile(device, settings.profile)
    storage = device if mode == "resident" else torch.device("cpu")
    if device.type == "cuda" and reset_peak_memory:
        torch.cuda.reset_peak_memory_stats(device)
    with profile.measure("initialization_seconds", essential=True):
        if normalized_input or weights[0].is_cuda:
            normalized = torch.stack(weights)
            if not normalized_input:
                for chunk in normalized.split(batch):
                    F.normalize(chunk, dim=-1, eps=1e-12, out=chunk)
            identity_mean = sum(normalized.unbind()) / len(weights)
            energy = torch.cat([values.square().sum(dim=(-2, -1), dtype=torch.float64)
                                for values in normalized.split(batch)])
            initial_losses = torch.cat([(values - identity_mean).square().sum(
                dim=(-2, -1), dtype=torch.float64) for values in normalized.split(batch)])
        else:
            normalized, identity_mean, energy, initial_losses = _normalize(weights, batch)
        denominator = max(float(energy.sum()), 1e-30)
        identity_objective = float(initial_losses.sum()) / denominator
        before = objective = identity_objective
        initial_target_objective = identity_objective
        if target is not None:
            target = move(target, normalized.device, torch.float32)
            initial_losses = torch.stack([_sse(z, target) for z in normalized])
            initial_target_objective = before = objective = float(initial_losses.sum()) / denominator
        elif centroid_init == "anchor":
            initial_target_objective += len(weights) * float(_sse(normalized[0], identity_mean)) / denominator
        z_all = _move(normalized, storage, profile)
        del normalized
        anchor = _move(z_all[0], device, profile)
        accepted_center = _move(identity_mean, device, profile)
        center = anchor if centroid_init == "anchor" else accepted_center
        if target is not None:
            center = accepted_center = _move(target, device, profile)
        states = []
        if starting is None:
            start_index = int(target is None)
            z_batches = list(z_all[start_index:].split(batch)) if rank else []
            indices = [list(range(start_index + offset * batch,
                                  start_index + offset * batch + len(values)))
                       for offset, values in enumerate(z_batches)]
            static_indices = list(range(len(weights))) if not rank else list(range(start_index))
            for group, values in zip(indices, z_batches, strict=True):
                batch_ids = [ids[i] for i in group]
                u = _random_u(anchor.shape[-1], rank // 2, batch_ids, settings.seed)
                if settings.init == "skewgrad":
                    z = _move(values, device, profile)
                    width = min(anchor.shape[-1] - 1, rank + 8)
                    sketch = _random_u(anchor.shape[-1], width, batch_ids, settings.seed ^ 0xABCDEF)
                    u = _skewgrad(z, center, _move(u, device, profile),
                                  _move(sketch, device, profile), profile)
                    del z, sketch
                u = _move(u, storage, profile)
                states.append(_AdamSnapshot((u, torch.zeros_like(u))))
        else:
            by_rank = defaultdict(list)
            static_indices = []
            for i, rotation in enumerate(starting):
                if rotation is None:
                    static_indices.append(i)
                else:
                    by_rank[rotation["loco_u"].shape[-1]].append(i)
            indices = [group[lo:lo + batch] for group in by_rank.values()
                       for lo in range(0, len(group), batch)]
            z_batches = [z_all[group] for group in indices]
            states = [_AdamSnapshot(tuple(_move(torch.stack(
                [starting[i][key].float() for i in group]), storage, profile)
                for key in ("loco_u", "loco_v"))) for group in indices]
        static_count = len(static_indices)
        if static_count == 1:
            static_mean = _move(z_all[static_indices[0]], device, profile)
            static_sse = torch.zeros((), dtype=torch.float64, device=device)
        elif static_count:
            static_mean_host = sum(z_all[i] for i in static_indices) / static_count
            static_sse_host = sum(_sse(z_all[i], static_mean_host) for i in static_indices)
            static_mean = _move(static_mean_host, device, profile)
            static_sse = _move(static_sse_host, device, profile)
        else:
            static_mean = torch.zeros_like(anchor)
            static_sse = torch.zeros((), dtype=torch.float64, device=device)
        if starting is not None:
            mean, sse, count = static_mean, static_sse, static_count
            for values, state in zip(z_batches, states, strict=True):
                aligned = apply_loco(_move(values, device, profile), _runtime(
                    *(_move(p, device, profile) for p in state.factors)))
                mean, sse, count = _merge_center(mean, sse, count, aligned)
            center = accepted_center = mean
            initial_target_objective = before = objective = float(sse / denominator)
    history = [{"outer_iteration": 0, "objective": before, "relative_improvement": 0.,
                "elapsed_seconds": time.perf_counter() - started, "accepted": True}]
    steps = expert_steps = accepted_steps = rejected = 0
    converged = not rank or not z_batches
    reason = "rank_zero" if not rank else "no_rotatable_experts" if not z_batches else "max_iterations"
    rotatable = sum(map(len, indices))
    for iteration in range(1, settings.outer_iters + 1) if not converged else ():
        mean, sse, count = static_mean, static_sse, static_count
        finite = torch.ones((), dtype=torch.bool, device=device)
        candidates = []
        for host, state in zip(z_batches, states, strict=True):
            z = _move(host, device, profile)
            candidate, aligned, valid = _adam_candidate(z, center, state, settings, profile, storage)
            candidates.append(candidate)
            finite &= valid
            with profile.measure("centroid_update_seconds", essential=True):
                if target is None:
                    mean, sse, count = _merge_center(mean, sse, count, aligned)
                else:
                    mean, sse = center, sse + _sse(aligned, center)
            del z, candidate, aligned
        steps += len(z_batches) * settings.inner_steps
        expert_steps += rotatable * settings.inner_steps
        # Only one device-to-host scalar observation per outer iteration.
        loss = float(torch.where(finite, sse / denominator, torch.nan))
        ok = math.isfinite(loss) and loss <= objective
        improvement = (objective - loss) / max(objective, 1e-30) if ok else 0.
        if ok:
            states, accepted_center, objective = candidates, mean, loss
            accepted_steps += rotatable * settings.inner_steps
        else:
            rejected += 1
        center = accepted_center
        del candidates, mean, sse, finite
        history.append({"outer_iteration": iteration, "objective": objective,
                        "relative_improvement": improvement, "accepted": ok,
                        "candidate_objective": loss if math.isfinite(loss) else None,
                        "elapsed_seconds": time.perf_counter() - started})
        if stop is not None and stop(history[-1]):
            reason = "benchmark_stop"
            break
        if ok and improvement <= settings.tol:
            converged, reason = True, "tolerance"
            break
        if not ok and iteration > 1:
            reason = "objective_increase" if math.isfinite(loss) else "nonfinite_candidate"
            break

    rotations = [None] * len(weights)
    final_losses = torch.empty(len(weights), dtype=torch.float64, device=device)
    if not rank and target is None and starting is None:
        final_losses.copy_(initial_losses.to(device))
    else:
        for i in static_indices:
            final_losses[i] = _sse(_move(z_all[i], device, profile), accepted_center)
    for group, host, state in zip(indices, z_batches, states, strict=True):
        z = _move(host, device, profile)
        u, v = (_move(param, device, profile) for param in state.factors)
        aligned = apply_loco(z, _runtime(u, v))
        final_losses[group] = (aligned - accepted_center).square().sum(
            dim=(-2, -1), dtype=torch.float64)
        host_u, host_v = (move(param, "cpu") for param in state.factors)
        for i, ui, vi in zip(group, host_u, host_v, strict=True):
            if torch.count_nonzero(vi):
                rotations[i] = {"rotation_type": "loco", "loco_u": ui.clone(), "loco_v": vi.clone()}
        del z, u, v, aligned
    final, initial_losses, energy = (move(value, "cpu") for value in (final_losses, initial_losses, energy))
    experts = [{"initial_alignment_loss": float(i / e.clamp_min(1e-30)),
                "final_alignment_loss": float(f / e.clamp_min(1e-30))}
               for i, f, e in zip(initial_losses, final, energy, strict=True)]
    times = dict(profile.finish())
    summary = dict(profile.counts)
    summary.update(times, objective_before=before, objective_after=objective,
        identity_mean_objective=identity_objective, initial_target_objective=initial_target_objective,
        normalization_denominator=denominator, objective_sse=objective * denominator,
        accepted_outer_iterations=len(history) - 1 - rejected,
        relative_improvement=(before - objective) / max(before, 1e-30),
        outer_iterations=len(history) - 1, stop_reason=reason, converged=converged,
        rejected_outer_iterations=rejected, optimizer_steps=steps, optimizer_expert_steps=expert_steps,
        accepted_optimizer_expert_steps=accepted_steps, execution_device=str(device),
        svd_calls=0, qr_calls=profile.counts["qr_calls"], backend="loco",
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0)
    for name in ("initialization_qr_seconds", "initialization_eigh_seconds", "linear_solve_seconds",
                 "adam_seconds", "transfer_seconds", "centroid_update_seconds",
                 "optimization_forward_seconds", "optimization_backward_seconds"):
        summary.setdefault(name, None if settings.profile == "minimal" and name in (
            "linear_solve_seconds", "adam_seconds", "initialization_qr_seconds",
            "initialization_eigh_seconds") else 0.)
    return LocoResult(rotations, experts, summary, history,
                      move(accepted_center, "cpu") if return_center else None,
                      z_all if return_normalized else None)


def fit_loco_gpa(weights, rank, *, device, settings=LocoSettings(), expert_ids=None, stop=None,
                 centroid_init="anchor", fixed_center=None, starting=None, normalized=False,
                 return_center=False, reset_peak_memory=True, return_normalized=False):
    if not weights or weights[0].ndim != 2 or any(w.shape != weights[0].shape for w in weights):
        raise ValueError("LoCO GPA requires equal weight matrices")
    rank = capped_rank(rank, weights[0].shape[1])
    ids = tuple(range(len(weights))) if expert_ids is None else tuple(expert_ids)
    if len(ids) != len(weights) or len(set(ids)) != len(ids):
        raise ValueError("provide one unique ID per active expert")
    if (centroid_init not in ("anchor", "mean")
            or (fixed_center is not None and (starting is not None or fixed_center.shape != weights[0].shape))
            or (starting is not None and (len(starting) != len(weights) or starting[0] is not None))):
        raise ValueError("invalid LoCO initialization")
    options = {}
    if centroid_init != "anchor" or fixed_center is not None or starting is not None or normalized or return_center or return_normalized:
        options = dict(centroid_init=centroid_init, target=fixed_center, starting=starting,
                       normalized_input=normalized, return_center=return_center, return_normalized=return_normalized)
    device = torch.device(device)
    mode_requested = settings.memory_mode
    limit = min(settings.expert_chunk_size, max(1, len(weights) - int(fixed_center is None)))
    retries, peak_allocated, peak_reserved = 0, 0, 0
    started = time.perf_counter()
    while True:
        mode, batch, workspace = _plan(weights, rank, device, settings, limit, mode_requested)
        try:
            result = _fit(weights, rank, device, settings, ids, mode, batch, stop,
                          started=started, reset_peak_memory=reset_peak_memory, **options)
        except RuntimeError as error:
            if device.type != "cuda" or not _oom(error):
                raise
            if batch > 1:
                limit = max(1, batch // 2)
            elif mode == "resident" and mode_requested == "auto":
                mode_requested = "staged"
                limit = min(settings.expert_chunk_size, max(1, len(weights) - int(fixed_center is None)))
            else:
                raise RuntimeError("LoCO CUDA OOM at batch size 1") from error
            retries += 1
            peak_allocated = max(peak_allocated, torch.cuda.max_memory_allocated(device))
            peak_reserved = max(peak_reserved, torch.cuda.max_memory_reserved(device))
        else:
            break
        torch.cuda.empty_cache()
    result.profile.update(alignment_seconds=time.perf_counter() - started,
        initialization=settings.init, profile_mode=settings.profile,
        memory_mode_requested=settings.memory_mode, memory_mode_used=mode,
        batch_size_requested=settings.expert_chunk_size, batch_size_used=batch,
        estimated_gpu_workspace_bytes=workspace if device.type == "cuda" else 0,
        oom_retry_count=retries, rotation_rank_capped=rank,
        peak_gpu_allocated_bytes=max(result.profile["peak_gpu_allocated_bytes"], peak_allocated),
        peak_gpu_reserved_bytes=max(result.profile["peak_gpu_reserved_bytes"], peak_reserved))
    return result


@torch.no_grad()
def loco_factor_diagnostics(weight, rotation, runtime=None, aligned_weight=None):
    """Use only the Cayley factors and small lifted Gram matrices."""
    from .loco_rotation import rotation_macs, rotation_storage_bytes
    from .loco_rotation import loco_runtime_bytes, loco_workspace_bytes

    row = dict(factor_rank=0, effective_rotation_rank=0, skew_symmetry_error=0.,
        qhat_orthogonality_error=0., gram_preservation_relative_error=0.,
        rotation_roundtrip_relative_error=0., nonfinite_factor_count=0, nonfinite_runtime_count=0,
        reduced_system_condition_1=None, diagnostic_eigh_calls=0,
        rotation_storage_bytes=rotation_storage_bytes(rotation),
        rotation_runtime_cached_bytes=loco_runtime_bytes(rotation),
        rotation_workspace_bytes_per_token=loco_workspace_bytes(rotation),
        rotation_macs_per_token=rotation_macs(rotation))
    if rotation is None:
        return row
    weight = weight.float()
    if runtime is None:
        u, v = (rotation[key].to(device=weight.device, dtype=torch.float32)
                for key in ("loco_u", "loco_v"))
        x, y, eye, system = cayley_system(u, v)
        h = solve_cayley(system, eye)
    else:
        x, y, h = runtime.x, runtime.y, runtime.h
        v, u = y.chunk(2, dim=-1)
        system = torch.eye(h.shape[-1], dtype=h.dtype, device=h.device) - y.T @ x
    finite = int((~u.isfinite()).sum() + (~v.isfinite()).sum())
    runtime_nonfinite = int((~h.isfinite()).sum())
    row.update(factor_rank=h.shape[-1], nonfinite_factor_count=finite,
               nonfinite_runtime_count=runtime_nonfinite)
    if finite or runtime_nonfinite:
        return row
    # XH = Y C because X=[U,-V] and Y=[V,U].
    top, bottom = h.double().chunk(2, dim=0)
    c = torch.cat((-bottom, top), dim=0)
    g = y.double().T @ y.double()
    q_defect = c + c.T + c.T @ g @ c
    gram_defect = c + c.T + c @ g @ c.T

    def lifted_norm(defect, basis_gram):
        product = defect @ basis_gram
        return (product * product.T).sum().clamp_min(0).sqrt()

    values, vectors = torch.linalg.eigh(g)
    root = (vectors * values.clamp_min(0).sqrt()) @ vectors.T
    small = root @ c @ root
    squared = torch.linalg.eigvalsh(small.T @ small).clamp_min(0)
    threshold = squared[-1].clamp_min(1.) * (weight.shape[-1] * torch.finfo(u.dtype).eps) ** 2
    projected = (weight @ y).double()
    gram_norm = torch.linalg.vector_norm(weight @ weight.T).clamp_min(1e-30)
    runtime = LocoRuntime(x, y, h)
    if aligned_weight is None:
        aligned_weight = apply_loco(weight, runtime)
    roundtrip = apply_loco(aligned_weight, runtime, transpose=True)
    row.update(effective_rotation_rank=int((squared > threshold).sum()),
        qhat_orthogonality_error=float(lifted_norm(q_defect, g)) / math.sqrt(weight.shape[-1]),
        gram_preservation_relative_error=float(
            lifted_norm(gram_defect, projected.T @ projected) / gram_norm),
        rotation_roundtrip_relative_error=float(
            (roundtrip - weight).norm() / weight.norm().clamp_min(1e-30)),
        reduced_system_condition_1=float(system.abs().sum(0).amax() * h.abs().sum(0).amax() / 2),
        diagnostic_eigh_calls=2)
    return row
