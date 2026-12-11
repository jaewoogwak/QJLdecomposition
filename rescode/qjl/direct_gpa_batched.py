"""Batched execution of the fixed-anchor Direct GPA algorithm."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import time

import torch
import torch.nn.functional as F

from .direct_gpa import DirectGPAResult, DirectGPASettings, NORM_EPS, _svd

ALGORITHM = "fixed-anchor-stiefel-procrustes-batched-v1"
_FALLBACKS = ("none", "symmetric_ritz", "gradient_with_symmetric_completion", "ambient")


@dataclass(frozen=True)
class BatchedGPAOptions:
    memory_mode: str = "auto"
    gpu_memory_fraction: float = .94
    profile: str = "minimal"
    line_search_mode: str = "compact"

    def __post_init__(self):
        if (self.memory_mode not in ("auto", "resident", "staged")
                or self.profile not in ("minimal", "detailed")
                or self.line_search_mode not in ("compact", "masked")
                or not 0 < self.gpu_memory_fraction <= 1):
            raise ValueError("invalid batched Direct GPA execution options")


class _Profile:
    """Stream timings resolved at the end of a fit, without per-op fences."""
    def __init__(self, device, detail):
        self.device, self.detail = device, detail
        self.events = defaultdict(list)
        self.times = Counter()
        self.counts = Counter()

    def start(self):
        if self.device.type != "cuda":
            return time.perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(self.device))
        return event

    @contextmanager
    def measure(self, name, *, essential=False):
        enabled = essential or self.detail == "detailed"
        start = self.start() if enabled else None
        yield
        if enabled:
            if self.device.type == "cuda":
                self.events[name].append((start, self.start()))
            else:
                self.times[name] += time.perf_counter() - start

    def finish(self):
        if self.events:
            torch.cuda.synchronize(self.device)
            for name, pairs in self.events.items():
                self.times[name] = sum(a.elapsed_time(b) for a, b in pairs) / 1e3
        return self.times


def _sym(x):
    return (x + x.mT) * .5


def squared_losses(value, reference):
    """Match the reference FP32 square and FP64 reduction, per expert."""
    return (value - reference).square_().sum(dim=(-2, -1), dtype=torch.float64)


def support_gradient(z, p, delta, error):
    """Batched analytical Euclidean gradient for the original objective."""
    return 2 * (z.mT @ ((error @ p) @ delta.mT) + error.mT @ ((z @ p) @ delta))


def _qf(x, profile):
    profile.counts["qr_calls"] += 1
    with profile.measure("qr_seconds"):
        return torch.linalg.qr(x, mode="reduced").Q


def _invalid_svd(parts):
    bad = ~torch.isfinite(parts[1]).all(dim=-1)
    for factor in (parts[0], parts[2]):
        # Orthogonal factors have bounded Frobenius norm. Checking the
        # reduction avoids building multiple factor-sized boolean temporaries.
        bad |= ~torch.isfinite(torch.linalg.vector_norm(factor, dim=(-2, -1)))
    return bad.nonzero(as_tuple=True)[0]


def _oom(error):
    return isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()


def _safe_svd(x, driver, profile):
    # cuSOLVER can reject an entire call. For nonfinite output retry just the
    # affected matrices. OOM is handled at projection scope to keep one seed.
    try:
        parts = _svd(x, driver)
    except (torch.linalg.LinAlgError, RuntimeError) as error:
        if not x.is_cuda or _oom(error):
            raise
        profile.counts["svd_fallback_count"] += 1
        parts = _svd(x, "gesvd")
        if _invalid_svd(parts).numel():
            raise RuntimeError("stable Direct GPA SVD returned nonfinite factors") from error
        return parts
    bad = _invalid_svd(parts)
    if bad.numel():
        if not x.is_cuda:
            raise RuntimeError("Direct GPA SVD returned nonfinite factors")
        profile.counts["svd_fallback_count"] += 1
        retry = _svd(x.index_select(0, bad), "gesvd")
        if _invalid_svd(retry).numel():
            raise RuntimeError("stable Direct GPA SVD returned nonfinite factors")
        for dest, src in zip(parts, retry, strict=True):
            dest.index_copy_(0, bad, src)
    return parts


def _apply(z, p, r):
    projected = z @ p
    return ((projected @ r - projected) @ p.mT).add_(z)


def _procrustes(z, center, p, identity, profile, driver):
    profile.counts["procrustes_calls"] += 1
    profile.counts["procrustes_expert_solves"] += z.shape[0]
    with profile.measure("procrustes_seconds"):
        zp = z @ p
        u, _, vh = _safe_svd(zp.mT @ (center @ p), driver, profile)
        r = u @ vh
    aligned = ((zp @ (r - identity)) @ p.mT).add_(z)
    return r, aligned, squared_losses(aligned, center)


def _initial_support(z, center, rank, generator, identity, profile, driver):
    batch, _, d = z.shape
    if rank == d:
        return (identity.expand(batch, -1, -1).clone(),
                torch.full((batch,), 3, dtype=torch.long, device=z.device))

    def cross(weight, v, sign):
        return weight.mT @ (center @ v) + sign * (center.T @ (weight @ v))

    width = min(max(2, d - 1), rank + 8)
    # Draw in expert order, using the same RNG call shape as the reference.
    # The matvecs, QR and SVD below operate on the whole batch.
    sample = torch.stack([torch.randn(d, width, generator=generator, device=z.device, dtype=z.dtype)
                          for _ in range(batch)])
    sketch = _qf(cross(z, sample, -1), profile)
    u, s, _ = _safe_svd(cross(z, sketch, -1), driver, profile)
    threshold = (s[:, :1] * 1e-5).clamp_min(1e-6)
    strong = (s > threshold).sum(dim=-1).clamp_max(rank)
    result = u[:, :, :rank].clone(memory_format=torch.contiguous_format)
    status = torch.zeros(batch, dtype=torch.long, device=z.device)
    needs = torch.ones_like(strong, dtype=torch.bool) if rank == 1 else strong < rank
    indices = needs.nonzero(as_tuple=True)[0]
    if not indices.numel():
        return result, status

    fallback_z, fallback_sample = z[indices], sample[indices]
    half = width // 2
    seeds = fallback_sample[:, :, :half]
    directions = torch.cat((seeds, .5 * cross(fallback_z, seeds, 1),
                            fallback_sample[:, :, 2 * half:]), dim=-1)
    search = _qf(directions, profile)
    _, vectors = torch.linalg.eigh(_sym(search.mT @ (.5 * cross(fallback_z, search, 1))))
    reflection = search @ vectors[:, :, :rank]
    result.index_copy_(0, indices, reflection)
    status[indices] = 1

    nonzero = (strong[indices] > 0).nonzero(as_tuple=True)[0]
    if nonzero.numel():
        targets = indices[nonzero]
        count = strong[targets, None]
        cols = torch.arange(rank, device=z.device)
        prefix = u[targets, :, :rank]
        ref = reflection[nonzero]
        completion = ref.gather(-1, (cols - count).clamp_min(0)[:, None, :].expand(-1, d, -1))
        gradient = _qf(torch.where((cols < count)[:, None, :], prefix, completion), profile)
        weights = fallback_z[nonzero]
        reflected_loss = _procrustes(weights, center, ref, identity, profile, driver)[2]
        gradient_loss = _procrustes(weights, center, gradient, identity, profile, driver)[2]
        use_reflection = reflected_loss < gradient_loss
        result[targets] = torch.where(use_reflection[:, None, None], ref, gradient)
        status[targets] = torch.where(use_reflection, 1, torch.where(count[:, 0] < rank, 2, 0))
    return result, status


def _choose(mask, candidate, old):
    return torch.where(mask[:, None, None], candidate, old)


def _backtrack(z, center, p, r, aligned, loss, tangent, active, identity,
               settings, profile, driver, mode):
    pending = active.clone()
    accepted = torch.zeros_like(active)
    rejected = torch.zeros_like(active, dtype=torch.long)
    steps = z.new_full((len(z),), settings.lr)
    with profile.measure("line_search_seconds"):
        for _ in range(settings.line_search_steps):
            # Compact selection has one dynamic GPU-to-host shape boundary.
            # On the first trial all active members may share the same step;
            # accepted lanes still leave the search independently.
            indices = pending.nonzero(as_tuple=True)[0] if mode == "compact" else None
            if (indices.numel() == 0 if indices is not None else not bool(pending.any())):
                break
            if indices is not None and indices.numel() == len(z):
                indices = None
            if indices is None:
                trial_p = _qf(p - (steps * pending)[:, None, None] * tangent, profile)
                trial_r, trial_aligned, trial_loss = _procrustes(
                    z, center, trial_p, identity, profile, driver)
                update = pending & (trial_loss < loss)
                p = _choose(update, trial_p, p)
                r = _choose(update, trial_r, r)
                aligned = _choose(update, trial_aligned, aligned)
                loss = torch.where(update, trial_loss, loss)
                accepted |= update
                pending &= ~update
                rejected += pending
                steps.mul_(.5)
            else:
                trial_p = _qf(p[indices] - steps[indices, None, None] * tangent[indices], profile)
                trial_r, trial_aligned, trial_loss = _procrustes(
                    z[indices], center, trial_p, identity, profile, driver)
                update = trial_loss < loss[indices]
                p[indices] = _choose(update, trial_p, p[indices])
                r[indices] = _choose(update, trial_r, r[indices])
                aligned[indices] = _choose(update, trial_aligned, aligned[indices])
                loss[indices] = torch.where(update, trial_loss, loss[indices])
                accepted[indices] = update
                pending[indices] = ~update
                rejected[indices] += ~update
                steps[indices] *= .5
            del trial_p, trial_r, trial_aligned, trial_loss
    return p, r, aligned, loss, accepted, rejected


def _expert_update(z, center, p, r, identity, settings, profile, driver, mode):
    aligned = _apply(z, p, r)
    loss = squared_losses(aligned, center)
    trial_r, trial_aligned, trial_loss = _procrustes(z, center, p, identity, profile, driver)
    keep = trial_loss <= loss
    r, aligned = _choose(keep, trial_r, r), _choose(keep, trial_aligned, aligned)
    loss = torch.where(keep, trial_loss, loss)
    del trial_r, trial_aligned, trial_loss
    # Clone the current P before compact scatter; the accepted outer state
    # remains untouched until the global center update passes its loss check.
    p = p.clone()
    accepted = torch.zeros(len(z), dtype=torch.long, device=z.device)
    rejected = torch.zeros_like(accepted)
    if p.shape[-1] != p.shape[-2]:
        active = torch.ones_like(keep)
        with profile.measure("p_optimization_seconds"):
            for iteration in range(settings.inner_iters):
                grad = support_gradient(z, p, r - identity, aligned - center)
                tangent = grad - p @ _sym(p.mT @ grad)
                del grad
                active &= torch.linalg.vector_norm(tangent, dim=(-2, -1)) > 1e-10
                p, r, aligned, loss, active, failures = _backtrack(
                    z, center, p, r, aligned, loss, tangent, active, identity,
                    settings, profile, driver, mode)
                accepted += active
                rejected += failures
                del tangent
                if iteration + 1 < settings.inner_iters and not bool(active.any()):
                    break
    return p, r, aligned, loss, accepted, rejected


def _workspace_bytes(shape, rank, active, batch, memory_mode):
    m, d = shape
    sketch = min(d, rank + 8)
    resident = (active * m * d + 3 * active * d * rank + 2 * active * rank**2
                if memory_mode == "resident" else 0)
    # Candidate/rollback factors, indexed subsets, loss/gradient buffers and
    # headroom for batched SVD/QR library workspace and FP64 reductions.
    workspace = 4 * m * d + batch * (9 * m * d + 10 * (m + d) * sketch + 12 * sketch**2)
    return int(4 * (workspace + resident) * 1.25) + 128 * 1024**2


def _find_plan(shape, rank, active, requested, memory_mode, budget):
    modes = ("resident", "staged") if memory_mode == "auto" else (memory_mode,)
    for batch in range(min(requested, active - 1), 0, -1):
        for mode in modes:
            if _workspace_bytes(shape, rank, active, batch, mode) <= budget:
                return mode, batch
    raise MemoryError("Direct GPA cannot fit batch size 1 in its GPU workspace budget. "
                      "Release GPU memory or use --direct-memory-mode staged.")


def _to(tensor, device, profile):
    if tensor.device == device:
        return tensor
    with profile.measure("transfer_seconds", essential=True):
        if tensor.is_cuda and device.type == "cpu":
            target = torch.empty_like(tensor, device=device, pin_memory=True)
            return target.copy_(tensor, non_blocking=True)
        return tensor.to(device, non_blocking=True)


def _normalize(weights, batch):
    normalized = torch.stack([w.detach().to(device="cpu", dtype=torch.float32) for w in weights])
    for chunk in normalized.split(batch):
        F.normalize(chunk, dim=-1, eps=NORM_EPS, out=chunk)
    center = sum(normalized.unbind()) / len(normalized)
    energy = torch.cat([x.square().sum(dim=(-2, -1), dtype=torch.float64)
                        for x in normalized.split(batch)])
    losses = torch.cat([squared_losses(x, center) for x in normalized.split(batch)])
    return normalized, center, energy, losses


def _fit(weights, rank, device, settings, driver, options, mode, batch):
    profile = _Profile(device, options.profile)
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    storage = device if mode == "resident" else torch.device("cpu")
    n = len(weights)
    history = []
    with profile.measure("gpu_stream_seconds" if device.type == "cuda" else "fit_cpu_seconds", essential=True):
        z_cpu, original_center, energy, before_losses = _normalize(weights, batch)
        denom = max(float(energy.sum()), 1e-30)
        before = objective = float(before_losses.sum()) / denom
        z_all = _to(z_cpu, storage, profile)
        del z_cpu
        z_batches = list(z_all[1:].split(batch))
        anchor = center = _to(z_all[0], device, profile)
        identity = torch.eye(rank, dtype=torch.float32, device=device)
        stored_identity = _to(identity, storage, profile)
        generator = torch.Generator(device=device).manual_seed(settings.seed)
        states, originals, fallbacks = [], [], []
        initialized = time.perf_counter()
        with profile.measure("initialization_stream_seconds", essential=True):
            for host in z_batches:
                z = _to(host, device, profile)
                p, code = _initial_support(z, center, rank, generator, identity, profile, driver)
                p = _to(p, storage, profile)
                originals.append(p)
                states.append((p, stored_identity.expand(len(z), -1, -1)))
                fallbacks.append(code)
                del z
        initialization_wall = time.perf_counter() - initialized
        history.append({"outer_iteration": 0, "objective": objective, "relative_improvement": 0.,
                        "elapsed_seconds": time.perf_counter() - started, "accepted": True})
        accepted = torch.zeros(n - 1, dtype=torch.long, device=device)
        rejected = torch.zeros_like(accepted)
        rolled_back = torch.zeros_like(accepted)
        converged, reason = False, "max_iterations"
        for iteration in range(1, settings.outer_iters + 1):
            summed, fixed_loss = anchor.clone(), squared_losses(anchor, center)
            candidates, updates = [], []
            offset = 0
            for host, (old_p, old_r) in zip(z_batches, states, strict=True):
                z = _to(host, device, profile)
                p = _to(old_p, device, profile)
                r = _to(old_r, device, profile)
                p, r, aligned, loss, ok, failures = _expert_update(
                    z, center, p, r, identity, settings, profile, driver, options.line_search_mode)
                summed.add_(aligned.sum(dim=0))
                fixed_loss.add_(loss.sum())
                candidates.append((_to(p, storage, profile), _to(r, storage, profile)))
                updates.append(ok)
                rejected[offset:offset + len(z)] += failures
                offset += len(z)
                del z, p, r, aligned, loss
            new_center = summed / n
            candidate = float((fixed_loss - n * squared_losses(new_center, center)).clamp_min(0.) / denom)
            accept = candidate <= objective
            improvement = (objective - candidate) / max(objective, 1e-30) if accept else 0.
            if accept:
                states, center, objective = candidates, new_center, candidate
                accepted += torch.cat(updates)
            else:
                rolled_back += torch.cat(updates)
                if iteration == 1:
                    center = _to(original_center, device, profile)
                else:
                    reason = "objective_increase"
            del candidates, updates, summed, new_center
            history.append({"outer_iteration": iteration, "objective": objective,
                            "relative_improvement": improvement, "elapsed_seconds": time.perf_counter() - started,
                            "candidate_objective": candidate, "accepted": accept})
            if accept and improvement <= settings.tol:
                converged, reason = True, "tolerance"
                break
            if not accept and iteration > 1:
                break

        overlaps, final_losses, factors = [], [squared_losses(anchor, center).reshape(1)], []
        for host, initial_p, (p, r) in zip(z_batches, originals, states, strict=True):
            overlap = (initial_p.mT @ p).square().sum(dim=(-2, -1)) / rank
            overlaps.append(_to(overlap, device, profile))
            z = _to(host, device, profile)
            gpu_p, gpu_r = _to(p, device, profile), _to(r, device, profile)
            final_losses.append(squared_losses(_apply(z, gpu_p, gpu_r), center))
            factors.append((_to(p, torch.device("cpu"), profile), _to(r, torch.device("cpu"), profile)))
            del z, gpu_p, gpu_r
        counters = torch.stack((accepted, rejected, rolled_back, torch.cat(fallbacks))).cpu().tolist()
        overlap_values = torch.cat(overlaps).cpu().tolist()
        final = (torch.cat(final_losses).cpu() / energy.clamp_min(1e-30)).tolist()

    times = profile.finish()
    deltas = (before_losses / energy.clamp_min(1e-30)).tolist()
    eye = torch.eye(rank, dtype=torch.float32)
    rotations = [None]
    for p, r in factors:
        rotations.extend(None if torch.equal(ri, eye) else {"p": pi.clone(), "r": ri.clone()}
                         for pi, ri in zip(p, r, strict=True))
    experts = [{"initialization_fallback": "anchor", "initial_alignment_loss": deltas[0],
                "final_alignment_loss": final[0], "accepted_p_updates": 0, "rejected_p_updates": 0,
                "rolled_back_p_updates": 0}]
    for j in range(n - 1):
        experts.append({"initialization_fallback": _FALLBACKS[counters[3][j]],
            "initial_alignment_loss": deltas[j+1], "final_alignment_loss": final[j+1],
            "support_overlap": overlap_values[j], "accepted_p_updates": counters[0][j],
            "rejected_p_updates": counters[1][j], "rolled_back_p_updates": counters[2][j]})
    summary = dict(profile.counts)
    summary.update(times)
    summary.update(objective_before=before, objective_after=objective, outer_iterations=len(history) - 1,
        converged=converged, stop_reason=reason, initialization_seconds=initialization_wall,
        alignment_seconds=time.perf_counter() - started, execution_device=str(device),
        peak_gpu_allocated_bytes=(torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0),
        peak_gpu_reserved_bytes=(torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0),
        accepted_p_updates=sum(counters[0]), rejected_p_updates=sum(counters[1]),
        rolled_back_p_updates=sum(counters[2]))
    return DirectGPAResult(rotations, experts, summary, history)


@torch.no_grad()
def fit_direct_gpa_batched(weights, rank, *, device, settings=DirectGPASettings(),
                           svd_driver="gesvd", options=BatchedGPAOptions()):
    if (len(weights) < 2 or weights[0].ndim != 2 or not 1 <= rank <= weights[0].shape[1]
            or any(w.ndim != 2 or w.shape != weights[0].shape for w in weights)):
        raise ValueError("Direct GPA requires two or more equal matrices and a valid rank")
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    requested = settings.expert_chunk_size
    limit = min(requested, len(weights) - 1)
    retry_count, peak_retried, reserved_retried = 0, 0, 0
    started = time.perf_counter()
    memory_mode = options.memory_mode
    while True:
        budget = float("inf")
        if device.type == "cuda":
            free, total = torch.cuda.mem_get_info(device)
            allocated = torch.cuda.memory_allocated(device)
            reusable = torch.cuda.memory_reserved(device) - allocated
            budget = min(free + reusable, int(options.gpu_memory_fraction * total) - allocated)
        mode, batch = _find_plan(weights[0].shape, rank, len(weights), limit, memory_mode, budget)
        try:
            result = _fit(weights, rank, device, settings, svd_driver, options, mode, batch)
        except RuntimeError as error:
            if device.type != "cuda" or not _oom(error):
                raise
            if batch > 1:
                limit = max(1, batch // 2)
            elif options.memory_mode == "auto" and mode == "resident":
                memory_mode = "staged"
            else:
                raise RuntimeError("Direct GPA CUDA OOM at batch size 1. Release GPU memory "
                                   "or select staged mode if using resident.") from error
            retry_count += 1
            peak_retried = max(peak_retried, torch.cuda.max_memory_allocated(device))
            reserved_retried = max(reserved_retried, torch.cuda.max_memory_reserved(device))
        else:
            break
        # The failed projection's GPU tensors and traceback are no longer held.
        torch.cuda.empty_cache()

    result.profile.update(backend="batched", memory_mode_requested=options.memory_mode,
        memory_mode_used=mode, active_expert_count=len(weights), batch_size_requested=requested,
        batch_size_used=batch, profile_mode=options.profile, line_search_mode=options.line_search_mode,
        svd_driver=svd_driver, oom_retry_count=retry_count, alignment_seconds=time.perf_counter() - started,
        peak_gpu_allocated_bytes=max(result.profile["peak_gpu_allocated_bytes"], peak_retried),
        peak_gpu_reserved_bytes=max(result.profile["peak_gpu_reserved_bytes"], reserved_retried))
    for field in ("procrustes_calls", "procrustes_expert_solves", "qr_calls", "svd_fallback_count"):
        result.profile.setdefault(field, 0)
    for field in ("procrustes_seconds", "qr_seconds", "p_optimization_seconds", "line_search_seconds"):
        result.profile.setdefault(field, None if options.profile == "minimal" else 0.)
    result.profile.setdefault("transfer_seconds", 0.)
    return result
