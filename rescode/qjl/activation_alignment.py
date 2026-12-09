"""Block-wise row-normalized orthogonal alignment for activation bundles."""
import itertools
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base_bundle_model import BundledBaseExpert
from .activation_butterfly import ButterflyRotation, apply_butterfly
from .gpa_solvers import choose_svd_driver, polar_factor, svd_polar

ALIGNMENT_MAX_ITERATIONS = 20
ALIGNMENT_TOL = 1e-5
_AUTO_SOLVER_APPROVAL = {}


def right_rotate(x, q):
    """Right multiply by a block diagonal Q without materializing dense Q."""
    if q is None:
        return x
    b = q.shape[-1]
    n = x.shape[-1]
    full, tail = divmod(n, b)
    if q.ndim != 3 or q.shape[-2] != b or q.shape[0] != full + bool(tail):
        raise ValueError("alignment blocks do not match input dimension")
    pieces = []
    if full:
        pieces.append(torch.einsum("...bi,bij->...bj",
                      x[..., :full * b].float().reshape(*x.shape[:-1], full, b),
                      q[:full].float()).reshape(*x.shape[:-1], full * b))
    if tail:
        pieces.append(x[..., full * b:].float() @ q[full, :tail, :tail].float())
    return torch.cat(pieces, dim=-1)


def rotate_covariance(c, q):
    if q is None:
        return c
    result = rotate_rows(rotate_rows(c, q).T, q).T
    return (result + result.T) * .5


def rotate_rows(x, rotation, inverse=False):
    if rotation is None:
        return x
    if isinstance(rotation, dict):
        if rotation.get("type") != "butterfly":
            raise ValueError("unknown alignment rotation format")
        return apply_butterfly(x.float(), rotation["angles"], inverse=inverse)
    return right_rotate(x, rotation.transpose(-1, -2) if inverse else rotation)


def activation_cross_blocks(z, covariances, center, block_size, weighted=None):
    """Diagonal blocks of C Z^T M, retaining every off-diagonal covariance term."""
    if weighted is None:
        weighted = z @ covariances
    return [weighted[..., lo:hi].transpose(-1, -2) @ center[:, lo:hi]
            for lo in range(0, z.shape[-1], block_size)
            for hi in (min(lo + block_size, z.shape[-1]),)]


def _center_losses(z, covariances, rotations):
    aligned = torch.stack([right_rotate(zi, qi) for zi, qi in zip(z, rotations)])
    center = aligned.mean(0)
    weight = float((aligned - center).square().sum() /
                   z.square().sum().clamp_min(1e-30))
    if covariances is None:
        return center, weight, None
    original_center = torch.stack([right_rotate(center, qi.transpose(-1, -2)
                                               if qi is not None else None)
                                   for qi in rotations])
    error = z - original_center
    numerator = (error @ covariances * error).sum().clamp_min(0)
    denominator = (z @ covariances * z).sum().clamp_min(1e-30)
    return center, weight, float(numerator / denominator)


def gpa_center_metrics(weights, rotations, calibration=None, heldout=None):
    """Evaluate a full-precision GPA center in each expert's original input space."""
    z = torch.stack([F.normalize(w.float(), dim=1, eps=1e-12) for w in weights])
    _, weight_loss, _ = _center_losses(z, None, rotations)
    result = {"alignment_fp_center_weight_loss": weight_loss}
    center = torch.stack([right_rotate(zi, qi) for zi, qi in zip(z, rotations)]).mean(0)
    for name, covariances in (("calibration", calibration), ("heldout", heldout)):
        if covariances is None:
            continue
        valid = [i for i, ci in enumerate(covariances) if ci is not None]
        if not valid:
            continue
        ci = torch.stack([covariances[i].float() for i in valid])
        original_center = torch.stack([right_rotate(center, qi.transpose(-1, -2)
                                                   if qi is not None else None)
                                       for qi in rotations])
        error = z[valid] - original_center[valid]
        numerator = (error @ ci * error).sum().clamp_min(0)
        denominator = (z[valid] @ ci * z[valid]).sum().clamp_min(1e-30)
        result[f"alignment_fp_center_{name}_activation_loss"] = float(numerator / denominator)
        result[f"alignment_fp_center_{name}_activation_error_fro"] = float(numerator.sqrt())
    return result


def _activation_simple_gpa(weights, covariances, block_size, max_iterations,
                           tol, svd_driver, validation_scope):
    k = len(weights)
    z = torch.stack([F.normalize(w.float(), dim=1, eps=1e-12) for w in weights])
    if not torch.isfinite(z).all():
        raise ValueError("GPA weights contain NaN or Inf")
    m, n = z.shape[-2:]
    if covariances is None or len(covariances) != k:
        raise ValueError("activation-simple GPA requires one calibration covariance per expert")
    c = torch.stack([ci.to(z.device, dtype=torch.float32) for ci in covariances])
    if c.shape != (k, n, n) or not torch.isfinite(c).all():
        raise ValueError("GPA covariance has wrong shape or NaN/Inf")
    if not torch.allclose(c, c.transpose(-1, -2), atol=1e-4, rtol=1e-4):
        raise ValueError("GPA covariance must be symmetric")
    c = (c + c.transpose(-1, -2)) * .5
    zero_covariance = [i for i in range(k) if float(c[i].abs().max()) == 0.]
    if zero_covariance:
        c[zero_covariance] = torch.eye(n, device=z.device)
    weighted = z @ c  # Includes cross-block covariance, computed once.
    center = z[0]
    _, initial_weight, initial_activation = _center_losses(
        z, c, [None] * k)
    history = []
    driver_metadata = {}
    fallback_reasons = []
    previous = None
    relative_change = None
    converged = False
    blocks = None
    for iteration in range(max_iterations):
        current = []
        for block_id, cross in enumerate(activation_cross_blocks(
                z, c, center, block_size, weighted=weighted)):
            driver = svd_driver
            if driver == "auto":
                driver, metadata = choose_svd_driver(cross,
                    scope=(validation_scope, "activation-simple", block_id))
                driver_metadata.update(metadata)
            try:
                q, _ = polar_factor(cross, driver, "svd")
                if not torch.isfinite(q).all():
                    raise RuntimeError("nonfinite_polar")
            except RuntimeError as error:
                if driver == "gesvd":
                    raise
                q = svd_polar(cross, "gesvd")
                if not torch.isfinite(q).all():
                    raise RuntimeError("nonfinite GPA polar after gesvd fallback") from error
                fallback_reasons.append(f"block_{block_id}:{error}")
            if q.shape[-1] < block_size:
                padded = torch.eye(block_size, device=q.device).expand(
                    k, block_size, block_size).clone()
                padded[:, :q.shape[-1], :q.shape[-1]] = q
                q = padded
            current.append(q)
        blocks = torch.stack(current, dim=1)
        rotations = [blocks[i] for i in range(k)]
        center, weight_loss, activation_loss = _center_losses(z, c, rotations)
        history.append({"iteration": iteration + 1, "scope": "full",
                        "weight_alignment_loss": weight_loss,
                        "activation_alignment_loss": activation_loss})
        if previous is not None:
            relative_change = abs(previous - activation_loss) / max(abs(previous), 1e-12)
            if relative_change <= tol:
                converged = True
                break
        previous = activation_loss
    blocks = blocks @ blocks[0].transpose(-1, -2).unsqueeze(0)
    rotations = [None] + [blocks[i].contiguous() for i in range(1, k)]
    _, final_weight, final_activation = _center_losses(z, c, rotations)
    return rotations, {
        "alignment_iterations": len(history),
        "alignment_gpa_loss": final_weight,
        "alignment_activation_loss": final_activation,
        "alignment_initial_objective": initial_weight,
        "alignment_initial_activation_loss": initial_activation,
        "alignment_objective_relative_change": relative_change,
        "alignment_converged": converged,
        "alignment_iteration_history": history,
        "gpa_solver_used": "legacy", "gpa_completion": "identity_or_full",
        "gpa_solver_reasons": ["activation_simple_full_covariance"],
        "gpa_svd_driver_used": svd_driver,
        "gpa_qdwh_fallback_count": 0,
        "gpa_qdwh_fallback_reasons": {},
        "gpa_polar_fallback_count": len(fallback_reasons),
        "gpa_polar_fallback_reasons": fallback_reasons,
        "gpa_identity_covariance_fallback_slots": zero_covariance,
        **driver_metadata}


@torch.no_grad()
def block_gpa(weights, block_size, max_iterations=ALIGNMENT_MAX_ITERATIONS,
              tol=ALIGNMENT_TOL, solver="legacy", svd_driver="gesvdj",
              polar_backend="svd", validation_scope=None, *,
              objective="weight", covariances=None, progress=None,
              expert_chunk_size=None, profile_iterations=False):
    """Fit FP32 block GPA, using an identity-padded final partial block."""
    if len(weights) < 2 or block_size < 1 or max_iterations < 1 or tol < 0:
        raise ValueError("invalid alignment group, block size or iteration count")
    if solver not in ("legacy", "qr-reduced", "qr-hybrid", "auto"):
        raise ValueError(f"unknown GPA solver: {solver}")
    if objective not in ("weight", "activation-simple"):
        raise ValueError(f"unknown GPA objective: {objective}")
    if expert_chunk_size is not None and (expert_chunk_size < 1 or
            solver != "legacy" or polar_backend != "svd" or objective != "weight"):
        raise ValueError("expert chunks require legacy weight GPA with SVD polar backend")
    m, n = weights[0].shape
    if any(w.shape != (m, n) for w in weights):
        raise ValueError("alignment weights must have the same shape")
    if objective == "activation-simple":
        if solver != "legacy" or polar_backend != "svd":
            raise ValueError("activation-simple GPA requires legacy solver and SVD polar backend")
        return _activation_simple_gpa(weights, covariances, block_size,
                                      max_iterations, tol, svd_driver, validation_scope)
    if solver == "auto" and block_size >= n and m < n:
        key = (weights[0].device, m, n, len(weights), svd_driver, polar_backend,
               validation_scope)
        if key not in _AUTO_SOLVER_APPROVAL:
            reduced_error = None
            try:
                reduced_q, reduced_metrics = block_gpa(weights, block_size, max_iterations,
                    tol, solver="qr-reduced", svd_driver=svd_driver,
                    polar_backend=polar_backend, validation_scope=validation_scope,
                    covariances=covariances)
            except (RuntimeError, ValueError) as error:
                reduced_error = str(error)
            legacy_q, legacy_metrics = block_gpa(weights, block_size, max_iterations,
                tol, solver="legacy", svd_driver=svd_driver,
                polar_backend=polar_backend, validation_scope=validation_scope,
                covariances=covariances)
            if reduced_error is None:
                objective_gap = abs(reduced_metrics["alignment_gpa_loss"] -
                                    legacy_metrics["alignment_gpa_loss"])
                aligned_gap = max(float((right_rotate(w, qr) - right_rotate(w, old)).norm() /
                                        w.norm().clamp_min(1e-30))
                                  for w, qr, old in zip(weights, reduced_q, legacy_q))
                # The downstream sign vote is sensitive to small aligned
                # differences, so require near-identical aligned weights.
                approved = (objective_gap <= 1e-6 and aligned_gap <= 1e-5 and
                            reduced_metrics["alignment_converged"] and
                            legacy_metrics["alignment_converged"])
            else:
                objective_gap = aligned_gap = None
                approved = False
            reason = (None if approved else reduced_error or
                      "reference_objective_or_alignment_validation_failed")
            _AUTO_SOLVER_APPROVAL[key] = (approved, objective_gap, aligned_gap, reason)
            selected_q, selected_metrics = ((reduced_q, reduced_metrics) if approved else
                                            (legacy_q, legacy_metrics))
        else:
            approved, objective_gap, aligned_gap, reason = _AUTO_SOLVER_APPROVAL[key]
            selected_q, selected_metrics = block_gpa(weights, block_size,
                max_iterations, tol, solver="qr-reduced" if approved else "legacy",
                svd_driver=svd_driver, polar_backend=polar_backend,
                validation_scope=validation_scope, covariances=covariances)
        approved, objective_gap, aligned_gap, reason = _AUTO_SOLVER_APPROVAL[key]
        selected_metrics.update({"gpa_auto_approved": approved,
                                 "gpa_auto_objective_gap": objective_gap,
                                 "gpa_auto_aligned_relative_gap": aligned_gap,
                                 "gpa_auto_fallback_reason": reason})
        return selected_q, selected_metrics
    b = block_size
    z_all = torch.stack([F.normalize(w.float(), dim=1, eps=1e-12)
                         for w in weights])
    full, tail = divmod(n, b)
    groups = []
    if full:
        groups.append(z_all[..., :full * b].reshape(len(weights), m, full, b)
                      .permute(0, 2, 1, 3).contiguous())
    if tail:
        groups.append(z_all[..., full * b:].unsqueeze(1))
    total = z_all.square().sum().clamp_min(1e-30)
    blocks = []
    final_numerator = initial_numerator = 0.
    iterations = []
    relative_changes = []
    converged_all = True
    solver_reasons = []
    driver_metadata = {}
    qdwh_fallbacks = 0
    qdwh_reasons = {}
    hybrid_nonreduced_svd_count = 0
    hybrid_completion_svd_count = 0
    iteration_history = []
    iteration_profile = []
    block_start = 0
    for z in groups:
        block_index = block_start // b
        active_dim, block_count = z.shape[-1], z.shape[1]
        block_total = z.square().sum().clamp_min(1e-30)
        initial_center = z.mean(0)
        initial_numerator += float((z - initial_center).square().sum())
        reduced = solver in ("qr-reduced", "qr-hybrid", "auto") and z.shape[-1] > m
        block_covariance = (torch.stack([torch.stack([
            ci[block_start + j * active_dim:block_start + (j + 1) * active_dim,
               block_start + j * active_dim:block_start + (j + 1) * active_dim].to(
                   z.device, dtype=torch.float32)
            for j in range(block_count)]) for ci in covariances])
            if covariances is not None and not reduced else None)
        block_start += block_count * active_dim
        if reduced:
            # Z_i^T=P_i[R_i;0]. The GPA center remains in the anchor's row
            # space, so the polar step needs only R_i C (m by m).
            frame, triangular = torch.linalg.qr(z.transpose(-1, -2), mode="complete")
            small = triangular[..., :m, :].transpose(-1, -2).contiguous()
            z_work = small
            center = small[0]
            solver_reasons.append("qr_reduced_full_row_rank_coordinates")
        else:
            z_work = z
            center = z[0]
            solver_reasons.append("legacy_down_or_blockwise" if solver != "legacy" else "legacy_requested")
        previous = None
        converged = False
        relative_change = None
        for iteration in range(max_iterations):
            iteration_started = time.perf_counter() if profile_iterations else None
            cross = (z_work.transpose(-1, -2) @ center
                     if expert_chunk_size is None else None)
            driver = svd_driver
            if driver == "auto":
                sample_cross = (cross if cross is not None else
                    z_work[:min(expert_chunk_size, len(weights))].transpose(-1, -2) @ center)
                driver, metadata = choose_svd_driver(sample_cross,
                    scope=(validation_scope, reduced))
                driver_metadata.update(metadata)
            structurally_rank_deficient = (polar_backend == "qdwh" and not reduced and
                                           cross.shape[-1] > m)
            # The hybrid keeps the legacy polar path for the non-reduced
            # (Down) projection. QDWH is internally converged there, but its
            # numerically different factor changes the outer GPA trajectory.
            actual_backend = ("svd" if structurally_rank_deficient or
                              (solver == "qr-hybrid" and not reduced) else polar_backend)
            if expert_chunk_size is None:
                q, polar_metadata = polar_factor(cross, driver, actual_backend)
                aligned = z_work @ q
                center = aligned.mean(0)
            else:
                # Every expert sees the same center within this outer iteration.
                # Only after all polar factors are fitted is the center updated.
                pieces = []
                center_sum = torch.zeros_like(center)
                for lo in range(0, len(weights), expert_chunk_size):
                    zi = z_work[lo:lo + expert_chunk_size]
                    qi, _ = polar_factor(zi.transpose(-1, -2) @ center,
                                         driver, actual_backend)
                    pieces.append(qi)
                    center_sum.add_((zi @ qi).sum(0))
                q = torch.cat(pieces, dim=0)
                center = center_sum / len(weights)
                polar_metadata = {"gpa_qdwh_fallback_count": 0}
            if solver == "qr-hybrid" and not reduced and polar_backend == "qdwh":
                hybrid_nonreduced_svd_count += cross.numel() // (cross.shape[-1] ** 2)
            if structurally_rank_deficient:
                count = cross.numel() // (cross.shape[-1] ** 2)
                qdwh_fallbacks += count
                qdwh_reasons["structural_rank_deficiency"] = (
                    qdwh_reasons.get("structural_rank_deficiency", 0) + count)
            qdwh_fallbacks += polar_metadata.get("gpa_qdwh_fallback_count", 0)
            for reason in polar_metadata.get("gpa_qdwh_fallback_reasons", ()):
                qdwh_reasons[reason] = qdwh_reasons.get(reason, 0) + 1
            # Orthogonality preserves ||z||_F. This is exactly the same GPA
            # objective without materializing the large centered tensor.
            loss = float(1. - z.shape[0] * center.square().sum() / block_total)
            block_activation_loss = None
            if block_covariance is not None and not reduced:
                original_center = center.unsqueeze(0) @ q.transpose(-1, -2)
                error = z - original_center
                numerator = (error @ block_covariance * error).sum(dim=(0, 2, 3)).clamp_min(0)
                denominator = (z @ block_covariance * z).sum(dim=(0, 2, 3)).clamp_min(1e-30)
                block_activation_loss = (numerator / denominator).tolist()
            block_weight_loss = ((z_work - center.unsqueeze(0)).square().sum(dim=(0, 2, 3)) /
                                 z_work.square().sum(dim=(0, 2, 3)).clamp_min(1e-30)).tolist()
            iteration_history.extend({"block": block_index + j,
                                      "iteration": iteration + 1, "scope": "block",
                                      "weight_alignment_loss": float(block_weight_loss[j]),
                                      "activation_alignment_loss": (None if block_activation_loss is None
                                                                   else float(block_activation_loss[j]))}
                                     for j in range(block_count))
            if profile_iterations:
                iteration_profile.append({"block": block_index,
                    "iteration": iteration + 1,
                    "seconds": time.perf_counter() - iteration_started,
                    "gpu_allocated_bytes": (torch.cuda.memory_allocated(z.device)
                                            if z.is_cuda else 0),
                    "gpu_reserved_bytes": (torch.cuda.memory_reserved(z.device)
                                           if z.is_cuda else 0),
                    "gpu_peak_allocated_bytes": (torch.cuda.max_memory_allocated(z.device)
                                                 if z.is_cuda else 0)})
            if progress is not None:
                progress(block_index, iteration + 1, block_count, max_iterations)
            if previous is not None:
                relative_change = abs(previous - loss) / max(abs(previous), 1e-12)
                if relative_change <= tol:
                    converged = True
                    break
            previous = loss
        if reduced and solver == "qr-hybrid":
            # The reduced center is expressed in the anchor's QR coordinates.
            # Map it back before the one full-size SVD. Its rank-m row space
            # determines the fitted alignment; the SVD supplies the otherwise
            # unconstrained null-space completion used by legacy GPA.
            anchor_frame = frame[0, ..., :, :m]
            center_full = center @ anchor_frame.transpose(-1, -2)
            full_cross = z.transpose(-1, -2) @ center_full
            q = polar_factor(full_cross, driver, "svd")[0]
            hybrid_completion_svd_count += full_cross.numel() // (full_cross.shape[-1] ** 2)
            q = q @ q[0].transpose(-1, -2)
        else:
            q = q @ q[0].transpose(-1, -2)
        if reduced and solver != "qr-hybrid":
            identity = torch.eye(z.shape[-1] - m, device=q.device, dtype=q.dtype)
            transforms = torch.zeros_like(frame)
            transforms[..., :m, :m] = q
            transforms[..., m:, m:] = identity
            q = frame @ transforms @ frame[0].transpose(-1, -2)
        if reduced and solver == "qr-hybrid":
            # Report the objective of the emitted rotations, including the
            # final SVD step, rather than the preceding reduced iteration.
            final_center = (z @ q).mean(0)
            loss = float(1. - z.shape[0] * final_center.square().sum() / block_total)
        if q.shape[-1] < b:
            padded = torch.eye(b, device=q.device, dtype=q.dtype).expand(
                len(weights), z.shape[1], b, b).clone()
            padded[..., :q.shape[-1], :q.shape[-1]] = q
            q = padded
        blocks.append(q)
        final_numerator += loss * float(block_total)
        iterations.append(iteration + 1)
        if relative_change is not None:
            relative_changes.append(relative_change)
        converged_all &= converged
    rotations = torch.cat(blocks, dim=1)
    result_rotations = [None] + [rotations[i].contiguous() for i in range(1, len(weights))]
    activation_loss = None
    if covariances is not None:
        _, _, activation_loss = _center_losses(z_all, torch.stack([
            ci.to(z_all.device, dtype=torch.float32) for ci in covariances]),
            result_rotations)
    return result_rotations, {
        "alignment_iterations": max(iterations),
        "alignment_gpa_loss": final_numerator / float(total),
        "alignment_initial_objective": initial_numerator / float(total),
        "alignment_objective_relative_change": max(relative_changes, default=None),
        "alignment_converged": converged_all,
        "alignment_activation_loss": activation_loss,
        "alignment_iteration_history": iteration_history,
        "alignment_iteration_profile": iteration_profile,
        "gpa_expert_chunk_size": expert_chunk_size,
        "gpa_solver_used": (solver if any("qr_reduced" in x for x in solver_reasons)
                            else "legacy"),
        "gpa_completion": ("final_full_svd" if solver == "qr-hybrid" and
                           any("qr_reduced" in x for x in solver_reasons) else "identity_or_full"),
        "gpa_hybrid_nonreduced_svd_count": hybrid_nonreduced_svd_count,
        "gpa_hybrid_completion_svd_count": hybrid_completion_svd_count,
        "gpa_solver_reasons": solver_reasons,
        "gpa_svd_driver_used": driver,
        "gpa_qdwh_fallback_count": qdwh_fallbacks,
        "gpa_qdwh_fallback_reasons": qdwh_reasons,
        **driver_metadata}


def similarity_metrics(weights, signs, suffix):
    pairs = list(itertools.combinations(range(len(weights)), 2))
    normalized = [F.normalize(w.float(), dim=1, eps=1e-12) for w in weights]
    row_cos = torch.cat([(normalized[i] * normalized[j]).sum(1).clamp(-1, 1)
                         for i, j in pairs])
    matrix_cos = torch.stack([F.cosine_similarity(weights[i].float().flatten(),
                                                  weights[j].float().flatten(), dim=0)
                              for i, j in pairs])
    pair_agree = sum(float((signs[i] == signs[j]).float().mean())
                     for i, j in pairs) / len(pairs)
    unanimous = float(torch.stack([(s == signs[0]) for s in signs[1:]])
                      .all(0).float().mean())
    ones = torch.stack(signs).sum(0, dtype=torch.int16)
    majority_preservation = float(torch.maximum(ones, len(signs) - ones).float().mean() / len(signs))
    result = {"majority_bit_preservation_" + suffix: majority_preservation,
            "matrix_cosine_" + suffix: float(matrix_cos.mean()),
            "row_cosine_" + suffix: float(row_cos.mean()),
            "row_cosine_std_" + suffix: float(row_cos.std(unbiased=False)),
            "row_cosine_p10_" + suffix: float(torch.quantile(row_cos, .10)),
            "row_cosine_p50_" + suffix: float(torch.quantile(row_cos, .50)),
            "row_cosine_p90_" + suffix: float(torch.quantile(row_cos, .90)),
            "pairwise_bit_agreement_" + suffix: pair_agree,
            "unanimous_bit_ratio_" + suffix: unanimous,
            "conflicting_bit_ratio_" + suffix: 1. - unanimous}
    for percentile in (0, 25, 75, 100):
        result[f"row_cosine_p{percentile}_{suffix}"] = float(
            torch.quantile(row_cos, percentile / 100))
    return result


def rotation_metrics(weight, q_fp32, q_stored, calibration=None, heldout=None):
    """Measure GPA FP32 and stored-block numerical effects separately."""
    weight = weight.float()
    identity = torch.eye(q_fp32.shape[-1], device=q_fp32.device)
    result = {}
    for label, q in (("fp32", q_fp32), ("stored", q_stored.float())):
        aligned = right_rotate(weight, q)
        reconstructed = right_rotate(aligned, q.transpose(-1, -2))
        gram = q.transpose(-1, -2) @ q - identity
        result[f"alignment_{label}_orthogonality_rel_fro"] = float(
            gram.norm() / math.sqrt(weight.shape[-1]))
        result[f"alignment_{label}_energy_ratio"] = float(
            aligned.square().sum() / weight.square().sum().clamp_min(1e-30))
        result[f"alignment_{label}_roundtrip_weight_rel_l2"] = float(
            (reconstructed - weight).norm() / weight.norm().clamp_min(1e-30))
        for split, covariance in (("calibration", calibration), ("heldout", heldout)):
            if covariance is not None:
                difference = weight - reconstructed
                numerator = (difference @ covariance * difference).sum().clamp_min(0)
                denominator = (weight @ covariance * weight).sum().clamp_min(1e-30)
                result[f"alignment_{label}_{split}_output_rel_l2"] = math.sqrt(
                    float(numerator / denominator))
    # Names used by the existing Case E report.
    result["alignment_bf16_roundtrip_weight_rel_l2"] = result[
        "alignment_stored_roundtrip_weight_rel_l2"]
    result["alignment_bf16_energy_ratio"] = result["alignment_stored_energy_ratio"]
    return result


def spectrum_retention(singular, source_energy, prefix,
                       ranks=(32, 64, 128, 256, 512)):
    return {f"{prefix}_energy_rank_{rank}": float(
        singular[:rank].square().sum() / max(float(source_energy), 1e-30))
        for rank in ranks if rank <= singular.numel()}


def original_space_metrics(weight, aligned_approximation, rotation,
                           calibration=None, heldout=None):
    weight = weight.float()
    effective = rotate_rows(aligned_approximation.float(), rotation, inverse=True)
    difference = weight - effective
    result = {"weight_relative_error_original": float(
        difference.norm() / weight.norm().clamp_min(1e-30))}
    for split, covariance in (("calibration", calibration), ("heldout", heldout)):
        if covariance is not None:
            numerator = (difference @ covariance * difference).sum().clamp_min(0)
            denominator = (weight @ covariance * weight).sum().clamp_min(1e-30)
            loss = float(numerator / denominator)
            result[f"{split}_activation_loss_original"] = loss
            result[f"{split}_relative_l2_error_original"] = math.sqrt(loss)
    return result


class BlockRotation(nn.Module):
    def __init__(self, q):
        super().__init__()
        # Checkpoint rotations are BF16. Keep that storage precision resident;
        # right_rotate casts only the active block to FP32 for arithmetic.
        self.register_buffer("q", q.contiguous())

    def forward(self, x):
        return right_rotate(x, self.q).to(x.dtype)


class AlignedBundledBaseExpert(BundledBaseExpert):
    """Both base and residual factors are in aligned coordinates."""
    def __init__(self, bases, corrections, backend, rotations):
        super().__init__(bases, corrections, backend)
        self.rotations = nn.ModuleDict({
            key: (ButterflyRotation(value["angles"], bases[key].input_dim)
                  if isinstance(value, dict) else BlockRotation(value))
            for key, value in rotations.items()})

    def _projection(self, key, x, z=None):
        if key in self.rotations:
            x = self.rotations[key](x)
            z = None
        return super()._projection(key, x, z)

    def forward(self, x):
        if "gate" not in self.rotations and "up" not in self.rotations:
            return super().forward(x)
        g = self._projection("gate", x)
        u = self._projection("up", x)
        return self._projection("down", F.silu(g) * u)
