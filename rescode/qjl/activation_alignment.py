"""Block-wise row-normalized orthogonal alignment for activation bundles."""
import itertools
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base_bundle_model import BundledBaseExpert
from .activation_butterfly import ButterflyRotation, apply_butterfly
from .gpa_solvers import choose_svd_driver, polar_factor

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


@torch.no_grad()
def block_gpa(weights, block_size, max_iterations=ALIGNMENT_MAX_ITERATIONS,
              tol=ALIGNMENT_TOL, solver="legacy", svd_driver="gesvdj",
              polar_backend="svd", validation_scope=None):
    """Fit FP32 block GPA, using an identity-padded final partial block."""
    if len(weights) < 2 or block_size < 1 or max_iterations < 1 or tol < 0:
        raise ValueError("invalid alignment group, block size or iteration count")
    if solver not in ("legacy", "qr-reduced", "qr-hybrid", "auto"):
        raise ValueError(f"unknown GPA solver: {solver}")
    m, n = weights[0].shape
    if any(w.shape != (m, n) for w in weights):
        raise ValueError("alignment weights must have the same shape")
    if solver == "auto" and block_size >= n and m < n:
        key = (weights[0].device, m, n, len(weights), svd_driver, polar_backend,
               validation_scope)
        if key not in _AUTO_SOLVER_APPROVAL:
            reduced_error = None
            try:
                reduced_q, reduced_metrics = block_gpa(weights, block_size, max_iterations,
                    tol, solver="qr-reduced", svd_driver=svd_driver,
                    polar_backend=polar_backend, validation_scope=validation_scope)
            except (RuntimeError, ValueError) as error:
                reduced_error = str(error)
            legacy_q, legacy_metrics = block_gpa(weights, block_size, max_iterations,
                tol, solver="legacy", svd_driver=svd_driver,
                polar_backend=polar_backend, validation_scope=validation_scope)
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
                validation_scope=validation_scope)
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
    for z in groups:
        block_total = z.square().sum().clamp_min(1e-30)
        initial_center = z.mean(0)
        initial_numerator += float((z - initial_center).square().sum())
        reduced = solver in ("qr-reduced", "qr-hybrid", "auto") and z.shape[-1] > m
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
            cross = z_work.transpose(-1, -2) @ center
            driver = svd_driver
            if driver == "auto":
                driver, metadata = choose_svd_driver(cross, scope=(validation_scope, reduced))
                driver_metadata.update(metadata)
            structurally_rank_deficient = (polar_backend == "qdwh" and not reduced and
                                           cross.shape[-1] > m)
            # The hybrid keeps the legacy polar path for the non-reduced
            # (Down) projection. QDWH is internally converged there, but its
            # numerically different factor changes the outer GPA trajectory.
            actual_backend = ("svd" if structurally_rank_deficient or
                              (solver == "qr-hybrid" and not reduced) else polar_backend)
            q, polar_metadata = polar_factor(cross, driver, actual_backend)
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
            aligned = z_work @ q
            center = aligned.mean(0)
            # Orthogonality preserves ||z||_F. This is exactly the same GPA
            # objective without materializing the large centered tensor.
            loss = float(1. - z.shape[0] * center.square().sum() / block_total)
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
    return [None] + [rotations[i].contiguous() for i in range(1, len(weights))], {
        "alignment_iterations": max(iterations),
        "alignment_gpa_loss": final_numerator / float(total),
        "alignment_initial_objective": initial_numerator / float(total),
        "alignment_objective_relative_change": max(relative_changes, default=None),
        "alignment_converged": converged_all,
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
