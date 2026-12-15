"""Activation-weighted grouped QJL bases and low-rank residuals.

Only packed group codes, expert row scales, and optional BF16 factors are
checkpointed. Calibration covariances are read during compression, never loaded
by inference. The format is separate from all previous QJL checkpoints.
"""

from __future__ import annotations

import json
import hashlib
import math
import os
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open

from .activation_calibration import get_execution_device
from .base_bundle_analysis import optimized_scale
from .activation_alignment import (AlignedBundledBaseExpert, block_gpa,
                                   right_rotate, rotate_rows, rotate_covariance,
                                   similarity_metrics,
                                   rotation_metrics, original_space_metrics,
                                   spectrum_retention, gpa_center_metrics)
from .activation_butterfly import (fit_joint_butterfly, butterfly_diagnostics)
from . import activation_loco as loco
from .loco.loco_rotation import prepare_loco, rotation_storage_bytes
from .base_bundle_model import BundledBaseExpert, LowRankCorrection
from .codebook_model import bank_for
from .core import PackedResidual, pack_signs, unpack_signs
from .exponent_model import PROJECTIONS, _install
from .residual_bundle_model import hamming_agreement, make_pairs
from .activation_refine_kernel import available as fused_refinement_available, fused_block

FORMAT = "activation-aware-qjl-group-v1"
CASE_E_SCALE_CONVENTION = "raw-sign-projection-v1"
KEYS = ("gate", "up", "down")
CASES = ("A", "B", "C", "D", "E")
SQRT_PI_HALF = math.sqrt(math.pi / 2)


def _hook_weight(module, name):
    """Read a tensor from an Accelerate offload hook without loading its module."""
    pending = [getattr(module, "_hf_hook", None)]
    while pending:
        hook = pending.pop()
        if hook is None:
            continue
        weights_map = getattr(hook, "weights_map", None)
        if weights_map is not None:
            try:
                return weights_map[name]
            except KeyError:
                pass
        pending.extend(getattr(hook, "hooks", ()))
    return None


@lru_cache(maxsize=4)
def _snapshot_index(source):
    index = Path(source) / "model.safetensors.index.json"
    return json.loads(index.read_text())["weight_map"] if index.is_file() else None


def _snapshot_weight(source, name):
    source = Path(source).expanduser()
    index = _snapshot_index(str(source))
    if index is not None and name not in index:
        raise KeyError(f"model snapshot lacks {name}")
    filename = index[name] if index is not None else "model.safetensors"
    with safe_open(str(source / filename), framework="pt", device="cpu") as handle:
        return handle.get_tensor(name)


def materialize_expert_weight(block, layer, expert_id, key, config, device):
    """Read one routed weight from GPU, an offload hook, or the model snapshot."""
    attr = PROJECTIONS[key]
    expert = block.experts[expert_id]
    projection = getattr(expert, attr)
    parameter = projection.weight.detach()
    if not parameter.is_meta:
        return parameter if parameter.device == device else parameter.to(device)
    value = None
    for module, name in ((projection, "weight"), (expert, f"{attr}.weight"),
                         (block, f"experts.{expert_id}.{attr}.weight")):
        value = _hook_weight(module, name)
        if value is not None:
            break
    if value is None:
        source = config.get("model_path")
        if source is None:
            raise RuntimeError(f"no backing tensor for meta weight: layer {layer}, "
                               f"expert {expert_id}, {key}")
        value = _snapshot_weight(source,
            f"model.layers.{layer}.mlp.experts.{expert_id}.{attr}.weight")
    if value.is_meta or value.shape != parameter.shape:
        raise ValueError(f"invalid offloaded weight: layer {layer}, expert {expert_id}, {key}")
    return value.to(device=device, dtype=parameter.dtype)


def _execution_device(block):
    try:
        return get_execution_device(block)
    except RuntimeError:
        return (torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available()
                else torch.device("cpu"))


def validate_groups(groups, n_experts, group_size):
    if n_experts % group_size or len(groups) != n_experts // group_size:
        raise ValueError("invalid number of groups")
    if any(len(group) != group_size for group in groups):
        raise ValueError("wrong group size")
    if sorted(i for group in groups for i in group) != list(range(n_experts)):
        raise ValueError("each routed expert must occur exactly once")


def packed_affinity(packed, d, device=None, batch_size=16):
    """Exact agreement counts with one GPU transfer and batched bit counting."""
    n = len(packed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sketches = torch.stack([packed[i] for i in range(n)]).to(device)
    pairs = torch.triu_indices(n, n, offset=1, device=device)
    matrix = torch.zeros((n, n), dtype=torch.int64, device=device)
    full, remainder = divmod(d, 8)
    rows = sketches.shape[1]
    for start in range(0, pairs.shape[1], batch_size):
        left = pairs[0, start:start + batch_size]
        right = pairs[1, start:start + batch_size]
        different = torch.bitwise_xor(sketches[left], sketches[right])
        if remainder:
            different[..., full] &= (1 << remainder) - 1
        # Bitwise shifts keep memory bounded and yield integer-exact ties.
        count = torch.zeros(different.shape[0], device=device, dtype=torch.int64)
        for bit in range(8):
            count += ((different >> bit) & 1).sum(dim=(1, 2))
        matrix[left, right] = rows * d - count
    matrix = matrix + matrix.T
    matrix.diagonal().fill_(rows * d)
    return matrix.cpu()


def make_groups(packed, d, group_size=2, pairing="similarity", seed=0):
    """Pair matching for K=2; deterministic balanced greedy groups for K>2."""
    n = len(packed)
    if n % group_size or group_size < 2:
        raise ValueError("expert count must be divisible by group size >= 2")
    affinity = packed_affinity(packed, d) if pairing == "similarity" and torch.cuda.is_available() else None
    if group_size == 2:
        groups = [list(pair) for pair in make_pairs({i: packed[i] for i in range(n)},
                                                    d, pairing, seed, affinity=affinity)]
        validate_groups(groups, n, group_size)
        return groups
    generator = torch.Generator(device="cpu").manual_seed(seed)
    order = torch.randperm(n, generator=generator).tolist()
    if pairing == "random":
        groups = [sorted(order[i:i + group_size]) for i in range(0, n, group_size)]
    elif pairing == "similarity":
        if affinity is None:
            affinity = torch.zeros((n, n), dtype=torch.int64)
            for i in range(n):
                for j in range(i + 1, n):
                    affinity[i, j] = affinity[j, i] = hamming_agreement(packed[i].cpu(), packed[j].cpu(), d)
        remaining = set(range(n))
        groups = []
        positions = {expert: position for position, expert in enumerate(order)}
        for anchor in order:
            if anchor not in remaining:
                continue
            group = [anchor]
            remaining.remove(anchor)
            while len(group) < group_size:
                scores = [(sum(int(affinity[candidate, member]) for member in group),
                           -positions[candidate], candidate) for candidate in remaining]
                chosen = max(scores)[2]
                group.append(chosen)
                remaining.remove(chosen)
            groups.append(sorted(group))
    else:
        raise ValueError(f"unknown pairing: {pairing}")
    groups.sort()
    validate_groups(groups, n, group_size)
    return groups


def _random_ties(shape, seed, device):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, 2, shape, generator=generator, dtype=torch.bool).to(device)


def _weight_signs(weight, projection, row_chunk):
    return torch.cat([(weight[start:start + row_chunk].float().to(projection.dtype) @
                       projection >= 0) for start in range(0, weight.shape[0], row_chunk)])


def vote(signs, seed, weights=None, *, row_chunk=64, weight_factors=None):
    """FP32 majority or weighted vote, allocating only one row chunk at a time."""
    if row_chunk < 1 or (weights is not None and weight_factors is not None):
        raise ValueError("invalid voting chunk or weight arguments")
    rows, bits = signs[0].shape
    ties = _random_ties((rows, bits), seed, signs[0].device)
    result = torch.empty((rows, bits), dtype=torch.bool, device=signs[0].device)
    for start in range(0, rows, row_chunk):
        stop = min(start + row_chunk, rows)
        values = torch.stack([sign[start:stop] for sign in signs]).float().mul(2).sub(1)
        if weight_factors is not None:
            scales, projected_energy = weight_factors
            chunk_weights = torch.stack([
                scale[start:stop, None].square() * energy[None, :]
                for scale, energy in zip(scales, projected_energy)])
            scores = (values * chunk_weights).sum(0)
        elif weights is not None:
            chunk_weights = torch.stack([weight[start:stop] for weight in weights])
            scores = (values * chunk_weights).sum(0)
        else:
            scores = values.sum(0)
        result[start:stop] = torch.where(
            scores > 0, torch.ones_like(scores, dtype=torch.bool),
            torch.where(scores < 0, torch.zeros_like(scores, dtype=torch.bool),
                        ties[start:stop]))
    return result


def _input_item_to_device(item, device):
    """Move the Gate/Up reusable covariance workspace as one expert item."""
    return {key: (tuple(t.to(device) for t in value) if isinstance(value, tuple)
                  else value.to(device)) if value is not None else None
            for key, value in item.items()}


def unscaled_base(signs, g, *, qjl_correction=True):
    raw = signs.float().mul(2).sub(1) @ g.float().T
    return SQRT_PI_HALF / g.shape[1] * raw if qjl_correction else raw


def regularized_roots(c, ridge):
    """Both factors use the same regularized covariance, so root@inverse=I."""
    c = (c.float() + c.float().T) * .5
    values, vectors = torch.linalg.eigh(c)
    floor = ridge * max(float(values.clamp_min(0).mean()), 1e-8)
    values = values.clamp_min(0) + floor
    root = (vectors * values.sqrt()) @ vectors.T
    invroot = (vectors * values.rsqrt()) @ vectors.T
    return root, invroot


def svd_factors(residual, rank, c=None, ridge=1e-4, method="exact", oversample=16,
                roots=None, niter=2, seed=0, return_source_energy=False):
    """Return BF16 factors, singular values, and FP32 theoretical energy."""
    if c is None:
        source, invroot = residual.float(), None
    else:
        root, invroot = roots if roots is not None else regularized_roots(c, ridge)
        source = residual.float() @ root
    k = min(rank, *source.shape)
    source_energy = source.square().sum().clamp_min(1e-30)
    if k == 0:
        u = source.new_zeros((source.shape[0], 0)).to(torch.bfloat16)
        v = source.new_zeros((0, source.shape[1])).to(torch.bfloat16)
        result = (u, v, source.new_zeros(0), 0.0)
        return result + (source_energy,) if return_source_energy else result
    if method == "exact":
        left, singular, right = torch.linalg.svd(source, full_matrices=False)
        vh = right[:k]
    elif method == "randomized":
        # The only large SVD is over q rows. CPU seeded Ω gives the same
        # starting subspace across devices without changing global RNG state.
        q = min(k + oversample, min(source.shape))
        generator = torch.Generator(device="cpu").manual_seed(seed)
        omega = torch.randn(source.shape[1], q, generator=generator,
                            dtype=torch.float32).to(source.device)
        basis = source @ omega
        for _ in range(niter):
            basis = torch.linalg.qr(basis, mode="reduced")[0]
            right_basis = torch.linalg.qr(source.T @ basis, mode="reduced")[0]
            basis = source @ right_basis
        basis = torch.linalg.qr(basis, mode="reduced")[0]
        small = basis.T @ source
        small_left, singular, right = torch.linalg.svd(small, full_matrices=False)
        left = basis @ small_left
        vh = right[:k]
    else:
        raise ValueError(method)
    u = (left[:, :k] * singular[:k]).to(torch.bfloat16)
    v = (vh @ invroot if invroot is not None else vh).to(torch.bfloat16).contiguous()
    energy = float(singular[:k].square().sum() / source_energy)
    result = (u, v, singular, energy)
    return result + (source_energy,) if return_source_energy else result


def activation_loss(weight, approximation, covariance):
    error = weight.float() - approximation.float()
    return float((error @ covariance.float() * error).sum().clamp_min(0) /
                 (weight.float() @ covariance.float() * weight.float()).sum().clamp_min(1e-30))


def activation_denominator(weight, covariance):
    weight = weight.float()
    return (weight @ covariance.float() * weight).sum().clamp_min(1e-30)


def cached_activation_loss(weight, approximation, covariance, denominator):
    error = weight.float() - approximation.float()
    return float((error @ covariance.float() * error).sum().clamp_min(0) / denominator)


def refinement_geometry(weights, covariances, g, *, individual_signs=None,
                        projected_covariances=None, projected_energies=None):
    g32 = g.float()
    cg = (projected_covariances if projected_covariances is not None else
          [c.float() @ g32 for c in covariances])
    kg = [g32.T @ x for x in cg]
    diagonal = (projected_energies if projected_energies is not None else
                [(x * g32).sum(0) for x in cg])
    denominator = [(w.float() @ c.float() * w.float()).sum().clamp_min(1e-30)
                   for w, c in zip(weights, covariances)]
    individual = torch.stack(individual_signs) if individual_signs is not None else torch.stack(
        [(w.float().to(g.dtype) @ g >= 0) for w in weights])
    return {"cg": cg, "gram": kg, "diagonal": diagonal,
            "denominator": denominator, "individual": individual, "g": g32}


def refine_group(signs, weights, covariances, scales, factors, g, *, sweeps=1,
                 block_size=32, row_chunk=64, conflict_only=True, geometry=None,
                 fused=True, qjl_correction=True):
    """Vectorized block descent with exact group-loss acceptance per row.

    Candidate flips use the exact single-bit delta. Simultaneous candidates in
    a block are accepted only after their full cross terms are evaluated.
    """
    if sweeps == 0:
        return signs, {"accepted_flips": 0, "candidate_flips": 0, "loss_before": None,
                       "loss_after": None}
    h = signs.clone()
    rows, d = h.shape
    row_chunk = row_chunk or rows
    a = SQRT_PI_HALF / d if qjl_correction else 1.
    geometry = geometry if geometry is not None else refinement_geometry(weights, covariances, g)
    cg, kg = geometry["cg"], geometry["gram"]
    diagonal, denominator = geometry["diagonal"], geometry["denominator"]
    individual, g32 = geometry["individual"], geometry["g"]
    target = [w.float() - u.float() @ v.float() for w, (u, v) in zip(weights, factors)]

    def objective(code):
        b = a * (code.float().mul(2).sub(1) @ g32.T)
        return sum(float(((t - s[:, None] * b) @ c * (t - s[:, None] * b)).sum() / den)
                   for t, s, c, den in zip(target, scales, covariances, denominator))

    before = objective(h)
    candidates = torch.zeros((), dtype=torch.int64, device=signs.device)
    accepted = torch.zeros((), dtype=torch.int64, device=signs.device)
    use_fused = fused and block_size == 32 and fused_refinement_available(signs)
    if use_fused:
        stacked_gram = torch.stack(kg).contiguous()
        stacked_diag = torch.stack(diagonal).contiguous()
        stacked_den = torch.stack(denominator).contiguous()
        stacked_individual = individual.contiguous()
    for _ in range(sweeps):
        for start in range(0, rows, row_chunk):
            end = min(start + row_chunk, rows)
            old_sign = h[start:end].float().mul(2).sub(1)
            current_b = a * old_sign @ g32.T
            ecg = [(t[start:end] - s[start:end, None] * current_b) @ x
                   for t, s, x in zip(target, scales, cg)]
            if use_fused:
                stacked_ecg = torch.stack(ecg).contiguous()
                stacked_scales = torch.stack([s[start:end] for s in scales]).contiguous()
                stacked_individual_chunk = stacked_individual[:, start:end].contiguous()
            for lo in range(0, d, block_size):
                hi = min(lo + block_size, d)
                if use_fused:
                    proposal, candidate_count, accepted_count = fused_block(
                        old_sign, stacked_ecg, stacked_scales, stacked_diag,
                        stacked_den, stacked_gram, stacked_individual_chunk,
                        lo, a, conflict_only)
                    candidates += candidate_count
                    accepted += accepted_count
                    h[start:end, lo:hi] = old_sign[:, lo:hi] > 0
                    amplitude = a * stacked_scales[:, :, None] * proposal[None, :, :]
                    stacked_ecg -= torch.bmm(amplitude, stacked_gram[:, lo:hi, :])
                    continue
                sign_block = old_sign[:, lo:hi]
                dh = -2 * sign_block
                delta = torch.zeros_like(dh)
                for s, ec, diag, den in zip(scales, ecg, diagonal, denominator):
                    amplitude = a * s[start:end, None] * dh
                    delta += (-2 * amplitude * ec[:, lo:hi] +
                              amplitude.square() * diag[lo:hi]) / den
                mask = delta < 0
                if conflict_only:
                    conflict = (individual[:, start:end, lo:hi] != individual[0:1, start:end, lo:hi]).any(0)
                    mask &= conflict
                candidates.add_(mask.sum())
                proposal = dh * mask
                total = torch.zeros(end - start, device=signs.device)
                for s, ec, k, den in zip(scales, ecg, kg, denominator):
                    amp = a * s[start:end, None] * proposal
                    total += (-2 * (amp * ec[:, lo:hi]).sum(1) +
                              (amp @ k[lo:hi, lo:hi] * amp).sum(1)) / den
                take = (total < -1e-10) & mask.any(1)
                proposal *= take[:, None]
                accepted.add_((proposal != 0).sum())
                old_sign[:, lo:hi] += proposal
                h[start:end, lo:hi] = old_sign[:, lo:hi] > 0
                for e, s in enumerate(scales):
                    ecg[e] -= (a * s[start:end, None] * proposal) @ kg[e][lo:hi, :]
    after = objective(h)
    candidate_count, accepted_count = int(candidates.item()), int(accepted.item())
    if after > before + 1e-6:
        return signs, {"accepted_flips": 0, "candidate_flips": candidate_count,
                       "loss_before": before, "loss_after": before,
                       "refinement_objective_rollback": True}
    return h, {"accepted_flips": accepted_count, "candidate_flips": candidate_count,
               "loss_before": before, "loss_after": after,
               "refinement_objective_rollback": False}


def _seeds(config, layer, key, group_id):
    return int(config["bundle_seed"] + layer * 1000003 + KEYS.index(key) * 9176 + group_id)


def _svd_seed(config, layer, key, expert_id, case, rank):
    return int(config.get("svd_seed", 0) + layer * 1000003 + KEYS.index(key) * 9176 +
               expert_id * 65537 + ord(case) * 4099 + rank)


def _full_spectrum_metrics(singular, source_energy, prefix):
    """Exact full-spectrum retention and absolute tail error at comparison ranks."""
    energy = singular.float().square()
    raw_total = float(source_energy)
    total = max(raw_total, 1e-30)
    cumulative = energy.cumsum(0)
    result = {f"{prefix}_source_energy": total,
              f"{prefix}_singular_count": singular.numel()}
    for rank in (32, 64, 128, 256, 512, 1024):
        kept = float(cumulative[min(rank, singular.numel()) - 1]) if singular.numel() else 0.
        result[f"{prefix}_energy_rank_{rank}"] = min(1., kept / total) if raw_total else 1.
        result[f"{prefix}_absolute_tail_error_rank_{rank}"] = math.sqrt(max(0., total - kept))
    for threshold in (80, 90, 95):
        target = threshold / 100 * total
        result[f"{prefix}_rank_for_{threshold}pct"] = (min(singular.numel(), int(
            torch.searchsorted(cumulative, target).item()) + 1)
            if raw_total and singular.numel() else 0)
    return result


def _loco_spectra(spectra, key, residual, ordinary, singular, residual_activation_energy,
                  weight, activation_energy, prefix):
    spectra[f"{key}_ordinary"] = ordinary.cpu().numpy()
    spectra[f"{key}_activation"] = singular.cpu().numpy()
    return {
        **loco.residual_spectrum(ordinary, residual.square().sum(), weight.square().sum(), f"{prefix}_ordinary"),
        **loco.residual_spectrum(singular, residual_activation_energy, activation_energy, f"{prefix}_activation",
                                 complete=singular.numel() == min(residual.shape)),
    }


def _loco_heldout_ffn(block, layer, config, banks, refined, factors, probes, records, device, residency):
    """Compare actual routed held-out inputs without storing reconstructed weights."""
    indexed = {(r["projection"], r["expert"], r["rank"]): r for r in records if r["case"] == "E"}
    first = next(iter(refined.values()))["projections"]
    for expert, x in probes.items():
        if x is None or not len(x):
            continue
        x = x.to(device, torch.float32)
        originals, runtime, projections = {}, {}, {}
        for key in KEYS:
            originals[key] = (residency.weight(key, expert) if residency is not None else
                              materialize_expert_weight(block, layer, expert, key, config, device)).float()
            part = first[key]
            factor = part.get("rotations", {}).get(expert)
            runtime[key] = prepare_loco(factor, device) if factor is not None else None
            width = part["shape"][1]
            projections[key] = bank_for(banks, width, config["qjl_d_factor"], config["projection_seed"]).get(width, device)
        reference = (torch.nn.functional.silu(x @ originals["gate"].T) * (x @ originals["up"].T)) @ originals["down"].T
        rotated_input = {key: rotate_rows(x, runtime[key]) for key in ("gate", "up")}
        for rank, state in refined.items():
            approximations = {}
            for key, part in state["projections"].items():
                gid = part["group_id"][expert]
                code = unpack_signs(part["sketches"][gid].to(device), part["d"])
                base = part["scales"][expert].to(device)[:, None] * unscaled_base(
                    code, projections[key], qjl_correction=False)
                uv = factors["E"][rank]["projections"][key][expert]
                approximations[key] = (base, uv["u"].to(device).float(), uv["v"].to(device).float())

            def project(key, value, residual):
                base, u, v = approximations[key]
                return value @ base.T + (value @ v.T @ u.T if residual and u.shape[1] else 0)

            for include_residual, label in ((False, "base"), (True, "final")):
                inner = (torch.nn.functional.silu(project("gate", rotated_input["gate"], include_residual))
                         * project("up", rotated_input["up"], include_residual))
                output = project("down", rotate_rows(inner, runtime["down"]), include_residual)
                row = indexed["down", expert, rank]
                row[f"loco_{label}_heldout_ffn_relative_l2"] = loco.relative_l2(output, reference)
                row["loco_heldout_ffn_tokens"] = len(x)


@torch.no_grad()
def analyze_offline_spectra(block, layer, calibration, config, banks, refined,
                            records, spectra, rotations):
    """Analyze frozen Offline-only GPA bases after factor checkpoints are built."""
    row_index = {(row["projection"], row["expert"], row["rank"]): row
                 for row in records if row["case"] == "E"}
    device = _execution_device(block)
    for key, attr in PROJECTIONS.items():
        resident_weights = ([getattr(expert, attr).weight.detach().float()
                             for expert in block.experts]
                            if all(not getattr(expert, attr).weight.is_meta
                                   for expert in block.experts) else None)
        rows, cols = getattr(block.experts[0], attr).weight.shape
        bank = bank_for(banks, cols, config["qjl_d_factor"], config["projection_seed"])
        projection = bank.get(cols, resident_weights[0].device if resident_weights is not None
                              else device)
        for rank, state in refined.items():
            part = state["projections"][key]
            for group_id, members in enumerate(part["groups"]):
                weights = ({i: materialize_expert_weight(block, layer, i, key, config,
                            device).float() for i in members} if resident_weights is None else
                           {i: resident_weights[i] for i in members})
                bits = unpack_signs(part["sketches"][group_id].to(projection.device),
                                    part["d"])
                base = unscaled_base(bits, projection, qjl_correction=False)
                group_rotations = rotations[(key, group_id)]
                for local, expert_id in enumerate(members):
                    original = weights[expert_id]
                    q = (group_rotations[local].to(projection.device)
                         if group_rotations[local] is not None else None)
                    aligned = rotate_rows(original, q)
                    scale = part["scales"][expert_id].to(projection.device)
                    shared = scale[:, None] * base
                    entry = calibration["experts"].get(expert_id, {}).get(key)
                    original_c = (entry["covariance"].to(projection.device).float()
                                  if entry is not None and entry.get("count", 0) else
                                  torch.eye(cols, device=projection.device))
                    aligned_c = rotate_covariance(original_c, q)
                    original_root, _ = regularized_roots(original_c, config["ridge"])
                    aligned_root, _ = regularized_roots(aligned_c, config["ridge"])
                    for label, residual, root in (
                            ("aligned_residual", aligned - shared, aligned_root),
                            ("rotation_correction", original - aligned, original_root),
                            ("original_residual", original - shared, original_root)):
                        ordinary = torch.linalg.svdvals(residual.float())
                        aware_matrix = residual.float() @ root
                        aware = torch.linalg.svdvals(aware_matrix)
                        for kind, values, total in (
                                ("ordinary", ordinary, float(residual.float().square().sum())),
                                ("activation", aware, float(aware_matrix.square().sum()))):
                            prefix = f"{label}_{kind}"
                            row_index[(key, expert_id, rank)].update(
                                _full_spectrum_metrics(values, total, prefix))
                            spectra[f"{key}_{expert_id}_{prefix}_r{rank}"] = values.cpu().numpy()
                del weights
        del resident_weights


@torch.no_grad()
def compress_layer(block, layer, calibration, config, banks, heldout=None, profile=None,
                   progress=None, alignment_history=None, analysis_rotations=None,
                   gpa_only=False, residency=None):
    """Compress one layer; covariance and original weights die with this call."""
    n_experts = len(block.experts)
    k = config["group_size"]
    if n_experts % k:
        raise ValueError("group size does not divide expert count")
    ranks = sorted(set(config.get("ranks", [config["rank"]])))
    if any(rank < 0 for rank in ranks):
        raise ValueError("rank must be nonnegative")
    max_rank = max(ranks)
    only_e = config["cases"] == ["E"]
    full_diagnostics = config.get("diagnostics", "full") == "full"
    spectrum_mode = config.get("spectrum_analysis", "full" if config.get("offline_gpa") else
                               ("full" if full_diagnostics else "none"))
    compare_spectra = analysis_rotations is None and (spectrum_mode == "full" or (spectrum_mode == "sampled" and
                       layer in config.get("spectrum_layers", (0, 12, 23))))
    alignment = config.get("alignment", False)
    loco_analysis = alignment == "loco" or config.get("loco_identity_analysis", False)
    is_loco_alignment = alignment == "loco" and config["loco"]["rotation_rank"] > 0
    loco_spectra_selected = loco_analysis and compare_spectra
    reuse_exact = is_loco_alignment and config["svd_method"] == "exact"
    svd_counts = {"initial_svd_calls": 0, "refined_svd_calls": 0, "ordinary_spectrum_svd_calls": 0,
                  "activation_spectrum_svd_calls": 0}
    if alignment == "loco" and not is_loco_alignment:
        alignment = False
    offline_gpa = config.get("offline_gpa", False)
    is_butterfly = alignment == "butterfly"
    base_only_fast = (only_e and ranks == [0] and config["refine_sweeps"] == 0 and
                      alignment is True and not offline_gpa and not full_diagnostics and
                      spectrum_mode == "none")
    if gpa_only and (alignment is not True or not config.get("gpa_cache_dir")):
        raise ValueError("GPA-only requires block/full GPA and a GPA cache directory")
    if offline_gpa and (alignment is not True or config["cases"] != ["E"]):
        raise ValueError("offline GPA requires block/full GPA and Case E only")
    if alignment and config["cases"] != ["E"]:
        raise ValueError("alignment compression supports case E only")
    base = {case: {"format": FORMAT, "layer": layer, "case": case, "projections": {}}
            for case in (() if only_e else ("A", "B"))}
    factor = {case: {"format": FORMAT, "layer": layer, "case": case, "rank": max_rank,
                     "projections": {}} for case in (() if only_e else ("C", "D"))}
    factor["E"] = {rank: {"format": FORMAT, "layer": layer, "case": "E", "rank": rank,
                          "scale_convention": CASE_E_SCALE_CONVENTION,
                          **({"offline_gpa": True} if offline_gpa else {}),
                          "projections": {}} for rank in ranks}
    refined = {rank: {"format": FORMAT, "layer": layer, "case": "E", "rank": rank,
                      "scale_convention": CASE_E_SCALE_CONVENTION,
                      **({"offline_gpa": True} if offline_gpa else {}),
                      "projections": {}} for rank in ranks}
    records, spectra = [], {}
    shared_input_cache = {}
    loco_input_cache_bytes = 0
    loco_input_cache_limit = 256 * 1024**2
    original_root_cache = {}
    shared_g32 = None
    pending_events = []
    group_profile = {}
    profile_group = None
    execution_device = residency.device if residency is not None else _execution_device(block)
    cuda_timing = execution_device.type == "cuda"

    def stage_start():
        if profile is None:
            return None
        if cuda_timing:
            event = torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream(execution_device))
            return event
        return time.perf_counter()

    def stage_end(name, started):
        if started is not None:
            if isinstance(started, torch.cuda.Event):
                ended = torch.cuda.Event(enable_timing=True)
                ended.record(torch.cuda.current_stream(execution_device))
                pending_events.append((name, started, ended, profile_group))
                return 0.
            elapsed = time.perf_counter() - started
            profile[name] = profile.get(name, 0.) + elapsed
            if profile_group is not None:
                stages = group_profile.setdefault(profile_group, {})
                stages[name] = stages.get(name, 0.) + elapsed
            return elapsed
        return 0.

    def covariance_on_device(entry, device, *, identity=False):
        if entry is None or not entry.get("count", 0):
            return torch.eye(cols, device=device) if identity else None
        started = stage_start()
        matrix = entry["covariance"].to(device=device, dtype=torch.float32)
        stage_end("covariance_transfer_seconds", started)
        return matrix

    def spectrum_values(matrix, name):
        started = stage_start()
        values = torch.linalg.svdvals(matrix.float())
        svd_counts[f"{name}_spectrum_svd_calls"] += 1
        stage_end("ordinary_svd_seconds" if name == "ordinary" else "activation_spectrum_seconds", started)
        return values

    @contextmanager
    def transfer_timing():
        started = stage_start()
        try:
            yield
        finally:
            stage_end("weight_transfer_seconds", started)

    if residency is not None:
        residency.start(transfer_timing)
    for key, attr in PROJECTIONS.items():
        if progress is not None:
            progress(layer, key, -1, n_experts // k)
        if key == "down":
            shared_input_cache.clear()
            original_root_cache.clear()
            shared_g32 = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        encoding_started = stage_start()
        weights = [getattr(expert, attr).weight.detach() for expert in block.experts]
        has_meta = any(weight.is_meta for weight in weights)
        rows, cols = weights[0].shape
        bank = bank_for(banks, cols, config["qjl_d_factor"], config["projection_seed"])
        staged = has_meta or residency is not None
        device = execution_device if staged else weights[0].device
        if residency is not None:
            residency.begin_projection(key)
        g = bank.get(cols, device)
        if shared_g32 is None or shared_g32.device != g.device:
            shared_g32 = g.float()
        g32 = shared_g32
        if staged:
            signs = []
            for expert_id in range(n_experts):
                weight = (residency.weight(key, expert_id) if residency is not None else
                          materialize_expert_weight(block, layer, expert_id, key, config, device))
                signs.append(_weight_signs(weight, g, config["row_chunk"]).cpu())
                del weight
        else:
            signs = [_weight_signs(weight, g, config["row_chunk"]) for weight in weights]
        packed = [pack_signs(h).cpu() for h in signs]
        groups = make_groups(packed, bank.d, k, config["pairing"],
                             config["pairing_seed"] + layer * 1009 + KEYS.index(key) * 9176)
        stage_end("encoding_and_grouping_seconds", encoding_started)
        parts = {}
        for case in base:
            parts[case] = {"shape": (rows, cols), "d": bank.d, "groups": groups,
                           "sketches": {}, "group_id": {}, "scales": {}}
        parts_e = {rank: {"shape": (rows, cols), "d": bank.d, "groups": groups,
                          "sketches": {}, "group_id": {}, "scales": {}} for rank in ranks}
        if alignment and not offline_gpa:
            for part in parts_e.values():
                part["rotations"] = {}
        for case in factor:
            if case == "E":
                continue
            factor[case]["projections"][key] = {}
        for rank in ranks:
            factor["E"][rank]["projections"][key] = {}
        for group_id, members in enumerate(groups):
            profile_group = (key, group_id) if loco_analysis and profile is not None else None
            initial_svd_counts = dict(svd_counts) if profile_group is not None else None
            started = time.perf_counter()
            first_record = len(records)
            entries = ([] if gpa_only and config.get("gpa_objective", "weight") == "weight" else
                       [calibration["experts"].get(i, {}).get(key) for i in members])
            if residency is not None:
                w = residency.group(key, members)
            else:
                w = ([materialize_expert_weight(block, layer, i, key, config, device).float()
                      for i in members] if has_meta else [weights[i].float() for i in members])
            members_sign = ([signs[i].to(device) for i in members] if staged else
                            [signs[i] for i in members])
            rotation = [None] * len(members)
            align_metrics = {}
            individual_alignment = [{} for _ in members]
            original_c = original_held_c = None
            cache_dir = fingerprint = None
            if only_e and not alignment:
                align_metrics.update(similarity_metrics(w, members_sign, "before"))
                align_metrics.update(similarity_metrics(w, members_sign, "after"))
            if is_loco_alignment:
                fit_started = time.perf_counter()
                fit, hit = loco.fit_group(w, members, config, layer, key, device=device,
                                          execution=residency.solver if residency is not None else None)
                align_metrics.update(loco.fitting_metrics(fit, hit, config["loco"]["rotation_rank"], fit_started))
                if alignment_history is not None:
                    alignment_history[f"{layer}/{key}/{group_id}"] = fit["history"]
                individual_alignment = [fit["diagnostics"].get(i, {}) for i in members]
                original_w = w
                original_c = [covariance_on_device(entry, g.device, identity=True) for entry in entries]
                original_held_c = [covariance_on_device(heldout["experts"].get(i, {}).get(key) if heldout else None,
                                                        g.device) for i in members]
                stored = fit["rotations"]
                rotation, rotated = fit["workspace"]
                for part in parts_e.values():
                    part["rotations"].update(stored)
                align_metrics.update(similarity_metrics(w, members_sign, "before"))
                w = rotated
                del rotated
                members_sign = [_weight_signs(wi, g, config["row_chunk"]) for wi in w]
                align_metrics.update(similarity_metrics(w, members_sign, "after"))
                del fit, stored
                rotation_fp32 = None
            elif alignment:
                alignment_started = stage_start()
                align_wall = time.perf_counter()
                diagnostics_started = stage_start()
                if not gpa_only:
                    align_metrics.update(similarity_metrics(w, members_sign, "before"))
                stage_end("alignment_diagnostics_seconds", diagnostics_started)
                if is_butterfly:
                    angles, fit_metrics, history = fit_joint_butterfly(
                        w, depth=config["butterfly_depth"],
                        steps=config["butterfly_steps"], lr=config["butterfly_lr"],
                        patience=config.get("butterfly_patience", 50),
                        improvement_tol=config.get("butterfly_improvement_tol", 1e-5),
                        early_stopping=config.get("butterfly_early_stopping", True),
                        optimizer=config.get("butterfly_optimizer", "adam"),
                        max_sweeps=config.get("butterfly_max_sweeps", 50),
                        sweep_tol=config.get("butterfly_sweep_tol", 1e-5),
                        profile=profile is not None,
                        label=f"L{layer} {key} G{group_id + 1}/{len(groups)}")
                    if profile is not None:
                        for field in ("butterfly_forward_seconds", "butterfly_loss_seconds",
                                      "butterfly_backward_seconds",
                                      "butterfly_optimizer_update_seconds",
                                      "butterfly_coordinate_update_seconds"):
                            profile[field] = profile.get(field, 0.) + fit_metrics.get(field, 0.)
                    rotation_fp32 = [{"type": "butterfly", "angles": angle}
                                     for angle in angles]
                    if alignment_history is not None:
                        alignment_history[f"{layer}/{key}/{group_id}"] = history
                else:
                    gpa_started = stage_start()
                    gpa_wall_started = time.perf_counter()
                    objective = config.get("gpa_objective", "weight")
                    if objective == "activation-simple" or not gpa_only:
                        original_c = [(entry["covariance"].to(g.device).float()
                                       if entry is not None and entry.get("count", 0)
                                       else torch.eye(cols, device=g.device))
                                      for entry in entries]
                    cache_dir = config.get("gpa_cache_dir")
                    cache_path = None
                    fingerprint = None
                    if cache_dir:
                        cache_key = {"model_path": config.get("model_path"),
                                     "model_identity": (config.get("model_identity") or
                                         (config.get("calibration_source") or {}).get("model_identity")),
                                     "calibration_source": config.get("calibration_source"),
                                     "layer": layer, "projection": key, "members": members,
                                     "group_size": config["group_size"],
                                     "pairing_seed": config["pairing_seed"],
                                     "alignment_block_size": config["alignment_block_size"],
                                     "gpa_solver": config.get("gpa_solver", "legacy"),
                                     "gpa_completion_version": 2,
                                     "gpa_svd_driver": config.get("gpa_svd_driver", "gesvdj"),
                                     "gpa_polar_backend": config.get("gpa_polar_backend", "svd"),
                                     "dtype": "float32", "iterations": 20, "tolerance": 1e-5}
                        if objective != "weight":
                            cache_key["gpa_objective"] = objective
                        fingerprint = hashlib.sha256(json.dumps(cache_key, sort_keys=True,
                            default=str).encode()).hexdigest()
                        cache_path = Path(cache_dir) / f"layer_{layer}_{key}_group_{group_id}_{fingerprint[:16]}.pt"
                    cached_gpa = None
                    if cache_path is not None and cache_path.exists():
                        try:
                            candidate = torch.load(cache_path, map_location="cpu", weights_only=False)
                            expected_blocks = (cols + config["alignment_block_size"] - 1) // config["alignment_block_size"]
                            valid_rotation = (len(candidate.get("rotation", ())) == len(members) and
                                candidate["rotation"][0] is None and all(
                                    q is not None and q.dtype == torch.float32 and
                                    q.shape == (expected_blocks, config["alignment_block_size"],
                                                config["alignment_block_size"])
                                    for q in candidate["rotation"][1:]))
                            if candidate.get("fingerprint") == fingerprint and valid_rotation:
                                cached_gpa = candidate
                        except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
                            pass
                    if cached_gpa is None:
                        rotation_fp32, fit_metrics = block_gpa(
                            w, config["alignment_block_size"],
                            solver=config.get("gpa_solver", "legacy"),
                            svd_driver=config.get("gpa_svd_driver", "gesvdj"),
                            polar_backend=config.get("gpa_polar_backend", "svd"),
                            validation_scope=(layer, key), objective=objective,
                            covariances=original_c)
                        fit_metrics["gpa_fitting_wall_seconds"] = time.perf_counter() - gpa_wall_started
                        fit_metrics["gpa_zero_token_fallback_count"] = sum(
                            entry is None or not entry.get("count", 0) for entry in entries)
                        if cache_path is not None:
                            cache_path.parent.mkdir(parents=True, exist_ok=True)
                            temporary = cache_path.with_suffix(f".{os.getpid()}.tmp")
                            payload = {"fingerprint": fingerprint, "rotation": [
                                q.cpu() if q is not None else None for q in rotation_fp32],
                                "metrics": fit_metrics, "members": members,
                                "gpa_objective": objective,
                                "calibration_source": config.get("calibration_source"),
                                "gpa_configuration": {field: config.get(field) for field in
                                    ("group_size", "pairing", "pairing_seed", "projection_seed",
                                     "qjl_d_factor", "alignment_block_size", "gpa_solver",
                                     "gpa_svd_driver", "gpa_polar_backend")}}
                            if config.get("architecture"):
                                payload["architecture"] = config["architecture"]
                            torch.save(payload, temporary)
                            os.replace(temporary, cache_path)
                        fit_metrics["gpa_cache_hit"] = False
                    else:
                        rotation_fp32 = [q.to(g.device) if q is not None else None
                                         for q in cached_gpa["rotation"]]
                        fit_metrics = {**cached_gpa["metrics"], "gpa_cache_hit": True,
                                       "gpa_fitting_wall_seconds": 0.,
                                       "gpa_cache_load_wall_seconds": time.perf_counter() - gpa_wall_started}
                    history = fit_metrics.pop("alignment_iteration_history", None)
                    if history is not None and alignment_history is not None:
                        alignment_history[f"{layer}/{key}/{group_id}"] = history
                    stage_end("gpa_fitting_seconds", gpa_started)
                if gpa_only:
                    if progress is not None:
                        progress(layer, key, group_id, len(groups))
                    if has_meta:
                        del w, members_sign, rotation_fp32, original_c
                    continue
                align_metrics.update(fit_metrics)
                diagnostics_started = stage_start()
                original_w = w
                if original_c is None:
                    original_c = [(entry["covariance"].to(g.device).float() if entry is not None and
                                   entry.get("count", 0) else torch.eye(cols, device=g.device))
                                  for entry in entries]
                held_entries_for_alignment = ([heldout["experts"].get(i, {}).get(key) for i in members]
                                              if heldout is not None else [None] * len(members))
                original_held_c = [(entry["covariance"].to(g.device).float() if entry is not None and
                                    entry.get("count", 0) else None)
                                   for entry in held_entries_for_alignment]
                if not is_butterfly:
                    align_metrics.update(gpa_center_metrics(original_w, rotation_fp32,
                                                           original_c, original_held_c))
                # Fit the rotation in FP32, then use the actually stored BF16
                # blocks for compression and inference. This exposes the
                # quantization error instead of hiding it in aligned metrics.
                rotation = (rotation_fp32 if is_butterfly else
                            [qi.to(torch.bfloat16) if qi is not None else None
                             for qi in rotation_fp32])
                if analysis_rotations is not None:
                    analysis_rotations[(key, group_id)] = [
                        qi.cpu() if qi is not None else None for qi in rotation]
                fp32_w = ([rotate_rows(wi, qi) for wi, qi in zip(w, rotation_fp32)]
                          if full_diagnostics else None)
                w = [rotate_rows(wi, qi) for wi, qi in zip(w, rotation)]
                members_sign = [torch.cat([(wi[start:start + config["row_chunk"]].to(g.dtype) @ g >= 0)
                                           for start in range(0, rows, config["row_chunk"])])
                                for wi in w]
                align_metrics.update(similarity_metrics(w, members_sign, "after"))
                if full_diagnostics:
                    signs_fp32 = [(wi.to(g.dtype) @ g >= 0) for wi in fp32_w]
                    align_metrics.update(similarity_metrics(fp32_w, signs_fp32, "after_fp32"))
                for local, (expert_id, wi, original, qi, qi_fp32) in enumerate(
                        zip(members, w, original_w, rotation, rotation_fp32)):
                    if qi is not None and not offline_gpa:
                        q_cpu = ({"type": "butterfly", "angles": qi["angles"].cpu()}
                                 if is_butterfly else qi.cpu())
                        for part in parts_e.values():
                            part["rotations"][expert_id] = q_cpu
                    elif not is_butterfly:
                        identity = torch.eye(config["alignment_block_size"], device=g.device)
                        qi_fp32 = identity.expand(
                            (cols + config["alignment_block_size"] - 1) //
                            config["alignment_block_size"], -1, -1)
                        qi = qi_fp32.to(torch.bfloat16)
                    if not full_diagnostics:
                        continue
                    if is_butterfly:
                        metrics = butterfly_diagnostics(original, qi["angles"],
                                                        original_c[local],
                                                        original_held_c[local])
                        metrics["alignment_angle_storage_bytes"] = (
                            qi["angles"].numel() * qi["angles"].element_size())
                        metrics["alignment_norm_relative_error"] = metrics[
                            "alignment_frobenius_norm_preservation_error"]
                    else:
                        metrics = rotation_metrics(original, qi_fp32, qi,
                                                   original_c[local], original_held_c[local])
                        metrics.update({
                            "alignment_orthogonality_max_abs": float((
                                qi.float().transpose(-1, -2) @ qi.float() -
                                torch.eye(qi.shape[-1], device=qi.device)).abs().max()),
                            "alignment_roundtrip_weight_rel_l2": metrics[
                                "alignment_bf16_roundtrip_weight_rel_l2"],
                            "alignment_norm_relative_error": abs(metrics[
                                "alignment_bf16_energy_ratio"] ** .5 - 1.)})
                    individual_alignment[local] = metrics
                del fp32_w
                stage_end("alignment_diagnostics_seconds", diagnostics_started)
                align_metrics["alignment_wall_seconds"] = time.perf_counter() - align_wall
                stage_end("alignment_seconds", alignment_started)
            covariance_started = stage_start()
            covariance_items = []
            item = c_i = cg_i = roots_i = None
            for local, (expert_id, entry) in enumerate(zip(members, entries)):
                same_input = key in ("gate", "up") and rotation[local] is None
                if is_loco_alignment and same_input:
                    inputs = calibration["experts"].get(expert_id, {})
                    same_input = inputs.get("gate") is inputs.get("up")
                cached_item = (shared_input_cache.get(expert_id)
                               if same_input and (is_loco_alignment or not alignment) else None)
                item = (_input_item_to_device(cached_item, g.device)
                        if cached_item is not None else None)
                if item is None:
                    c_i = (original_c[local] if alignment else
                           (entry["covariance"].to(g.device).float() if entry is not None and
                            entry.get("count", 0) else torch.eye(cols, device=g.device)))
                    transform_started = stage_start()
                    c_i = rotate_covariance(c_i, rotation[local])
                    stage_end("covariance_transformation_seconds", transform_started)
                    cg_i = c_i @ g32
                    roots_i = None
                    if not base_only_fast and ("D" in config["cases"] or "E" in config["cases"]):
                        eig_started = stage_start()
                        roots_i = regularized_roots(c_i, config["ridge"])
                        stage_end("covariance_eigendecomposition_seconds", eig_started)
                    item = {"covariance": c_i, "cg": cg_i,
                            "projected_energy": (cg_i * g32).sum(0),
                            "roots": roots_i}
                    if not alignment and key in ("gate", "up"):
                        # Up reuses Gate's FP32 geometry without retaining every
                        # expert's covariance workspace on the GPU.
                        shared_input_cache[expert_id] = _input_item_to_device(item, "cpu")
                    elif is_loco_alignment and same_input and key == "gate":
                        geometry_bytes = sum(t.nbytes for t in (c_i, cg_i, *roots_i, item["projected_energy"]))
                        if loco_input_cache_bytes + geometry_bytes <= loco_input_cache_limit:
                            shared_input_cache[expert_id] = _input_item_to_device(item, "cpu")
                            loco_input_cache_bytes += geometry_bytes
                covariance_items.append(item)
            c = [item["covariance"] for item in covariance_items]
            roots = [item["roots"] for item in covariance_items]
            original_roots = None
            if offline_gpa:
                original_roots = []
                for expert_id, ci in zip(members, original_c):
                    cached = original_root_cache.get(expert_id) if key in ("gate", "up") else None
                    if cached is None or not torch.equal(cached[0], ci.cpu()):
                        roots_on_device = regularized_roots(ci, config["ridge"])
                        if key in ("gate", "up"):
                            original_root_cache[expert_id] = (ci.cpu(),
                                tuple(root.cpu() for root in roots_on_device))
                    else:
                        roots_on_device = tuple(root.to(g.device) for root in cached[1])
                    original_roots.append(roots_on_device)
            cg = [item["cg"] for item in covariance_items]
            p = [item["projected_energy"] for item in covariance_items]
            stage_end("covariance_eigendecomposition_and_projection_seconds", covariance_started)
            held_entries = ([heldout["experts"].get(i, {}).get(key) for i in members]
                            if heldout is not None else [None] * len(members))
            held_c = (original_held_c if alignment else
                      [(entry["covariance"].to(g.device).float() if entry is not None and
                        entry.get("count", 0) else None) for entry in held_entries])
            held_c = [rotate_covariance(ci, qi) if ci is not None else None
                      for ci, qi in zip(held_c, rotation)]
            denominators = [activation_denominator(wi, ci) for wi, ci in zip(w, c)]
            held_denominators = [activation_denominator(wi, ci) if ci is not None else None
                                 for wi, ci in zip(w, held_c)]
            s = [x.norm(dim=1) for x in w]
            base_started = stage_start()
            majority = (vote(members_sign, _seeds(config, layer, key, group_id),
                             row_chunk=config["row_chunk"])
                        if not only_e else None)
            aware = vote(members_sign, _seeds(config, layer, key, group_id),
                         row_chunk=config["row_chunk"], weight_factors=(s, p))
            code = ({"A": majority, "B": aware} if not only_e else {"B": aware})
            scales = {}
            unscaled_by_case = {case: unscaled_base(
                bits, g32, qjl_correction=not (only_e and case == "B"))
                for case, bits in code.items()}
            for case in code:
                unscaled = unscaled_by_case[case]
                scales[case] = [optimized_scale(wi, unscaled, ci) for wi, ci in zip(w, c)]
                if case in parts:
                    parts[case]["sketches"][group_id] = pack_signs(code[case]).cpu()
            base_approx = {case: [si[:, None] * unscaled_by_case[case]
                                  for si in scales[case]] for case in code}
            residual = {case: [wi - bi for wi, bi in zip(w, base_approx[case])]
                        for case in code}
            base_losses = {case: [cached_activation_loss(wi, bi, ci, den)
                                  for wi, bi, ci, den in zip(w, base_approx[case], c, denominators)]
                           for case in code}
            if "E" in config["cases"]:
                if only_e:
                    e_scales, e_base, e_residual = (scales["B"], base_approx["B"],
                                                     residual["B"])
                else:
                    e_unscaled = unscaled_base(aware, g32, qjl_correction=False)
                    e_scales = [optimized_scale(wi, e_unscaled, ci)
                                for wi, ci in zip(w, c)]
                    e_base = [si[:, None] * e_unscaled for si in e_scales]
                    e_residual = [wi - bi for wi, bi in zip(w, e_base)]
            stage_end("base_voting_and_scale_seconds", base_started)
            if base_only_fast:
                # Rank zero stores the same Case E code and scales as the old
                # no-refinement path. Empty factors preserve the shard format;
                # no residual factor is fitted or used at inference.
                parts_e[0]["sketches"][group_id] = pack_signs(aware).cpu()
                pair_agreement = (sum(float((members_sign[i] == members_sign[j]).float().mean())
                                      for i in range(len(members)) for j in range(i + 1, len(members))) /
                                  (len(members) * (len(members) - 1) / 2))
                for local, expert_id in enumerate(members):
                    final_base = e_base[local]
                    residual_i = e_residual[local]
                    base_loss = base_losses["B"][local]
                    parts_e[0]["scales"][expert_id] = e_scales[local].cpu()
                    factor["E"][0]["projections"][key][expert_id] = {
                        "u": torch.empty((rows, 0), dtype=torch.bfloat16),
                        "v": torch.empty((0, cols), dtype=torch.bfloat16)}
                    original_error = original_w[local] - rotate_rows(
                        final_base, rotation[local], inverse=True)
                    original_error_fro = original_error.norm()
                    original_denominator = original_w[local].norm().clamp_min(1e-30)
                    relative_weight = float(residual_i.norm() / w[local].norm().clamp_min(1e-30))
                    bit_preservation = float((members_sign[local] == aware).float().mean())
                    original_cal_energy = (original_error @ original_c[local] * original_error).sum().clamp_min(0)
                    original_cal_loss = float(original_cal_energy /
                                              activation_denominator(original_w[local], original_c[local]))
                    extra = {
                        "weight_error_fro": float(original_error_fro),
                        "activation_error_fro": math.sqrt(float(original_cal_energy)),
                        "base_weight_error_fro": float(original_error_fro),
                        "weight_relative_error_original": float(
                            original_error_fro / original_denominator),
                        "calibration_relative_l2_error_original": math.sqrt(original_cal_loss),
                        "bit_preservation_before_refinement": bit_preservation,
                        "bit_preservation_after_refinement": bit_preservation}
                    if original_held_c[local] is not None:
                        held_energy = (original_error @ original_held_c[local] * original_error).sum().clamp_min(0)
                        extra["heldout_relative_l2_error_original"] = math.sqrt(float(
                            held_energy / activation_denominator(original_w[local],
                                                                  original_held_c[local])))
                    records.append({"layer": layer, "projection": key, "expert": expert_id,
                                    "group": group_id, "case": "E", "rank": 0,
                                    "pre_bundle_bit_agreement": pair_agreement,
                                    "bit_preservation": extra["bit_preservation_before_refinement"],
                                    "svd_energy": 0., "base_weight_relative_error": relative_weight,
                                    "residual_weight_ratio": relative_weight,
                                    "base_activation_loss": base_loss,
                                    "residual_activation_ratio": math.sqrt(base_loss),
                                    "theoretical_tail_error": 1., "spectrum_file": None,
                                    "spectrum_source_energy": None,
                                    "spectrum_is_estimate": config["svd_method"] == "randomized",
                                    "activation_loss": base_loss,
                                    "heldout_activation_loss": (cached_activation_loss(
                                        w[local], final_base, held_c[local], held_denominators[local])
                                        if held_c[local] is not None else None),
                                    "weight_relative_error": relative_weight,
                                    "pre_refine_loss": base_loss, "post_refine_loss": base_loss,
                                    "refine_rollback": False, "accepted_flip_ratio": 0.,
                                    "refinement_wall_seconds": 0., "accepted_flips": 0,
                                    "candidate_flips": 0, "loss_before": None,
                                    "loss_after": None, **extra})
                    parts_e[0]["group_id"][expert_id] = group_id
                group_seconds = time.perf_counter() - started
                for row in records[first_record:]:
                    row["group_compression_seconds"] = group_seconds
                    row.update(align_metrics)
                    row.update(individual_alignment[members.index(row["expert"])])
                if progress is not None:
                    progress(layer, key, group_id, len(groups))
                if has_meta:
                    del w, members_sign, covariance_items, c, roots, cg, p
                    del base_approx, residual, unscaled_by_case, e_base, e_residual
                    del original_w, original_c, original_held_c, rotation_fp32
                continue
            f = {case: [] for case in ("C", "D")}
            d_singular = {}
            source_energies = {}
            e_factors, e_singular, e_source_energies = [], {}, {}
            pair_agreement = (sum(float((members_sign[i] == members_sign[j]).float().mean())
                                  for i in range(len(members)) for j in range(i + 1, len(members))) /
                              (len(members) * (len(members) - 1) / 2))
            for local, expert_id in enumerate(members):
                requested = []
                if "C" in config["cases"]:
                    requested.append(("C", "B", None))
                if "D" in config["cases"] or "E" in config["cases"]:
                    requested.append(("D", "B", c[local]))
                for case, base_case, covariance in requested:
                    svd_started = stage_start()
                    u, v, singular, _, spectrum_energy = svd_factors(residual[base_case][local],
                        max_rank, covariance, config["ridge"], config["svd_method"],
                        oversample=config.get("svd_oversample", 16),
                        roots=roots[local] if covariance is not None else None,
                        niter=config.get("svd_niter", 2),
                        seed=_svd_seed(config, layer, key, expert_id, case, max_rank),
                        return_source_energy=True)
                    stage_end(f"svd_{case}_seconds", svd_started)
                    svd_counts["initial_svd_calls"] += int(max_rank > 0)
                    f[case].append((u, v))
                    source_energies[(case, local)] = float(spectrum_energy)
                    if full_diagnostics and not only_e:
                        spectra[f"{key}_{expert_id}_{case}"] = singular.cpu().numpy()
                    if case == "D":
                        d_singular[local] = singular
                        if only_e:
                            e_factors.append((u, v))
                            e_singular[local] = singular
                            e_source_energies[local] = float(spectrum_energy)
                    ordinary_metrics = {}
                    if full_diagnostics and alignment and case == "D" and not only_e:
                        ordinary_started = stage_start()
                        ordinary = torch.linalg.svdvals(residual[base_case][local].float())
                        stage_end("ordinary_svd_seconds", ordinary_started)
                        ordinary_energy = float(residual[base_case][local].square().sum())
                        spectra[f"{key}_{expert_id}_{case}_ordinary"] = ordinary.cpu().numpy()
                        ordinary_metrics = {**spectrum_retention(ordinary, ordinary_energy,
                                                                  "ordinary_svd"),
                                            "ordinary_spectrum_source_energy": ordinary_energy}
                    aware_metrics = (spectrum_retention(singular, spectrum_energy,
                                                        "activation_svd") if alignment else {})
                    if not only_e:
                        factor[case]["projections"][key][expert_id] = {"u": u.cpu(), "v": v.cpu()}
                    if only_e:
                        continue
                    # Randomized SVD returns only its captured singular values.
                    # Normalize retention by the full source energy, not by
                    # that truncated list.
                    for rank in ranks:
                        ui, vi = u[:, :rank], v[:rank]
                        energy = float(singular[:rank].square().sum() / spectrum_energy)
                        approx = base_approx[base_case][local] + ui.float() @ vi.float()
                        extra = {}
                        if alignment:
                            extra = {**ordinary_metrics, **aware_metrics,
                                     **(original_space_metrics(original_w[local], approx,
                                         rotation[local], original_c[local], original_held_c[local])
                                        if full_diagnostics else {})}
                        records.append({"layer": layer, "projection": key, "expert": expert_id,
                                        "group": group_id, "case": case, "rank": rank,
                                        "pre_bundle_bit_agreement": pair_agreement,
                                        "bit_preservation": float((members_sign[local] == aware).float().mean()),
                                        "base_weight_relative_error": float(residual[base_case][local].norm() /
                                                                            w[local].norm().clamp_min(1e-30)),
                                        "residual_weight_ratio": float(residual[base_case][local].norm() /
                                                                       w[local].norm().clamp_min(1e-30)),
                                        "base_activation_loss": base_losses[base_case][local],
                                        "residual_activation_ratio": math.sqrt(base_losses[base_case][local]),
                                        "svd_energy": energy,
                                        "theoretical_tail_error": math.sqrt(max(0., 1. - energy)),
                                        "activation_svd_absolute_tail_error_fro": math.sqrt(
                                            max(0., source_energies[(case, local)] * (1. - energy))),
                                        "spectrum_file": (f"spectrum_layer_{layer}.npz:{key}_{expert_id}_{case}"
                                                          if full_diagnostics else None),
                                        "spectrum_source_energy": source_energies[(case, local)],
                                        "spectrum_is_estimate": config["svd_method"] == "randomized",
                                        "activation_loss": cached_activation_loss(w[local], approx, c[local], denominators[local]),
                                        "heldout_activation_loss": (cached_activation_loss(w[local], approx, held_c[local], held_denominators[local])
                                                                    if held_c[local] is not None else None),
                                        "weight_relative_error": float((w[local] - approx).norm() /
                                                                       w[local].norm().clamp_min(1e-30)),
                                        **extra})
                if "E" in config["cases"] and not only_e:
                    svd_started = stage_start()
                    u, v, singular, _, spectrum_energy = svd_factors(
                        e_residual[local], max_rank, c[local], config["ridge"],
                        config["svd_method"],
                        oversample=config.get("svd_oversample", 16),
                        roots=roots[local], niter=config.get("svd_niter", 2),
                        seed=_svd_seed(config, layer, key, expert_id, "D", max_rank),
                        return_source_energy=True)
                    stage_end("svd_D_for_E_seconds", svd_started)
                    svd_counts["initial_svd_calls"] += int(max_rank > 0)
                    e_factors.append((u, v))
                    e_singular[local] = singular
                    e_source_energies[local] = float(spectrum_energy)
            if "E" in config["cases"]:
                geometry_started = stage_start()
                geometry = (refinement_geometry(w, c, g, individual_signs=members_sign,
                             projected_covariances=cg, projected_energies=p)
                            if config["refine_sweeps"] else None)
                stage_end("refinement_geometry_seconds", geometry_started)
                initial_metrics, initial_values = {}, {}
                # Retain only this group's small singular vectors and the last
                # candidate's code/scales. Large residual matrices are transient.
                previous_code = previous_scales = None
                previous_factors, previous_values = {}, {}
                if loco_spectra_selected:
                    for local, expert_id in enumerate(members):
                        residual_matrix = e_residual[local]
                        ordinary = spectrum_values(residual_matrix, "ordinary")
                        weighted = e_singular[local]
                        if not weighted.numel():
                            weighted = spectrum_values(residual_matrix @ roots[local][0], "activation")
                        initial_values[local] = ordinary, weighted
                        initial_metrics[local] = _loco_spectra(spectra, f"{key}_{expert_id}_initial",
                            residual_matrix, ordinary, weighted, e_source_energies[local],
                            w[local], denominators[local], "loco_initial")
                    del residual_matrix
                for rank in ranks:
                    d_factors = [(u[:, :rank], v[:rank]) for u, v in e_factors]
                    refined_cache_path = None
                    refined_fingerprint = None
                    if cache_dir and fingerprint:
                        refined_key = {"gpa_fingerprint": fingerprint, "rank": rank,
                                       "ranks": ranks,
                                       "refine_sweeps": config["refine_sweeps"],
                                       "refine_block": config["refine_block"],
                                       "refine_row_chunk": config.get("refine_row_chunk", config["row_chunk"]),
                                       "conflict_only": config["conflict_only"],
                                       "bundle_seed": config["bundle_seed"],
                                       "projection_seed": config["projection_seed"],
                                       "svd_method": config["svd_method"],
                                       "svd_oversample": config.get("svd_oversample", 16),
                                       "svd_niter": config.get("svd_niter", 2),
                                       "svd_seed": config.get("svd_seed", 0),
                                       "ridge": config["ridge"]}
                        refined_fingerprint = hashlib.sha256(json.dumps(refined_key,
                            sort_keys=True).encode()).hexdigest()
                        refined_cache_path = Path(cache_dir) / (
                            f"layer_{layer}_{key}_group_{group_id}_rank_{rank}_"
                            f"{refined_fingerprint[:16]}_refined.pt")
                    cached_refinement = None
                    if refined_cache_path is not None and refined_cache_path.exists():
                        try:
                            candidate = torch.load(refined_cache_path, map_location="cpu",
                                                   weights_only=False)
                            valid_refinement = (candidate.get("code") is not None and
                                candidate["code"].shape == aware.shape and
                                len(candidate.get("scales", ())) == len(members) and
                                all(scale.shape == (rows,) for scale in candidate["scales"]))
                            if candidate.get("fingerprint") == refined_fingerprint and valid_refinement:
                                cached_refinement = candidate
                        except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
                            pass
                    if cached_refinement is None:
                        refine_started = stage_start()
                        refine_wall_started = time.perf_counter()
                        refined_code, refinement = refine_group(aware, w, c, e_scales, d_factors, g,
                            sweeps=config["refine_sweeps"], block_size=config["refine_block"],
                            row_chunk=config.get("refine_row_chunk", config["row_chunk"]),
                            conflict_only=config["conflict_only"],
                            geometry=geometry, qjl_correction=False)
                        refine_wall_seconds = time.perf_counter() - refine_wall_started
                        stage_end("bit_refinement_seconds", refine_started)
                    else:
                        refined_code = cached_refinement["code"].to(g.device)
                        refinement = cached_refinement["metrics"]
                        refine_wall_seconds = 0.
                    reoptimization_started = stage_start()
                    unscaled = unscaled_base(refined_code, g32, qjl_correction=False)
                    refined_scale = ([optimized_scale(wi - ui.float() @ vi.float(), unscaled, ci)
                                      for wi, ci, (ui, vi) in zip(w, c, d_factors)]
                                     if cached_refinement is None else
                                     [scale.to(g.device) for scale in cached_refinement["scales"]])
                    if refined_cache_path is not None and cached_refinement is None:
                        temporary = refined_cache_path.with_suffix(f".{os.getpid()}.tmp")
                        torch.save({"fingerprint": refined_fingerprint,
                                    "code": refined_code.cpu(),
                                    "scales": [scale.cpu() for scale in refined_scale],
                                    "metrics": refinement}, temporary)
                        os.replace(temporary, refined_cache_path)
                    proposal = []
                    same_initial_code = loco_analysis and torch.equal(refined_code, aware)
                    same_previous_code = (loco_analysis and previous_code is not None
                                          and torch.equal(refined_code, previous_code))
                    same_initial, same_previous, candidate_factors = {}, {}, {}
                    for local, expert_id in enumerate(members):
                        same_initial[local] = same_initial_code and torch.equal(refined_scale[local], e_scales[local])
                        same_previous[local] = same_previous_code and torch.equal(refined_scale[local], previous_scales[local])
                        ri = w[local] - refined_scale[local][:, None] * unscaled
                        if reuse_exact and rank and same_initial[local]:
                            u, v = e_factors[local]
                            singular, source_energy = e_singular[local], e_source_energies[local]
                        elif reuse_exact and rank and same_previous[local] and local in previous_factors:
                            u, v, singular, source_energy = previous_factors[local]
                        else:
                            svd_started = stage_start()
                            fit_rank = max_rank if reuse_exact and rank else rank
                            u, v, singular, _, source_energy = svd_factors(ri, fit_rank, c[local],
                                config["ridge"], config["svd_method"],
                                oversample=config.get("svd_oversample", 16),
                                roots=roots[local], niter=config.get("svd_niter", 2),
                                seed=_svd_seed(config, layer, key, expert_id, "E", rank),
                                return_source_energy=True)
                            svd_counts["refined_svd_calls"] += int(rank > 0)
                            stage_end("svd_E_seconds", svd_started)
                        source_energy = float(source_energy)
                        if reuse_exact and rank:
                            candidate_factors[local] = (u, v, singular, source_energy)
                        u, v = u[:, :rank], v[:rank]
                        energy = float(singular[:rank].square().sum() / max(source_energy, 1e-30))
                        before = cached_activation_loss(w[local], e_base[local] +
                            d_factors[local][0].float() @ d_factors[local][1].float(), c[local], denominators[local])
                        after = cached_activation_loss(w[local], refined_scale[local][:, None] * unscaled +
                                                u.float() @ v.float(), c[local], denominators[local])
                        proposal.append((u, v, energy, before, after, singular,
                                         float(source_energy)))
                    stage_end("residual_reoptimization_seconds", reoptimization_started)
                    rollback = sum(item[4] for item in proposal) > sum(item[3] for item in proposal) + 1e-8
                    parts_e[rank]["sketches"][group_id] = pack_signs(aware if rollback else refined_code).cpu()
                    candidate_values = {}
                    for local, expert_id in enumerate(members):
                        u, v, energy, before, after, singular, source_energy = proposal[local]
                        if rollback:
                            u, v = d_factors[local]
                            singular = e_singular[local]
                            source_energy = e_source_energies[local]
                            energy = float(singular[:rank].square().sum() /
                                           max(source_energy, 1e-30))
                        final_scale = e_scales[local] if rollback else refined_scale[local]
                        final_code = aware if rollback else refined_code
                        final_base = final_scale[:, None] * ((unscaled_by_case["B"] if only_e else e_unscaled)
                                                               if rollback else unscaled)
                        aligned_singular, aligned_source_energy = singular, source_energy
                        if offline_gpa:
                            # GPA decides only H and a. The deployed residual and
                            # its activation geometry stay in original coordinates.
                            original_residual = original_w[local] - final_base
                            svd_started = stage_start()
                            u, v, singular, energy, source_energy = svd_factors(
                                original_residual, rank, original_c[local], config["ridge"],
                                config["svd_method"], oversample=config.get("svd_oversample", 16),
                                roots=original_roots[local], niter=config.get("svd_niter", 2),
                                seed=_svd_seed(config, layer, key, expert_id, "E", rank),
                                return_source_energy=True)
                            stage_end("offline_original_svd_seconds", svd_started)
                            source_energy = float(source_energy)
                        parts_e[rank]["scales"][expert_id] = final_scale.cpu()
                        factor["E"][rank]["projections"][key][expert_id] = (
                            {"u": u.to("cpu", copy=True, memory_format=torch.contiguous_format),
                             "v": v.to("cpu", copy=True, memory_format=torch.contiguous_format)}
                            if is_loco_alignment else {"u": u.cpu(), "v": v.cpu()})
                        if loco_spectra_selected or (not loco_analysis and spectrum_mode != "none"):
                            spectra[f"{key}_{expert_id}_E_r{rank}"] = singular.cpu().numpy()
                        approximation = final_base + u.float() @ v.float()
                        metric_w = original_w[local] if offline_gpa else w[local]
                        metric_c = original_c[local] if offline_gpa else c[local]
                        metric_held_c = original_held_c[local] if offline_gpa else held_c[local]
                        metric_denominator = activation_denominator(metric_w, metric_c)
                        base_loss = cached_activation_loss(metric_w, final_base, metric_c,
                                                           metric_denominator)
                        extra = {}
                        if alignment:
                            extra = {**spectrum_retention(singular, source_energy,
                                                          "activation_svd"),
                                     "bit_preservation_before_refinement": float((
                                         members_sign[local] == aware).float().mean()),
                                     "bit_preservation_after_refinement": float((
                                         members_sign[local] == (aware if rollback else refined_code)
                                         ).float().mean())}
                            if full_diagnostics and not offline_gpa:
                                extra.update(original_space_metrics(original_w[local], approximation,
                                    rotation[local], original_c[local], original_held_c[local]))
                        if (alignment and full_diagnostics and not offline_gpa
                                and (not loco_analysis or loco_spectra_selected)) or loco_spectra_selected:
                            ordinary_residual = w[local] - final_base
                            if loco_spectra_selected and (rollback or same_initial[local]):
                                ordinary, weighted = initial_values[local]
                            elif loco_spectra_selected and same_previous[local] and local in previous_values:
                                ordinary, weighted = previous_values[local]
                            else:
                                ordinary = spectrum_values(ordinary_residual, "ordinary")
                                weighted = None
                            if alignment and full_diagnostics and not offline_gpa:
                                ordinary_energy = float(ordinary_residual.square().sum())
                                spectra[f"{key}_{expert_id}_E_r{rank}_ordinary"] = ordinary.cpu().numpy()
                                extra.update(spectrum_retention(ordinary, ordinary_energy, "ordinary_svd"))
                                extra["ordinary_spectrum_source_energy"] = ordinary_energy
                            if loco_spectra_selected and not rollback:
                                if singular.numel():
                                    weighted = singular
                                elif weighted is None or (not reuse_exact and weighted.numel() < min(ordinary_residual.shape)):
                                    weighted = spectrum_values(ordinary_residual @ roots[local][0], "activation")
                                candidate_values[local] = ordinary, weighted
                                extra.update(_loco_spectra(spectra, f"{key}_{expert_id}_refined_r{rank}",
                                    ordinary_residual, ordinary, weighted, source_energy,
                                    w[local], denominators[local], "loco_refined"))
                        if offline_gpa and compare_spectra:
                            compared = (
                                ("aligned_residual", w[local] - final_base, c[local],
                                 roots[local], aligned_singular, aligned_source_energy),
                                ("rotation_correction", original_w[local] - w[local],
                                 original_c[local], original_roots[local], None, None),
                                ("original_residual", original_w[local] - final_base,
                                 original_c[local], original_roots[local], singular, source_energy))
                            for label, residual_matrix, covariance, root_pair, aware_s, aware_energy in compared:
                                ordinary = torch.linalg.svdvals(residual_matrix.float())
                                aware_matrix = residual_matrix.float() @ root_pair[0]
                                if aware_s is None or aware_s.numel() != min(aware_matrix.shape):
                                    aware_s = torch.linalg.svdvals(aware_matrix)
                                ordinary_energy = float(residual_matrix.float().square().sum())
                                aware_energy = float(aware_matrix.square().sum())
                                for kind, values, total in (("ordinary", ordinary, ordinary_energy),
                                                            ("activation", aware_s, aware_energy)):
                                    prefix = f"{label}_{kind}"
                                    extra.update(_full_spectrum_metrics(values, total, prefix))
                                    spectra[f"{key}_{expert_id}_{prefix}_r{rank}"] = values.cpu().numpy()
                        original_metric_w = original_w[local] if alignment else w[local]
                        original_metric_c = original_c[local] if alignment else c[local]
                        original_metric_held = (original_held_c[local] if alignment else
                                                held_c[local])
                        deployed_base = (rotate_rows(final_base, rotation[local], inverse=True)
                                         if alignment and not offline_gpa else final_base)
                        deployed_approximation = (rotate_rows(approximation, rotation[local],
                                                          inverse=True)
                                                 if alignment and not offline_gpa else approximation)
                        original_error = original_metric_w - deployed_approximation
                        extra.update({
                            "weight_error_fro": float(original_error.norm()),
                            "activation_error_fro": math.sqrt(max(0., float(
                                (original_error @ original_metric_c * original_error).sum()))),
                            "base_weight_error_fro": float((original_metric_w - deployed_base).norm()),
                            "weight_relative_error_original": float(original_error.norm() /
                                original_metric_w.norm().clamp_min(1e-30)),
                            "calibration_relative_l2_error_original": math.sqrt(max(0.,
                                activation_loss(original_metric_w, deployed_approximation,
                                                original_metric_c))),
                        })
                        if original_metric_held is not None:
                            extra["heldout_relative_l2_error_original"] = math.sqrt(max(0.,
                                activation_loss(original_metric_w, deployed_approximation,
                                                original_metric_held)))
                        if loco_analysis:
                            base_error = original_metric_w - deployed_base
                            residual_error = w[local] - final_base
                            proposed_base = refined_scale[local][:, None] * unscaled if rollback else final_base
                            extra.update(
                                loco_base_cosine=float(torch.nn.functional.cosine_similarity(
                                    original_metric_w.flatten(), deployed_base.flatten(), dim=0)),
                                loco_base_weight_relative_l2=loco.relative_l2(deployed_base, original_metric_w),
                                loco_base_calibration_relative_l2=loco.activation_relative_l2(
                                    base_error, original_metric_w, original_metric_c),
                                loco_base_heldout_projection_relative_l2=loco.activation_relative_l2(
                                    base_error, original_metric_w, original_metric_held),
                                loco_final_heldout_projection_relative_l2=extra.get("heldout_relative_l2_error_original"),
                                loco_initial_base_calibration_relative_l2=math.sqrt(
                                    cached_activation_loss(w[local], e_base[local], c[local], denominators[local])),
                                loco_initial_base_heldout_projection_relative_l2=(
                                    math.sqrt(cached_activation_loss(w[local], e_base[local], held_c[local],
                                                                    held_denominators[local]))
                                    if held_c[local] is not None else None),
                                loco_proposed_base_calibration_relative_l2=math.sqrt(
                                    cached_activation_loss(w[local], proposed_base, c[local], denominators[local])),
                                loco_proposed_base_heldout_projection_relative_l2=(
                                    math.sqrt(cached_activation_loss(w[local], proposed_base, held_c[local],
                                                                    held_denominators[local]))
                                    if held_c[local] is not None else None),
                                loco_residual_weight_ratio=float(residual_error.norm() / w[local].norm().clamp_min(1e-30)),
                                loco_residual_activation_ratio=math.sqrt(base_loss),
                                loco_residual_reconstruction_relative_l2=loco.relative_l2(u.float() @ v.float(),
                                                                                        residual_error),
                                loco_candidate_acceptance_ratio=refinement["accepted_flips"] /
                                    max(1, refinement["candidate_flips"]),
                                loco_refine_rollback_count=int(rollback),
                                loco_bit_refine_rollback_count=int(refinement.get("refinement_objective_rollback", False)),
                                loco_committed_flips=0 if rollback else refinement["accepted_flips"],
                                **initial_metrics.get(local, {}))
                            if loco_spectra_selected and rollback:
                                extra.update({k.replace("loco_initial", "loco_refined"): value
                                              for k, value in initial_metrics[local].items()})
                        records.append({"layer": layer, "projection": key, "expert": expert_id,
                                        "group": group_id, "case": "E", "rank": rank,
                                        "pre_bundle_bit_agreement": pair_agreement,
                                        "bit_preservation": float((members_sign[local] ==
                                            (aware if rollback else refined_code)).float().mean()),
                                        "svd_energy": energy,
                                        "base_weight_relative_error": float((metric_w -
                                            final_base).norm() /
                                             metric_w.norm().clamp_min(1e-30)),
                                        "residual_weight_ratio": float((metric_w - final_base).norm() /
                                                                       metric_w.norm().clamp_min(1e-30)),
                                        "base_activation_loss": base_loss,
                                        "residual_activation_ratio": math.sqrt(base_loss),
                                        "theoretical_tail_error": math.sqrt(max(0., 1. - energy)),
                                        "activation_svd_absolute_tail_error_fro": math.sqrt(
                                            max(0., source_energy * (1. - energy))),
                                        "spectrum_file": (f"spectrum_layer_{layer}.npz:{key}_{expert_id}_E_r{rank}"
                                                          if loco_spectra_selected or
                                                          (not loco_analysis and spectrum_mode != "none") else None),
                                        "spectrum_source_energy": source_energy,
                                        "spectrum_is_estimate": config["svd_method"] == "randomized",
                                        "activation_loss": (cached_activation_loss(metric_w, approximation,
                                            metric_c, metric_denominator) if offline_gpa else
                                            before if rollback else after),
                                        "heldout_activation_loss": (activation_loss(metric_w, approximation,
                                            metric_held_c) if metric_held_c is not None else None),
                                        "weight_relative_error": float((metric_w - approximation).norm() /
                                                                       metric_w.norm().clamp_min(1e-30)),
                                        "pre_refine_loss": before, "post_refine_loss": after,
                                        "refine_rollback": rollback,
                                        "accepted_flip_ratio": refinement["accepted_flips"] / (rows * bank.d),
                                        "refinement_wall_seconds": refine_wall_seconds,
                                        **refinement, **extra})
                    previous_code, previous_scales = refined_code, refined_scale
                    previous_factors, previous_values = candidate_factors, candidate_values
                del previous_code, previous_scales, previous_factors, previous_values
                del candidate_factors, candidate_values
            for local, expert_id in enumerate(members):
                for case in parts:
                    parts[case]["scales"][expert_id] = scales[case][local].cpu()
                    approx = base_approx[case][local]
                    records.append({"layer": layer, "projection": key, "expert": expert_id,
                                    "group": group_id, "case": case, "rank": 0,
                                    "pre_bundle_bit_agreement": pair_agreement,
                                    "bit_preservation": float((members_sign[local] == code[case]).float().mean()),
                                    "activation_loss": base_losses[case][local],
                                    "heldout_activation_loss": (cached_activation_loss(w[local], approx, held_c[local], held_denominators[local])
                                                                if held_c[local] is not None else None),
                                    "weight_relative_error": float((w[local] - approx).norm() /
                                                                   w[local].norm().clamp_min(1e-30)),
                                    "base_weight_relative_error": float(residual[case][local].norm() /
                                                                        w[local].norm().clamp_min(1e-30)),
                                    "base_activation_loss": base_losses[case][local],
                                    "residual_weight_ratio": float(residual[case][local].norm() /
                                                                   w[local].norm().clamp_min(1e-30)),
                                    "residual_activation_ratio": math.sqrt(base_losses[case][local]),
                                    "calibration_count": entries[local]["count"] if entries[local] else 0})
                for case in parts:
                    parts[case]["group_id"][expert_id] = group_id
                for part in parts_e.values():
                    part["group_id"][expert_id] = group_id
            group_seconds = time.perf_counter() - started
            for row in records[first_record:]:
                row["group_compression_seconds"] = group_seconds
                if residency is not None:
                    row.update(residency.metrics())
                if initial_svd_counts is not None:
                    row.update({f"loco_group_{name}": count - initial_svd_counts[name]
                                for name, count in svd_counts.items()})
                if alignment or only_e:
                    row.update(align_metrics)
                    row.update(individual_alignment[members.index(row["expert"])])
            if progress is not None:
                progress(layer, key, group_id, len(groups))
            if has_meta or not alignment or is_loco_alignment:
                del w, members_sign, covariance_items, c, roots, cg, p
                del item, c_i, cg_i, roots_i, cached_item
                del base_approx, residual, unscaled_by_case, held_c, base_losses
                del denominators, held_denominators, s, scales, code, aware, unscaled, f
                if alignment:
                    del original_w, original_c, original_held_c, rotation_fp32
                if "E" in config["cases"]:
                    del e_base, e_residual, e_scales, e_factors, d_factors, proposal
                    del geometry, refined_code, refined_scale, ri, approximation
                    del final_base, original_error, deployed_base, deployed_approximation
                    del initial_values, initial_metrics
                if offline_gpa:
                    del original_roots, roots_on_device
        profile_group = None
        for case in parts:
            base[case]["projections"][key] = parts[case]
        for rank in ranks:
            refined[rank]["projections"][key] = parts_e[rank]
        if residency is not None:
            residency.end_projection(key)
        del weights, signs, packed
    for row in records:
        row["activation_relative_l2_error"] = math.sqrt(max(0., row["activation_loss"]))
        heldout_loss = row.get("heldout_activation_loss")
        row["heldout_relative_l2_error"] = (math.sqrt(max(0., heldout_loss))
                                             if heldout_loss is not None else None)
    if loco_analysis and heldout and heldout.get("loco_probes"):
        _loco_heldout_ffn(block, layer, config, banks, refined, factor, heldout["loco_probes"],
                          records, g.device, residency)
    if pending_events:
        pending_events[-1][2].synchronize()
        for name, started, ended, group in pending_events:
            elapsed = started.elapsed_time(ended) / 1000.
            profile[name] = profile.get(name, 0.) + elapsed
            if group is not None:
                stages = group_profile.setdefault(group, {})
                stages[name] = stages.get(name, 0.) + elapsed
    if group_profile:
        for row in records:
            row.update({f"loco_group_{name}": value
                        for name, value in group_profile.get((row["projection"], row["group"]), {}).items()})
    if profile is not None:
        profile.update(svd_counts)
        profile["activation_aware_residual_svd_seconds"] = (
            profile.get("svd_D_seconds", 0.) + profile.get("svd_D_for_E_seconds", 0.) +
            profile.get("svd_E_seconds", 0.) + profile.get("offline_original_svd_seconds", 0.))
    return base, factor, refined, records, spectra


def loco_rotation_path(root, layer):
    return root / f"loco_rotations_layer_{layer}.pt"


def _stored_loco_rotations(root, layer, state, config):
    path = loco_rotation_path(root, layer)
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (payload["format"] != loco.LAYER_FORMAT or payload["layer"] != layer
            or payload["options"] != config["loco"]
            or payload["model"] != config.get("loco_model_identity")):
        raise ValueError(f"Case E LoCO rotation checkpoint fingerprint differs: {path}")
    for key in KEYS:
        part = state["projections"][key]
        saved = payload["projections"][key]
        if saved["groups"] != part["groups"] or part.get("rotations"):
            raise ValueError(f"Case E LoCO checkpoint grouping differs: {path}, {key}")
        loco.validate_rotations(saved["rotations"], part["groups"], part["shape"][1], config["loco"])
    return payload["projections"]


def install_layer(block, base_state, factor_state, config, banks, backend):
    if base_state.get("format") != FORMAT or (factor_state is not None and
                                             factor_state.get("format") != FORMAT):
        raise ValueError("wrong activation bundle format")
    case_e = base_state.get("case") == "E"
    if case_e and (base_state.get("scale_convention") != CASE_E_SCALE_CONVENTION or
                   (factor_state is not None and factor_state.get("scale_convention") !=
                    CASE_E_SCALE_CONVENTION) or
                   config.get("case_e_scale_convention", CASE_E_SCALE_CONVENTION) !=
                   CASE_E_SCALE_CONVENTION):
        raise ValueError("Case E checkpoint uses an incompatible scaling convention")
    offline_gpa = bool(config.get("offline_gpa", False))
    if case_e and (bool(base_state.get("offline_gpa", False)) != offline_gpa or
                   (factor_state is not None and
                    bool(factor_state.get("offline_gpa", False)) != offline_gpa)):
        raise ValueError("Case E offline GPA checkpoint setting differs from manifest")
    device = _execution_device(block)
    n = len(block.experts)
    shared = {}
    for key in KEYS:
        part = base_state["projections"][key]
        validate_groups(part["groups"], n, config["group_size"])
        if config.get("alignment") == "loco":
            loco.validate_rotations(part.get("rotations", {}), part["groups"], part["shape"][1], config["loco"])
        if offline_gpa and part.get("rotations"):
            raise ValueError("offline GPA checkpoint cannot contain rotations")
        shared[key] = {int(i): t.to(device) for i, t in part["sketches"].items()}
    experts = []
    for expert_id in range(n):
        bases, corrections, rotations = {}, {}, {}
        for key in KEYS:
            part = base_state["projections"][key]
            cols = part["shape"][1]
            bank = bank_for(banks, cols, config["qjl_d_factor"], config["projection_seed"])
            bases[key] = PackedResidual(shared[key][part["group_id"][expert_id]],
                part["scales"][expert_id].to(device), cols, bank.d, bank, backend,
                qjl_correction=not case_e)
            if expert_id in part.get("rotations", {}):
                stored = part["rotations"][expert_id]
                if config.get("alignment") == "loco":
                    rotations[key] = {name: item.to(device) if isinstance(item, torch.Tensor) else item
                                      for name, item in stored.items()}
                else:
                    rotations[key] = ({"type": "butterfly", "angles": stored["angles"].to(device)}
                                      if isinstance(stored, dict) else stored.to(device))
            if offline_gpa:
                if key in rotations:
                    raise ValueError("offline GPA inference cannot load rotations")
            elif config.get("alignment") == "butterfly":
                if key not in rotations or rotations[key]["angles"].dtype != torch.float32:
                    raise ValueError("missing or invalid butterfly angles")
            elif config.get("alignment", False) and config["alignment"] != "loco":
                anchor = part["groups"][part["group_id"][expert_id]][0]
                if (expert_id != anchor) != (key in rotations):
                    raise ValueError("missing or unexpected alignment rotation")
            if factor_state is not None:
                pair = factor_state["projections"][key][expert_id]
                if pair["u"].shape[1] and pair["v"].shape[0]:
                    corrections[key] = LowRankCorrection(pair["u"].to(device), pair["v"].to(device))
        experts.append(AlignedBundledBaseExpert(bases, corrections, backend, rotations)
                       if rotations else BundledBaseExpert(bases, corrections, backend))
    router = block.gate
    shared_expert = getattr(block, "shared_expert", None)
    shared_gate = getattr(block, "shared_expert_gate", None)
    top_k = block.top_k
    _install(block, experts)
    if (block.gate is not router or getattr(block, "shared_expert", None) is not shared_expert or
            getattr(block, "shared_expert_gate", None) is not shared_gate or block.top_k != top_k):
        raise AssertionError("router or shared expert changed")


def load_checkpoint(model, checkpoint_dir, case, backend, rank=None):
    if case not in CASES:
        raise ValueError(case)
    checkpoint_dir = Path(checkpoint_dir)
    config = json.loads((checkpoint_dir / "manifest.json").read_text())
    if config.get("format") != FORMAT:
        raise ValueError("wrong checkpoint format")
    if config.get("architecture"):
        from rescode.qjl.model_adapter import validate_model
        if validate_model(model) != config["architecture"]:
            raise ValueError("checkpoint model architecture differs")
    ranks = config.get("ranks", [config["rank"]])
    if rank is None:
        rank = max(ranks)
    if case in ("C", "D", "E") and rank not in ranks:
        raise ValueError(f"rank {rank} is unavailable in this checkpoint")
    banks = {}
    model._activation_bundle_banks = banks
    for layer in config["layers"]:
        base_name = (f"base_E_r{rank}_layer_{layer}.pt" if case == "E" else
                     f"base_{'A' if case == 'A' else 'B'}_layer_{layer}.pt")
        base = torch.load(checkpoint_dir / base_name,
                          map_location="cpu", weights_only=False)
        if case == "E" and config.get("alignment") == "loco":
            rotation_parts = _stored_loco_rotations(checkpoint_dir, layer, base, config)
            for key in KEYS:
                base["projections"][key]["rotations"] = rotation_parts[key]["rotations"]
        factor = (torch.load(checkpoint_dir / f"factor_{case}_r{rank}_layer_{layer}.pt",
                             map_location="cpu", weights_only=False) if case in ("C", "D", "E") else None)
        install_layer(model.model.layers[layer].mlp, base, factor, config, banks, backend)
    return config


def checkpoint_sizes(checkpoint_dir, config, case, rank=None):
    root = Path(checkpoint_dir)
    if rank is None:
        rank = max(config.get("ranks", [config["rank"]]))
    disk = (root / "manifest.json").stat().st_size
    sketch = scales = lowrank = rotation_bytes = count = angle_count = loco_parameter_count = 0
    for layer in config["layers"]:
        path = (root / f"base_E_r{rank}_layer_{layer}.pt" if case == "E" else
                root / f"base_{'A' if case == 'A' else 'B'}_layer_{layer}.pt")
        state = torch.load(path, map_location="cpu", weights_only=False)
        if case == "E" and bool(state.get("offline_gpa", False)) != bool(
                config.get("offline_gpa", False)):
            raise ValueError("Case E base checkpoint offline GPA setting differs")
        disk += path.stat().st_size
        if case == "E" and config.get("alignment") == "loco":
            rotation_parts = _stored_loco_rotations(root, layer, state, config)
            disk += loco_rotation_path(root, layer).stat().st_size
            for part in rotation_parts.values():
                rotation_bytes += sum(rotation_storage_bytes(factor) for factor in part["rotations"].values())
                loco_parameter_count += sum(factor["loco_u"].numel() + factor["loco_v"].numel()
                                            for factor in part["rotations"].values())
        for part in state["projections"].values():
            rows, cols = part["shape"]
            count += len(part["scales"]) * rows * cols
            sketch += sum(t.numel() * t.element_size() for t in part["sketches"].values())
            scales += sum(t.numel() * t.element_size() for t in part["scales"].values())
            for value in part.get("rotations", {}).values():
                if config.get("offline_gpa"):
                    raise ValueError("offline GPA checkpoint cannot contain rotations")
                tensor = value["angles"] if isinstance(value, dict) else value
                rotation_bytes += tensor.numel() * tensor.element_size()
                if isinstance(value, dict):
                    angle_count += tensor.numel()
        if case in ("C", "D", "E"):
            path = root / f"factor_{case}_r{rank}_layer_{layer}.pt"
            factors = torch.load(path, map_location="cpu", weights_only=False)
            if case == "E" and bool(factors.get("offline_gpa", False)) != bool(
                    config.get("offline_gpa", False)):
                raise ValueError("Case E factor checkpoint offline GPA setting differs")
            disk += path.stat().st_size
            lowrank += sum(t.numel() * t.element_size() for part in
                           factors["projections"].values() for expert in part.values()
                           for t in expert.values())
    return {"shared_sketch_bytes": sketch, "row_scale_bytes": scales,
            "lowrank_residual_bytes": lowrank, "alignment_bytes": rotation_bytes,
            "alignment_parameter_count": angle_count,
            **({"loco_rotation_factor_bytes": rotation_bytes, "loco_rotation_parameter_count": loco_parameter_count}
               if config.get("alignment") == "loco" else {}),
            "alignment_bpw": 8 * rotation_bytes / count,
            "actual_checkpoint_bytes": disk,
            "metadata_and_container_bytes": disk - sketch - scales - lowrank - rotation_bytes,
            "routed_weight_count": count, "effective_bpw": 8 * disk / count,
            "expert_compression_ratio": 2 * count / disk,
            "bf16_storage_reduction": 1 - disk / (2 * count)}
