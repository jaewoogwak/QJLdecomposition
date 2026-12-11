from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from rescode.qjl.direct_gpa import (DirectGPASettings, factor_diagnostics,
    fit_direct_gpa, support_gradient)
from rescode.qjl.global_expert_alignment import (PROJECTIONS, apply_rotation,
    compressed_expert_output, expert_output, reconstruct_projection, rotation_storage_bytes)


def test_direct_support_gradient_matches_autograd():
    gen = torch.Generator().manual_seed(11)
    z, center = torch.randn(2, 7, 6, generator=gen, dtype=torch.float64)
    p = torch.randn(6, 3, generator=gen, dtype=torch.float64).requires_grad_()
    delta = torch.randn(3, 3, generator=gen, dtype=torch.float64)
    error = z + ((z @ p) @ delta) @ p.T - center
    expected, = torch.autograd.grad(error.square().sum(), p)
    torch.testing.assert_close(support_gradient(z, p, delta, error), expected)


@pytest.mark.parametrize("rank", [1, 2, 3, 8])
def test_direct_is_orthogonal_feasible_and_improves(rank):
    gen = torch.Generator().manual_seed(901)
    weights = [torch.randn(12, 8, generator=gen) for _ in range(4)]
    settings = DirectGPASettings(outer_iters=5, inner_iters=3)
    result = fit_direct_gpa(weights, rank, device="cpu", settings=settings)
    repeated = fit_direct_gpa(weights, rank, device="cpu",
                              settings=replace(settings, expert_chunk_size=1))
    identity = torch.eye(weights[0].shape[1])
    assert result.rotations[0] is None and rotation_storage_bytes(result.rotations[0]) == 0
    objectives = [row["objective"] for row in result.history]
    assert objectives == sorted(objectives, reverse=True)
    assert result.profile["objective_after"] < result.profile["objective_before"]
    if rank < identity.shape[0]:
        assert result.profile["accepted_p_updates"] > 0
        assert any(row["support_overlap"] < .999 for row in result.experts[1:])
    aligned = []
    for weight, factor, same in zip(weights, result.rotations, repeated.rotations, strict=True):
        if factor is not None:
            torch.testing.assert_close(factor["p"].T @ factor["p"], torch.eye(rank), atol=3e-6, rtol=0)
            torch.testing.assert_close(factor["r"].T @ factor["r"], torch.eye(rank), atol=3e-6, rtol=0)
        q = apply_rotation(identity, factor)
        torch.testing.assert_close(q, apply_rotation(identity, same))
        torch.testing.assert_close(q.T @ q, identity, atol=3e-6, rtol=0)
        assert torch.linalg.matrix_rank(q - identity, atol=3e-6) <= rank
        torch.testing.assert_close(weight @ q @ q.T, weight, atol=7e-6, rtol=0)
        torch.testing.assert_close((weight @ q) @ (weight @ q).T, weight @ weight.T, atol=3e-5, rtol=0)
        metrics = factor_diagnostics(weight, factor)
        assert metrics["effective_rotation_rank"] <= rank
        assert metrics["qhat_orthogonality_error"] < 4e-6
        assert metrics["gram_preservation_relative_error"] < 4e-6
        assert metrics["rotation_roundtrip_relative_error"] < 4e-6
        aligned.append(F.normalize(weight, dim=1) @ q)
    center = torch.stack(aligned).mean(0)
    actual = sum((z - center).square().sum() for z in aligned) / sum(z.square().sum() for z in aligned)
    assert result.profile["objective_after"] == pytest.approx(float(actual), abs=3e-7)


@pytest.mark.parametrize("dimension", [2, 6, 64])
def test_direct_zero_skew_reflection_and_degenerate_support(dimension):
    anchor = torch.eye(dimension)
    reflected = anchor.clone()
    reflected[:, dimension // 2].neg_()
    result = fit_direct_gpa([anchor, reflected], 1, device="cpu")
    factor = result.rotations[1]
    assert result.experts[1]["initialization_fallback"] == "symmetric_ritz"
    assert factor["r"].item() == -1
    torch.testing.assert_close(apply_rotation(reflected, factor), anchor, atol=3e-6, rtol=0)
    assert result.profile["objective_after"] < 1e-10
    zeros = fit_direct_gpa([torch.zeros(6, 6)] * 2, 3, device="cpu")
    assert zeros.profile["objective_after"] == 0.
    assert zeros.rotations == [None, None]


def test_ambient_rank_matches_dense_fixed_anchor_procrustes():
    gen = torch.Generator().manual_seed(4)
    weights = [torch.randn(10, 6, generator=gen) for _ in range(4)]
    result = fit_direct_gpa(weights, 6, device="cpu", settings=DirectGPASettings(outer_iters=4, tol=0.))
    normalized = [F.normalize(w, dim=1) for w in weights]
    center = normalized[0]
    energy = sum(z.square().sum() for z in normalized)
    reference = []
    for _ in range(4):
        aligned = [normalized[0]]
        for z in normalized[1:]:
            u, _, vh = torch.linalg.svd(z.T @ center)
            aligned.append(z @ (u @ vh))
        center = torch.stack(aligned).mean(0)
        reference.append(float(sum((z - center).square().sum() for z in aligned) / energy))
    assert [row["objective"] for row in result.history[1:]] == pytest.approx(reference, abs=3e-7)


def test_direct_factorized_and_dense_ffn_agree():
    gen = torch.Generator().manual_seed(19)
    state = {"bases": {}, "experts": {1: {}}}
    for key, shape in zip(PROJECTIONS, ((6, 4), (6, 4), (4, 6)), strict=True):
        weights = [torch.randn(shape, generator=gen) for _ in range(2)]
        factor = fit_direct_gpa(weights, 2, device="cpu").rotations[1]
        assert factor is not None
        state["bases"][key] = {0: weights[0].to(torch.bfloat16)}
        state["experts"][1][key] = {"group": 0, "singleton": False, "rotation": factor,
            "u": torch.randn(shape[0], 2, generator=gen).to(torch.bfloat16),
            "v": torch.randn(2, shape[1], generator=gen).to(torch.bfloat16)}
    x = torch.randn(4, 4, generator=gen)
    dense = {key: reconstruct_projection(state, key, 1, 2) for key in PROJECTIONS}
    torch.testing.assert_close(compressed_expert_output(state, 1, 2, x),
                               expert_output(dense, x), atol=3e-5, rtol=1e-5)
