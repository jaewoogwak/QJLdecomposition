import pytest
import torch

from rescode.qjl.global_expert_alignment import apply_rotation
from rescode.qjl.gpa_approx_weight import prepare_weight_rotation, weight_rotation_diagnostics


def _rotation(n):
    return torch.linalg.qr(torch.randn(n, n)).Q


@pytest.mark.parametrize("shape", [(11, 8), (5, 8), (8, 8)])
def test_weight_aware_fit_matches_dense_and_beats_unweighted_polar(shape):
    torch.manual_seed(22)
    m, n = shape
    weight = torch.randn(m, 2) @ torch.randn(2, n)
    q = _rotation(n)
    fit = prepare_weight_rotation(weight, q, n)
    delta = q - torch.eye(n)
    q_singular = torch.linalg.svdvals(delta)
    aligned = weight @ q
    for rank in (0, 2, min(m + 1, n), n):
        factor = fit.factors(rank)
        explicit = apply_rotation(torch.eye(n), factor)
        approximation = apply_rotation(weight, factor)
        torch.testing.assert_close(explicit.T @ explicit, torch.eye(n), atol=4e-6, rtol=4e-6)
        torch.testing.assert_close(approximation, weight @ explicit, atol=6e-6, rtol=6e-6)
        torch.testing.assert_close(approximation @ explicit.T, weight, atol=2e-5, rtol=2e-5)
        diagnostics, _ = weight_rotation_diagnostics(fit, factor, q_singular)
        assert diagnostics["qhat_orthogonality_error"] < 3e-6
        assert diagnostics["gram_preservation_relative_error"] < 3e-6
        error = torch.linalg.vector_norm(aligned - approximation)
        assert diagnostics["aligned_weight_relative_l2"] == pytest.approx(
            float(error / torch.linalg.vector_norm(aligned)), abs=3e-6)
        assert diagnostics["relative_rotation_error"] == pytest.approx(
            float(torch.linalg.vector_norm(q - explicit) / torch.linalg.vector_norm(q)), abs=3e-6)
        if rank == 0:
            assert factor is None
            torch.testing.assert_close(approximation, weight)
            continue
        p, r = factor["p"], factor["r"]
        identity = torch.eye(rank)
        torch.testing.assert_close(p.T @ p, identity, atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(r.T @ r, identity, atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(fit.cross[:rank, :rank], (weight @ p).T @ (aligned @ p))
        if rank < 5:
            independent = prepare_weight_rotation(weight, q, rank).factors(rank)
            # With a rank-deficient cross matrix the optimizer can be nonunique.
            independent_error = torch.linalg.vector_norm(aligned - apply_rotation(weight, independent))
            torch.testing.assert_close(error, independent_error, atol=4e-6, rtol=4e-6)
        u, _, vh = torch.linalg.svd(p.T @ q @ p)
        baseline_error = torch.linalg.vector_norm(
            aligned - apply_rotation(weight, {"p": p, "r": u @ vh}))
        assert error <= baseline_error + 1e-5
        assert diagnostics["rotation_storage_bytes"] == (n * rank + rank * rank) * 4
        if rank == n:
            torch.testing.assert_close(approximation, aligned, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("kind", ["missing", "identity", "zero_weight"])
def test_zero_deviation_and_projection_rank_limit(kind):
    w = torch.randn(4, 7) if kind != "zero_weight" else torch.zeros(4, 7)
    q = {"missing": None, "identity": torch.eye(7), "zero_weight": _rotation(7)}[kind]
    fit = prepare_weight_rotation(w, q, 7)
    assert fit.factors(7) is None
    assert not fit.singular.any()
    q_sv = torch.linalg.svdvals(q - torch.eye(7)) if q is not None else torch.zeros(7)
    row, cumulative = weight_rotation_diagnostics(fit, None, q_sv)
    assert row["rotation_storage_bytes"] == row["rotation_macs_per_token"] == 0
    assert row["weight_deviation_stable_rank"] == row["weight_deviation_rank_for_95pct"] == 0
    assert not cumulative.any()
    with pytest.raises(ValueError):
        fit.factors(8)
