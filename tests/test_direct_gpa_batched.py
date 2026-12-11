from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

import rescode.qjl.direct_gpa_batched as batched
from rescode.qjl.direct_gpa import DirectGPAResult, DirectGPASettings, _procrustes, fit_direct_gpa
from rescode.qjl.direct_gpa import support_gradient as sequential_gradient
from rescode.qjl.global_expert_alignment import apply_rotation


def _weights(count=7, rows=18, columns=12):
    gen = torch.Generator().manual_seed(7)
    return [torch.randn(rows, columns, generator=gen) for _ in range(count)]


def test_batched_procrustes_gradient_and_qr_match_reference():
    z = torch.stack(_weights(4))
    center = z.mean(dim=0)
    generator = torch.Generator().manual_seed(42)
    p = torch.linalg.qr(torch.randn(4, 12, 3, generator=generator)).Q
    eye = torch.eye(3)
    profile = batched._Profile(z.device, "minimal")
    r, aligned, losses = batched._procrustes(z, center, p, eye, profile, "gesvd")
    for i in range(len(z)):
        expected_r, expected_aligned, expected_loss = _procrustes(
            z[i], center, p[i], eye, {"procrustes_seconds": 0., "procrustes_calls": 0}, "gesvd")
        torch.testing.assert_close(aligned[i], expected_aligned, atol=5e-6, rtol=5e-6)
        assert losses[i].item() == pytest.approx(expected_loss, rel=1e-6)
        torch.testing.assert_close(r[i].T @ r[i], eye, atol=3e-6, rtol=0)
    error = aligned - center
    tangent = batched.support_gradient(z, p, r - eye, error)
    expected = torch.stack([sequential_gradient(zi, pi, ri - eye, ei)
                            for zi, pi, ri, ei in zip(z, p, r, error, strict=True)])
    torch.testing.assert_close(tangent, expected, atol=2e-5, rtol=2e-6)
    q = batched._qf(p - .1 * tangent, profile)
    torch.testing.assert_close(q.mT @ q, eye.expand(4, -1, -1), atol=3e-6, rtol=0)
    assert profile.counts["procrustes_calls"] == 1


@pytest.mark.parametrize("rank", [1, 3, 4, 12])
def test_batched_solver_matches_sequential_by_objective_projection_and_reconstruction(rank):
    weights = _weights()
    settings = DirectGPASettings(outer_iters=4, inner_iters=3, expert_chunk_size=4)
    sequential = fit_direct_gpa(weights, rank, device="cpu", settings=settings)
    result = batched.fit_direct_gpa_batched(weights, rank, device="cpu", settings=settings)
    masked = batched.fit_direct_gpa_batched(weights, rank, device="cpu",
        settings=replace(settings, expert_chunk_size=3),
        options=batched.BatchedGPAOptions(memory_mode="staged", line_search_mode="masked"))
    assert result.rotations[0] is None
    assert result.profile["batch_size_used"] == 4
    assert result.profile["accepted_p_updates"] == sequential.profile["accepted_p_updates"]
    assert result.profile["objective_after"] == pytest.approx(sequential.profile["objective_after"], abs=2e-6)
    objectives = [row["objective"] for row in result.history]
    assert objectives == sorted(objectives, reverse=True)
    eye = torch.eye(12)
    x = torch.randn(3, 12)
    for weight, pair, expected, other in zip(
            weights, result.rotations, sequential.rotations, masked.rotations, strict=True):
        if expected is not None:
            torch.testing.assert_close(pair["p"] @ pair["p"].T,
                                       expected["p"] @ expected["p"].T, atol=2e-5, rtol=0)
        q = apply_rotation(eye, pair)
        torch.testing.assert_close(q.T @ q, eye, atol=3e-6, rtol=0)
        assert torch.linalg.matrix_rank(q - eye, atol=4e-6) <= rank
        aligned = apply_rotation(weight, pair)
        torch.testing.assert_close(aligned, apply_rotation(weight, expected), atol=2e-5, rtol=0)
        torch.testing.assert_close(aligned, apply_rotation(weight, other), atol=2e-5, rtol=0)
        torch.testing.assert_close(aligned @ aligned.T, weight @ weight.T, atol=4e-5, rtol=0)
        torch.testing.assert_close(apply_rotation(aligned, pair, transpose=True), weight, atol=8e-6, rtol=0)
        torch.testing.assert_close(F.linear(apply_rotation(x, pair), aligned), F.linear(x, weight),
                                   atol=3e-5, rtol=0)


@pytest.mark.parametrize("mode", ["compact", "masked"])
def test_backtracking_tracks_independent_steps_and_already_converged_experts(monkeypatch, mode):
    z = torch.arange(4.).reshape(4, 1, 1).expand(-1, 1, 3)
    p = torch.zeros(4, 3, 1)
    r = torch.ones(4, 1, 1)
    loss = torch.zeros(4, dtype=torch.float64)
    tangent = torch.ones_like(p)
    trials = [[] for _ in range(4)]

    def check(z, center, p, identity, profile, driver):
        objective = []
        for expert, step in zip(z[:, 0, 0].tolist(), p[:, 0, 0].tolist(), strict=True):
            i = int(expert)
            trials[i].append(step)
            objective.append(-1. if i == 0 or i == 1 and len(trials[i]) == 3 else 1.)
        factors = torch.ones(len(z), 1, 1)
        return factors, z, torch.tensor(objective, dtype=torch.float64)

    monkeypatch.setattr(batched, "_qf", lambda x, profile: x)
    monkeypatch.setattr(batched, "_procrustes", check)
    result = batched._backtrack(z, z[0], p, r, z.clone(), loss, tangent,
        torch.tensor([True, True, True, False]), torch.eye(1),
        DirectGPASettings(line_search_steps=3), batched._Profile(z.device, "minimal"), "gesvd", mode)
    chosen_p, _, _, final_loss, accepted, rejected = result
    assert accepted.tolist() == [True, True, False, False]
    assert rejected.tolist() == [0, 2, 3, 0]
    assert final_loss.tolist() == [-1., -1., 0., 0.]
    assert chosen_p[:, 0, 0].tolist() == pytest.approx([-.1, -.025, 0., 0.])
    assert trials[1] == pytest.approx([-.1, -.05, -.025])
    if mode == "compact":
        assert len(trials[0]) == 1 and not trials[3]


def test_bad_global_step_rolls_back_entire_batches(monkeypatch):
    def reject(z, center, p, r, eye, settings, profile, driver, mode):
        count = torch.ones(len(z), dtype=torch.long, device=z.device)
        fake_loss = torch.full_like(count, 1e6, dtype=torch.float64)
        return p, -r, z, fake_loss, count, count

    monkeypatch.setattr(batched, "_expert_update", reject)
    result = batched.fit_direct_gpa_batched(_weights(), 2, device="cpu")
    assert result.rotations == [None] * 7
    assert result.profile["objective_before"] == result.profile["objective_after"]
    assert result.profile["stop_reason"] == "objective_increase"
    assert result.profile["accepted_p_updates"] == 0
    assert result.profile["rolled_back_p_updates"] == 12
    assert [r["accepted"] for r in result.history] == [True, False, False]


def test_an_exhausted_expert_stays_inactive_in_later_inner_steps(monkeypatch):
    z = torch.stack(_weights(3, 4, 4))
    p = torch.eye(4)[:, :2].expand(len(z), -1, -1)
    identity = torch.eye(2)
    r = identity.expand(len(z), -1, -1)
    seen = []

    def backtrack(z, center, p, r, aligned, loss, tangent, active, *args):
        seen.append(active.tolist())
        still_active = torch.tensor([False, len(seen) < 3, len(seen) < 2])
        return p, r, aligned, loss, still_active, (active & ~still_active).long()

    monkeypatch.setattr(batched, "support_gradient", lambda *args: torch.ones_like(p))
    monkeypatch.setattr(batched, "_backtrack", backtrack)
    _, _, _, _, accepted, rejected = batched._expert_update(
        z, z[0], p, r, identity, DirectGPASettings(inner_iters=5),
        batched._Profile(z.device, "minimal"), "gesvd", "compact")
    assert seen == [[True, True, True], [False, True, True], [False, True, False]]
    assert accepted.tolist() == [0, 2, 1] and rejected.tolist() == [1, 1, 1]


def test_batched_reflection_and_zero_skew_fallback():
    eye = torch.eye(64)
    reflected = eye.clone()
    reflected[:, 31].neg_()
    zeros = torch.zeros_like(eye)
    reflection = batched.fit_direct_gpa_batched([eye, reflected, eye], 1, device="cpu")
    assert reflection.rotations[0] is None
    torch.testing.assert_close(apply_rotation(reflected, reflection.rotations[1]), eye, atol=4e-6, rtol=0)
    assert reflection.experts[1]["initialization_fallback"] == "symmetric_ritz"
    degenerate = batched.fit_direct_gpa_batched([zeros, zeros, zeros], 2, device="cpu")
    assert degenerate.rotations == [None] * 3
    assert degenerate.profile["objective_after"] == 0.


def test_budget_prefers_requested_parallelism_and_oom_restarts(monkeypatch):
    shape, rank, n = (64, 128), 16, 20
    staged_budget = batched._workspace_bytes(shape, rank, n, 8, "staged")
    assert batched._find_plan(shape, rank, n, 8, "auto", staged_budget) == ("staged", 8)
    assert batched._find_plan(shape, rank, n, 8, "resident", staged_budget)[1] < 8
    with pytest.raises(MemoryError):
        batched._find_plan(shape, rank, n, 8, "resident", 1)

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (16 * 2**30, 16 * 2**30))
    for name in ("memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda _: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", Mock())
    tries = []

    def fake_fit(weights, rank, device, settings, driver, options, mode, batch):
        tries.append((str(device), batch, settings.seed))
        if batch > 2:
            raise torch.cuda.OutOfMemoryError("out of memory")
        return DirectGPAResult([], [], {"peak_gpu_allocated_bytes": 10, "peak_gpu_reserved_bytes": 20}, [])

    monkeypatch.setattr(batched, "_fit", fake_fit)
    settings = DirectGPASettings(expert_chunk_size=8)
    result = batched.fit_direct_gpa_batched(_weights(9), 2, device="cuda", settings=settings)
    assert tries == [("cuda:0", 8, 42), ("cuda:0", 4, 42), ("cuda:0", 2, 42)]
    assert result.profile["oom_retry_count"] == 2
    assert result.profile["batch_size_used"] == 2
    assert torch.cuda.empty_cache.call_count == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_nonfinite_driver_fallback(monkeypatch):
    native = batched._svd
    calls = []

    def bad_once(x, driver):
        calls.append((len(x), driver))
        parts = native(x, "gesvd")
        if len(calls) == 1:
            parts[1][0, 0] = torch.nan
        return parts

    monkeypatch.setattr(batched, "_svd", bad_once)
    profile = batched._Profile(torch.device("cuda"), "minimal")
    matrix = torch.randn(2, 8, 8, device="cuda")
    u, s, vh = batched._safe_svd(matrix, "gesvdj", profile)
    assert calls == [(2, "gesvdj"), (1, "gesvd")]
    assert profile.counts["svd_fallback_count"] == 1
    torch.testing.assert_close((u * s.unsqueeze(-2)) @ vh, matrix, atol=4e-6, rtol=2e-6)
