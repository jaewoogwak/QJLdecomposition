"""Small, model-free contracts for activation-aware QJL bundling."""

import copy
import csv
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from rescode.qjl.activation_bundle_model import (
    FORMAT, _input_item_to_device, _random_ties, activation_loss, checkpoint_sizes, compress_layer, install_layer,
    load_checkpoint, make_groups, refine_group, regularized_roots,
    svd_factors, unscaled_base, validate_groups, vote,
)
from rescode.qjl.base_bundle_analysis import optimized_scale
from rescode.qjl.codebook_model import bank_for
from rescode.qjl.core import pack_signs, unpack_signs
from rescode.qjl.activation_alignment import rotate_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/QJL"))
import run_activation_bundle as runner
from benchmark_activation_bundle import refine_reference


class TinyExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(8, 6, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(8, 6, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(6, 8, bias=False, dtype=torch.bfloat16)


class TinyModel(nn.Module):
    def __init__(self, n_experts=6):
        super().__init__()
        self.model = nn.Module()
        layer = nn.Module()
        block = nn.Module()
        block.gate = nn.Linear(8, n_experts, bias=False, dtype=torch.bfloat16)
        block.shared_expert = nn.Linear(8, 8, bias=False, dtype=torch.bfloat16)
        block.shared_expert_gate = nn.Linear(8, 1, bias=False, dtype=torch.bfloat16)
        block.experts = nn.ModuleList(TinyExpert() for _ in range(n_experts))
        block.top_k = 2
        block.norm_topk_prob = False
        layer.mlp = block
        self.model.layers = nn.ModuleList([layer])


def config(cases=("A", "B", "C", "D", "E")):
    return {"format": FORMAT, "layers": [0], "qjl_d_factor": 2., "rank": 3,
            "group_size": 2, "pairing": "similarity", "projection_seed": 7,
            "pairing_seed": 11, "bundle_seed": 13, "ridge": 1e-4,
            "svd_method": "exact", "refine_sweeps": 1, "refine_block": 4,
            "conflict_only": True, "row_chunk": 3, "cases": list(cases)}


def calibration(n_experts=6):
    torch.manual_seed(123)
    experts = {}
    for i in range(n_experts):
        experts[i] = {}
        gate = torch.randn(8, 8)
        down = torch.randn(6, 6)
        experts[i]["gate"] = {"covariance": gate.T @ gate / 8 + torch.eye(8), "count": 9}
        experts[i]["up"] = experts[i]["gate"]
        experts[i]["down"] = {"covariance": down.T @ down / 6 + torch.eye(6), "count": 9}
    return {"experts": experts}


def test_groups_and_votes():
    signs = [torch.tensor([[True, False, True, False]]),
             torch.tensor([[True, True, False, False]])]
    assert vote(signs, 5)[0, [0, 3]].tolist() == [True, False]
    assert torch.equal(vote(signs, 5), vote(signs, 5))
    assert not torch.equal(vote(signs, 5, [torch.ones(1, 4), torch.full((1, 4), 3.)]),
                           signs[0])
    packed = {i: pack_signs(torch.rand(4, 8) > .5) for i in range(12)}
    for k in (2, 3, 4, 6):
        groups = make_groups(packed, 8, k, "similarity", 17)
        validate_groups(groups, 12, k)
        assert groups == make_groups(packed, 8, k, "similarity", 17)
        assert len(groups) == 12 // k
        assert len(make_groups(packed, 8, k, "random", 17)) == 12 // k
    with pytest.raises(ValueError):
        validate_groups([[0, 1], [1, 2], [3, 4]], 6, 2)


def test_weighted_vote_and_ties_exact():
    signs = [torch.tensor([[True, False, False]]),
             torch.tensor([[False, True, False]])]
    weights = [torch.tensor([[5., 1., 2.]]), torch.tensor([[1., 5., 2.]])]
    result = vote(signs, 99, weights)
    assert result[0, :2].tolist() == [True, True]
    assert result[0, 2].item() is False
    tied = vote(signs, 99, [torch.ones(1, 3), torch.ones(1, 3)])
    assert torch.equal(tied, vote(signs, 99, [torch.ones(1, 3), torch.ones(1, 3)]))


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_chunked_vote_matches_full_fp32_vote(device):
    torch.manual_seed(163)
    signs = [torch.randint(0, 2, (11, 37), device=device, dtype=torch.bool)
             for _ in range(4)]
    scales = [torch.rand(11, device=device) for _ in signs]
    energy = [torch.rand(37, device=device) for _ in signs]
    weights = [scale[:, None].square() * projected[None, :]
               for scale, projected in zip(scales, energy)]

    def full_vote(added_weights):
        values = torch.stack(signs).float().mul(2).sub(1)
        scores = (values.sum(0) if added_weights is None else
                  (values * torch.stack(added_weights)).sum(0))
        return torch.where(scores > 0, torch.ones_like(scores, dtype=torch.bool),
                           torch.where(scores < 0, torch.zeros_like(scores, dtype=torch.bool),
                                       _random_ties(scores.shape, 17, scores.device)))

    assert torch.equal(vote(signs, 17, row_chunk=3), full_vote(None))
    assert torch.equal(vote(signs, 17, weights, row_chunk=3), full_vote(weights))
    assert torch.equal(vote(signs, 17, row_chunk=3,
                            weight_factors=(scales, energy)), full_vote(weights))
    tied = [torch.ones_like(weight) for weight in weights]
    assert torch.equal(vote(signs, 17, tied, row_chunk=3), full_vote(tied))


def test_gate_up_workspace_roundtrip_on_cpu():
    item = {"covariance": torch.randn(8, 8), "cg": torch.randn(8, 16),
            "projected_energy": torch.randn(16),
            "roots": (torch.randn(8, 8), torch.randn(8, 8))}
    cached = _input_item_to_device(item, "cpu")
    assert all(value.device.type == "cpu" for value in cached.values()
               if isinstance(value, torch.Tensor))
    assert all(root.device.type == "cpu" for root in cached["roots"])
    loaded = _input_item_to_device(cached, "cuda" if torch.cuda.is_available() else "cpu")
    for key in ("covariance", "cg", "projected_energy"):
        assert torch.equal(item[key], loaded[key].cpu())
    assert all(torch.equal(a, b.cpu()) for a, b in zip(item["roots"], loaded["roots"]))


def test_covariance_loss_matches_direct_outputs_and_scale_is_optimal():
    torch.manual_seed(91)
    x = torch.randn(50, 8)
    c = x.T @ x / len(x)
    w = torch.randn(6, 8)
    b = torch.randn(6, 8)
    a = optimized_scale(w, b, c)
    approximate = a[:, None] * b
    direct = float((x @ (w - approximate).T).square().sum() /
                   (x @ w.T).square().sum())
    assert activation_loss(w, approximate, c) == pytest.approx(direct, abs=1e-5)
    assert activation_loss(w, approximate, c) <= activation_loss(w, b, c) + 1e-5
    assert activation_loss(w, approximate, c) <= activation_loss(w, torch.zeros_like(b), c) + 1e-5


def test_analytical_bit_delta_matches_bruteforce():
    torch.manual_seed(44)
    w = torch.randn(3, 5)
    g = torch.randn(5, 8).half()
    c = torch.randn(5, 5)
    c = c.T @ c + torch.eye(5)
    scale = torch.rand(3)
    h = torch.rand(3, 8) > .5
    old = scale[:, None] * unscaled_base(h, g)
    row, bit = 1, 2
    e = w - old
    alpha = math.sqrt(math.pi / 2) / g.shape[1]
    sign = 1 if h[row, bit] else -1
    expected = (4 * alpha * scale[row] * sign * (e[row] @ c @ g[:, bit].float()) +
                4 * alpha**2 * scale[row]**2 * (g[:, bit].float() @ c @ g[:, bit].float()))
    changed = h.clone()
    changed[row, bit] = ~changed[row, bit]
    new = scale[:, None] * unscaled_base(changed, g)
    brute = ((w - new) @ c * (w - new)).sum() - ((w - old) @ c * (w - old)).sum()
    assert float(expected) == pytest.approx(float(brute), abs=1e-4)


def test_covariance_svd_and_refinement():
    torch.manual_seed(3)
    c = torch.randn(8, 8)
    c = c.T @ c + torch.eye(8)
    root, inverse = regularized_roots(c, 1e-4)
    assert torch.allclose(root @ inverse, torch.eye(8), atol=1e-4)
    residual = torch.randn(6, 8)
    u, v, singular, energy = svd_factors(residual, 3, c)
    assert u.dtype == v.dtype == torch.bfloat16
    expected = torch.linalg.svdvals(residual @ root)
    assert torch.allclose(singular, expected, atol=1e-4)
    assert energy == pytest.approx(float(expected[:3].square().sum() / expected.square().sum()), abs=1e-5)
    random_u, random_v, _, _ = svd_factors(residual, 3, c, method="randomized")
    assert random_u.shape == (6, 3) and random_v.shape == (3, 8)
    zero_u, zero_v, _, zero_energy = svd_factors(residual, 0, c)
    assert zero_u.shape == (6, 0) and zero_v.shape == (0, 8) and zero_energy == 0
    g = torch.randn(8, 16).half()
    weights = [torch.randn(6, 8), torch.randn(6, 8)]
    cov = [c, c]
    scales = [torch.ones(6), torch.ones(6)]
    factors = [(torch.zeros(6, 0), torch.zeros(0, 8))] * 2
    signs = torch.rand(6, 16) > .5
    refined, stats = refine_group(signs, weights, cov, scales, factors, g,
                                  sweeps=2, block_size=4, row_chunk=3,
                                  conflict_only=False)
    assert stats["loss_after"] <= stats["loss_before"] + 1e-6
    assert refined.shape == signs.shape


def test_randomized_svd_is_seeded_and_uses_full_energy():
    torch.manual_seed(52)
    residual = torch.randn(48, 64)
    residual += torch.randn(48, 4) @ torch.randn(4, 64)
    covariance = torch.randn(64, 64)
    covariance = covariance.T @ covariance / 64 + torch.eye(64)
    roots = regularized_roots(covariance, 1e-4)
    exact_u, exact_v, _, exact_energy = svd_factors(residual, 8, covariance,
                                                     roots=roots, method="exact")
    random_a = svd_factors(residual, 8, covariance, roots=roots, method="randomized",
                           oversample=8, niter=2, seed=113)
    random_b = svd_factors(residual, 8, covariance, roots=roots, method="randomized",
                           oversample=8, niter=2, seed=113)
    assert torch.equal(random_a[0], random_b[0])
    assert torch.equal(random_a[1], random_b[1])
    assert 0 < random_a[3] <= exact_energy + 1e-4 <= 1.0001
    assert random_a[2].numel() <= 16 < min(residual.shape)
    target = residual @ roots[0]
    exact_error = ((residual - exact_u.float() @ exact_v.float()) @ roots[0]).norm() / target.norm()
    random_error = ((residual - random_a[0].float() @ random_a[1].float()) @ roots[0]).norm() / target.norm()
    assert random_error <= exact_error + .03


def test_conflict_only_preserves_unanimous_bits():
    torch.manual_seed(99)
    w = torch.randn(4, 5)
    g = torch.randn(5, 8).half()
    signs = torch.rand(4, 8) > .5
    factors = [(torch.zeros(4, 0), torch.zeros(0, 5))] * 2
    refined, stats = refine_group(signs, [w, w], [torch.eye(5)] * 2,
                                  [torch.ones(4)] * 2, factors, g,
                                  block_size=4, row_chunk=2, conflict_only=True)
    assert torch.equal(refined, signs)
    assert stats["accepted_flips"] == 0


def test_optimized_refinement_matches_reference_blocks():
    torch.manual_seed(92)
    rows, cols, d = 9, 8, 16
    g = torch.randn(cols, d).half()
    weights = [torch.randn(rows, cols) for _ in range(2)]
    covariances = []
    for _ in range(2):
        matrix = torch.randn(cols, cols)
        covariances.append(matrix.T @ matrix / cols + torch.eye(cols))
    scales = [torch.rand(rows) for _ in range(2)]
    factors = [(torch.zeros(rows, 0), torch.zeros(0, cols)) for _ in range(2)]
    signs = torch.rand(rows, d) > .5
    for block_size in (4, 16, 64, 128):
        options = {"sweeps": 2, "block_size": block_size,
                   "row_chunk": 0, "conflict_only": False}
        old, old_stats = refine_reference(signs, weights, covariances, scales,
                                          factors, g, **options)
        new, new_stats = refine_group(signs, weights, covariances, scales,
                                      factors, g, **options)
        assert torch.equal(new, old)
        assert new_stats["accepted_flips"] == old_stats["accepted_flips"]
        assert new_stats["loss_after"] <= new_stats["loss_before"] + 1e-6


def test_multi_rank_reuses_group_map_and_base():
    torch.manual_seed(17)
    cfg = config()
    cfg["ranks"] = [0, 2, 3]
    bases, factors, refined, rows, _ = compress_layer(TinyModel().model.layers[0].mlp,
                                                        0, calibration(), cfg, {})
    assert set(refined) == {0, 2, 3}
    for key in ("gate", "up", "down"):
        group_map = bases["A"]["projections"][key]["groups"]
        assert bases["B"]["projections"][key]["groups"] == group_map
        assert all(refined[rank]["projections"][key]["groups"] == group_map
                   for rank in cfg["ranks"])
        assert len(bases["A"]["projections"][key]["sketches"]) == 3
        assert len(bases["B"]["projections"][key]["sketches"]) == 3
        assert factors["C"]["projections"][key][0]["u"].shape[1] == 3
        assert factors["E"][0]["projections"][key][0]["u"].shape[1] == 0
    assert len(rows) == 6 * 3 * (2 + 3 * 3)
    zero_model = TinyModel()
    install_layer(zero_model.model.layers[0].mlp, refined[0], factors["E"][0],
                  cfg, {}, "reference")
    assert torch.isfinite(zero_model.model.layers[0].mlp(torch.randn(2, 8).bfloat16())[0]).all()


def test_rank_zero_base_only_matches_previous_path_and_skips_residual_work(monkeypatch, tmp_path):
    import rescode.qjl.activation_bundle_model as bundle

    torch.manual_seed(29)
    model = TinyModel()
    options = config(("E",))
    options.update(rank=0, ranks=[0], refine_sweeps=0, alignment=True,
                   alignment_block_size=8, offline_gpa=False,
                   diagnostics="minimal", spectrum_analysis="none")
    cal = calibration()
    previous_options = dict(options, spectrum_analysis="sampled", spectrum_layers=[])
    _, old_factors, old_refined, old_records, _ = compress_layer(
        model.model.layers[0].mlp, 0, cal, previous_options, {}, cal)

    scale_calls = []
    original_scale = bundle.optimized_scale
    with monkeypatch.context() as patch:
        for name in ("regularized_roots", "svd_factors", "refine_group",
                     "refinement_geometry"):
            patch.setattr(bundle, name, lambda *_a, **_kw: pytest.fail(
                "rank-zero base-only path entered residual work"))
        def counted_scale(*args):
            scale_calls.append(1)
            return original_scale(*args)
        patch.setattr(bundle, "optimized_scale", counted_scale)
        _, factors, refined, records, _ = compress_layer(
            model.model.layers[0].mlp, 0, cal, options, {}, cal)
    assert len(scale_calls) == 6 * 3  # one activation-aware scale per expert/projection

    for key in ("gate", "up", "down"):
        actual, expected = (refined[0]["projections"][key],
                            old_refined[0]["projections"][key])
        assert actual["groups"] == expected["groups"]
        assert actual["group_id"] == expected["group_id"]
        for group in actual["sketches"]:
            torch.testing.assert_close(actual["sketches"][group], expected["sketches"][group])
        for expert in actual["scales"]:
            torch.testing.assert_close(actual["scales"][expert], expected["scales"][expert],
                                       atol=1e-5, rtol=1e-5)
        for expert in actual["rotations"]:
            torch.testing.assert_close(actual["rotations"][expert], expected["rotations"][expert])
        cols = actual["shape"][1]
        projection = bank_for({}, cols, options["qjl_d_factor"],
                              options["projection_seed"]).get(cols, torch.device("cpu"))
        for expert in actual["scales"]:
            def effective(part):
                bits = unpack_signs(part["sketches"][part["group_id"][expert]],
                                    part["d"])
                aligned = (part["scales"][expert][:, None] *
                           unscaled_base(bits, projection, qjl_correction=False))
                return rotate_rows(aligned, part["rotations"].get(expert), inverse=True)
            torch.testing.assert_close(effective(actual), effective(expected),
                                       atol=1e-5, rtol=1e-5)
        assert all(pair["u"].numel() == pair["v"].numel() == 0
                   for pair in factors["E"][0]["projections"][key].values())
        assert all(pair["u"].numel() == pair["v"].numel() == 0
                   for pair in old_factors["E"][0]["projections"][key].values())
    for actual, expected in zip(records, old_records):
        assert {"matrix_cosine_before", "matrix_cosine_after", "row_cosine_before",
                "row_cosine_after", "pairwise_bit_agreement_before",
                "pairwise_bit_agreement_after", "bit_preservation",
                "base_activation_loss", "calibration_relative_l2_error_original",
                "heldout_relative_l2_error_original", "group_compression_seconds"} <= actual.keys()
        for metric in ("base_activation_loss", "activation_loss", "heldout_activation_loss",
                       "weight_relative_error", "calibration_relative_l2_error_original",
                       "heldout_relative_l2_error_original"):
            assert actual[metric] == pytest.approx(expected[metric], abs=2e-4)
        assert actual["spectrum_source_energy"] is None

    def installed(base_state, factor_state):
        copy_model = copy.deepcopy(model)
        block = copy_model.model.layers[0].mlp
        install_layer(block, base_state, factor_state, options, {}, "reference")
        assert all(len(expert.corrections) == 0 for expert in block._compact_experts)
        return block

    old_block = installed(old_refined[0], old_factors["E"][0])
    new_block = installed(refined[0], factors["E"][0])
    x = torch.randn(5, 8).bfloat16()
    torch.testing.assert_close(new_block(x)[0], old_block(x)[0])

    root = tmp_path / "checkpoint"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps(options))
    torch.save(refined[0], root / "base_E_r0_layer_0.pt")
    torch.save(factors["E"][0], root / "factor_E_r0_layer_0.pt")
    reloaded = copy.deepcopy(model)
    load_checkpoint(reloaded, root, "E", "reference", 0)
    assert all(len(expert.corrections) == 0 for expert in
               reloaded.model.layers[0].mlp._compact_experts)
    torch.testing.assert_close(reloaded.model.layers[0].mlp(x)[0], new_block(x)[0])
    sizes = checkpoint_sizes(root, options, "E", 0)
    assert sizes["lowrank_residual_bytes"] == 0
    assert sizes["alignment_bytes"] > 0 and sizes["effective_bpw"] > 0
    runner.save_csv(root / "per_expert_layer_0.csv", records)
    report_dir = tmp_path / "report"
    report_args = runner.arguments([
        "--mode", "report", "--output-dir", str(report_dir),
        "--checkpoint-dir", str(root), "--cache-dir", str(tmp_path / "cache"),
        "--layers", "0", "--cases", "E", "--rank", "0",
        "--alignment", "True", "--alignment-block-size", "8"])
    runner.report(report_args)
    summary = json.loads((report_dir / "analysis_summary.json").read_text())
    assert summary[0]["mean_base_activation_loss"] >= 0
    assert "no residual correction" in (report_dir / "REPORT.md").read_text()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires CUDA")
def test_rank_zero_reference_triton_forward_parity():
    torch.manual_seed(83)
    source = TinyModel()
    options = config(("E",))
    options.update(rank=0, ranks=[0], refine_sweeps=0, alignment=True,
                   alignment_block_size=8, offline_gpa=False,
                   diagnostics="minimal", spectrum_analysis="none")
    _, factors, refined, _, _ = compress_layer(source.model.layers[0].mlp,
                                                0, calibration(), options, {})
    reference = copy.deepcopy(source).cuda()
    accelerated = copy.deepcopy(source).cuda()
    install_layer(reference.model.layers[0].mlp, refined[0], factors["E"][0],
                  options, {}, "reference")
    install_layer(accelerated.model.layers[0].mlp, refined[0], factors["E"][0],
                  options, {}, "triton")
    assert all(len(expert.corrections) == 0 for expert in
               accelerated.model.layers[0].mlp._compact_experts)
    x = torch.randn(9, 8, device="cuda", dtype=torch.bfloat16)
    expected = reference.model.layers[0].mlp(x)[0]
    actual = accelerated.model.layers[0].mlp(x)[0]
    torch.testing.assert_close(actual.float(), expected.float(), atol=.08, rtol=.08)


def test_rank_zero_gpa_cache_and_resume(tmp_path, monkeypatch):
    output = tmp_path / "result"
    cache = tmp_path / "calibration"
    cache.mkdir()
    cal = calibration()
    torch.save(cal, cache / "calibration_layer_0.pt")
    torch.save(cal, cache / "heldout_layer_0.pt")
    calibration_jsonl = tmp_path / "calibration.jsonl"
    heldout_jsonl = tmp_path / "heldout.jsonl"
    calibration_jsonl.write_text('{"text":"calibration"}\n')
    heldout_jsonl.write_text('{"text":"heldout"}\n')
    common = ["--model-path", str(tmp_path / "model"),
              "--output-dir", str(output), "--cache-dir", str(cache),
              "--gpa-cache-dir", str(tmp_path / "gpa"),
              "--calibration-jsonl", str(calibration_jsonl),
              "--heldout-jsonl", str(heldout_jsonl),
              "--layers", "0", "--group-size", "2", "--cases", "E",
              "--rank", "0", "--refine-sweeps", "0", "--alignment", "True",
              "--alignment-block-size", "8", "--diagnostics", "minimal",
              "--backend", "reference"]
    args = runner.arguments(["--mode", "compress", *common])
    runner.atomic_json(cache / "calibration_manifest.json", runner._cache_source(args, [0]))
    torch.manual_seed(97)
    runner.compress(args, TinyModel(), [0])
    assert len(list((tmp_path / "gpa").glob("*.pt"))) == 9
    assert (args.checkpoint_dir / "factor_E_r0_layer_0.pt").is_file()
    assert checkpoint_sizes(args.checkpoint_dir, json.loads(
        (args.checkpoint_dir / "manifest.json").read_text()), "E", 0)[
            "lowrank_residual_bytes"] == 0
    resumed = runner.arguments(["--mode", "compress", *common, "--resume"])
    monkeypatch.setattr(runner, "compress_layer", lambda *_a, **_kw:
                        pytest.fail("resume recompressed an existing rank-zero layer"))
    runner.compress(resumed, TinyModel(), [0])


def test_all_group_sizes_store_one_sketch_per_group():
    for k in (2, 3, 4, 6):
        torch.manual_seed(27)
        cfg = config(("A", "B"))
        cfg["group_size"] = k
        progress = []
        bases, _, _, _, _ = compress_layer(TinyModel(12).model.layers[0].mlp,
                                           0, calibration(12), cfg, {},
                                           progress=lambda *event: progress.append(event))
        assert len(progress) == 3 * (1 + 12 // k)
        assert sum(group_id >= 0 for _, _, group_id, _ in progress) == 3 * 12 // k
        for case in ("A", "B"):
            for part in bases[case]["projections"].values():
                assert len(part["groups"]) == len(part["sketches"]) == 12 // k


def test_gate_up_covariance_geometry_is_reused(monkeypatch):
    import rescode.qjl.activation_bundle_model as optimized
    original = optimized.regularized_roots
    calls = []
    def counted(covariance, ridge):
        calls.append(covariance.shape)
        return original(covariance, ridge)
    monkeypatch.setattr(optimized, "regularized_roots", counted)
    cfg = config(("A", "B", "D"))
    compress_layer(TinyModel().model.layers[0].mlp, 0, calibration(), cfg, {})
    # Six gate/up covariances are shared; the six Down covariances differ.
    assert len(calls) == 12
    assert calls.count(torch.Size([8, 8])) == 6
    assert calls.count(torch.Size([6, 6])) == 6


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_gate_up_workspace_is_offloaded_and_reloaded(monkeypatch, device):
    import rescode.qjl.activation_bundle_model as optimized
    original = optimized._input_item_to_device
    moves = []

    def tracked(item, device):
        moved = original(item, device)
        moves.append((str(device), moved["covariance"].device.type))
        return moved

    monkeypatch.setattr(optimized, "_input_item_to_device", tracked)
    cfg = config(("E",))
    compress_layer(TinyModel().to(device).model.layers[0].mlp, 0, calibration(), cfg, {})
    assert len(moves) == 12  # Six Gate writes and six Up reads.
    assert all(target == "cpu" for target, _ in moves[:6])
    assert all(torch.device(target).type == device for target, _ in moves[6:])


@pytest.fixture(scope="module")
def encoded():
    torch.manual_seed(19)
    model = TinyModel()
    base, factors, refined, records, spectra = compress_layer(model.model.layers[0].mlp,
                                                               0, calibration(), config(), {})
    return model, base, factors, refined, records, spectra


def test_compress_storage_and_reload(encoded, tmp_path):
    source, bases, factors, refined, records, spectra = encoded
    assert len(records) == 6 * 3 * 5
    assert len(spectra) == 6 * 3 * 3
    for case in ("A", "B"):
        for key, part in bases[case]["projections"].items():
            validate_groups(part["groups"], 6, 2)
            assert len(part["sketches"]) == 3
            assert len(part["scales"]) == 6
            assert all(t.dtype == torch.float32 for t in part["scales"].values())
    root = tmp_path / "checkpoint"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps(config()))
    for case in ("A", "B"):
        torch.save(bases[case], root / f"base_{case}_layer_0.pt")
    torch.save(refined[3], root / "base_E_r3_layer_0.pt")
    for case in ("C", "D", "E"):
        torch.save(factors[case][3] if case == "E" else factors[case],
                   root / f"factor_{case}_r3_layer_0.pt")
    for case in ("A", "B", "C", "D", "E"):
        model = copy.deepcopy(source)
        block = model.model.layers[0].mlp
        router, shared = block.gate, block.shared_expert
        load_checkpoint(model, root, case, "reference")
        assert block.gate is router and block.shared_expert is shared
        assert len(block._compact_experts) == 6
        first = block._compact_experts[0].bases["gate"].packed
        group = bases["A" if case == "A" else "B"]["projections"]["gate"]["group_id"][0]
        peer = bases["A" if case == "A" else "B"]["projections"]["gate"]["groups"][group][1]
        assert first.data_ptr() == block._compact_experts[peer].bases["gate"].packed.data_ptr()
        x = torch.randn(2, 8).bfloat16()
        assert torch.isfinite(block(x)[0]).all()
        size = checkpoint_sizes(root, config(), case)
        assert size["shared_sketch_bytes"] > 0
        assert size["effective_bpw"] > 0
    shared = checkpoint_sizes(root, config(), "A")["shared_sketch_bytes"]
    individual = 6 * sum(math.ceil(2 * n / 8) * rows for rows, n in ((6, 8), (6, 8), (8, 6)))
    assert shared == individual // 2


def test_case_b_common_base_and_scale(encoded):
    source, bases, factors, refined, _, _ = encoded
    for key, part in bases["B"]["projections"].items():
        for group_id, members in enumerate(part["groups"]):
            h = unpack_signs(part["sketches"][group_id], part["d"])
            bank = bank_for({}, part["shape"][1], 2., 7)
            g = bank.get(part["shape"][1], torch.device("cpu"))
            b = unscaled_base(h, g)
            for expert_id in members:
                original = getattr(source.model.layers[0].mlp.experts[expert_id], key + "_proj").weight.float()
                approximation = part["scales"][expert_id][:, None] * b
                residual = original - approximation
                assert torch.allclose(approximation + residual, original, atol=1e-6)
    for case in ("C", "D"):
        assert all(value["u"].dtype == torch.bfloat16 for part in
                   factors[case]["projections"].values() for value in part.values())
    assert all(value["u"].dtype == torch.bfloat16 for part in
               factors["E"][3]["projections"].values() for value in part.values())


def test_compress_reload_eval_report_smoke(tmp_path, monkeypatch):
    out = tmp_path / "result"
    cache = out / "cache"
    cache.mkdir(parents=True)
    cal = calibration()
    torch.save(cal, cache / "calibration_layer_0.pt")
    torch.save(cal, cache / "heldout_layer_0.pt")
    calibration_jsonl = tmp_path / "calibration.jsonl"
    heldout_jsonl = tmp_path / "heldout.jsonl"
    calibration_jsonl.write_text('{"text":"calibration"}\n')
    heldout_jsonl.write_text('{"text":"heldout"}\n')
    common = ["--model-path", str(tmp_path / "model"), "--output-dir", str(out),
              "--cache-dir", str(cache),
              "--calibration-jsonl", str(calibration_jsonl),
              "--heldout-jsonl", str(heldout_jsonl),
              "--layers", "0", "--group-size", "2", "--rank", "2",
              "--cases", "A,B,C,D,E", "--backend", "reference"]
    args = runner.arguments(["--mode", "compress", *common])
    runner.atomic_json(cache / "calibration_manifest.json", runner._cache_source(args, [0]))
    runner.compress(args, TinyModel(), [0])
    assert (out / "checkpoint" / "spectrum_layer_0.npz").exists()
    assert (out / "analysis_summary.json").exists()
    assert (out / "plots" / "cumulative_energy.png").exists()
    monkeypatch.setattr(runner, "evaluate_fewshot", lambda model, tokenizer, task, shots,
                        **kwargs: {"results": {}})
    monkeypatch.setattr(runner, "report_eval_summary", lambda *args, **kwargs:
                        {"avg": .5, "avg_norm": .4, "tasks": [("arc_easy", .5, .4)]})
    eval_args = runner.arguments(["--mode", "eval", "--case", "D", *common])
    runner.evaluate(eval_args, TinyModel(), None, [0])
    assert (out / "D" / "rank_2" / "eval_metrics.json").exists()
    assert (out / "summary.csv").exists()
    assert runner.completed_eval_matches(eval_args, "D", 2)
    changed = runner.arguments(["--mode", "eval", "--case", "D", *common,
                                "--task", "arc_challenge"])
    with pytest.raises(ValueError, match="saved evaluation settings differ"):
        runner.completed_eval_matches(changed, "D", 2)


def test_loco_dense_cayley_covariance_and_factor_reload(tmp_path):
    from rescode.qjl.activation_alignment import rotate_covariance, rotate_rows
    from rescode.qjl.activation_loco import LocoInputRotation
    from rescode.qjl.loco.loco_rotation import apply_loco, prepare_loco, serialize_loco

    generator = torch.Generator().manual_seed(19)
    u, v = (torch.randn(8, 2, generator=generator) * .13 for _ in range(2))
    factor = serialize_loco({"loco_u": u, "loco_v": v}, torch.bfloat16)
    path = tmp_path / "factor.pt"
    torch.save(factor, path)
    restored = torch.load(path, weights_only=True)
    u, v = (factor[k].float() for k in ("loco_u", "loco_v"))
    k = u @ v.T - v @ u.T
    eye = torch.eye(8)
    q = torch.linalg.solve(eye - k, eye + k)
    x = torch.randn(5, 8, generator=generator)
    covariance = x.T @ x
    runtime = prepare_loco(restored, x.device)
    torch.testing.assert_close(apply_loco(x, runtime), x @ q)
    torch.testing.assert_close(rotate_rows(x, restored, inverse=True), x @ q.T)
    torch.testing.assert_close(rotate_covariance(covariance, runtime), q.T @ covariance @ q)
    torch.testing.assert_close(q.T @ q, eye, atol=5e-7, rtol=5e-7)
    module = LocoInputRotation(restored)
    torch.testing.assert_close(module(x), x @ q)
    assert set(module.state_dict()) == {"u", "v"}


def test_case_e_loco_rank_zero_and_shared_cache_smoke(tmp_path, monkeypatch):
    from rescode.qjl import activation_loco as loco
    from rescode.qjl.activation_alignment import rotate_rows
    from rescode.qjl.activation_bundle_model import loco_rotation_path

    model = TinyModel()
    cache = tmp_path / "cache"
    cache.mkdir()
    cal = calibration()
    for split in ("calibration", "heldout"):
        torch.save(cal, cache / f"{split}_layer_0.pt")
        (tmp_path / f"{split}.jsonl").write_text(json.dumps({"text": split}) + "\n")
    common = ["--model-path", str(tmp_path / "model"), "--cache-dir", str(cache),
              "--calibration-jsonl", str(tmp_path / "calibration.jsonl"), "--heldout-jsonl", str(tmp_path / "heldout.jsonl"),
              "--layers", "0", "--group-size", "3", "--ranks", "0,2",
              "--cases", "E", "--backend", "reference", "--resume"]

    def arguments(name, *extra, mode="compress"):
        return runner.arguments(["--mode", mode, "--output-dir", str(tmp_path / name), *common, *extra])

    baseline = arguments("baseline")
    runner.atomic_json(cache / "calibration_manifest.json", runner._cache_source(baseline, [0]))
    probe = runner._loco_probe_path(baseline, 0)
    probe.parent.mkdir()
    torch.save(dict(layer=0, identity=runner._loco_probe_identity(baseline),
                    probes={0: torch.randn(4, 8).bfloat16()}), probe)
    calls = []
    original_fit = loco.fit_loco_gpa

    def fit(*args, **kwargs):
        calls.append(kwargs["expert_ids"])
        return original_fit(*args, **kwargs)

    monkeypatch.setattr(loco, "fit_loco_gpa", fit)
    zero = arguments("zero", "--alignment", "loco", "--rotation-rank", "0")
    for args in (baseline, zero):
        runner.compress(args, copy.deepcopy(model), [0])
    assert not calls
    assert not loco_rotation_path(zero.checkpoint_dir, 0).exists()
    manifests = [json.loads((a.checkpoint_dir / "manifest.json").read_text()) for a in (baseline, zero)]
    assert manifests[0] == manifests[1]
    for rank in (0, 2):
        names = (f"base_E_r{rank}_layer_0.pt", f"factor_E_r{rank}_layer_0.pt")
        for name in names:
            assert (baseline.checkpoint_dir / name).read_bytes() == (zero.checkpoint_dir / name).read_bytes()
        assert checkpoint_sizes(baseline.checkpoint_dir, manifests[0], "E", rank) == checkpoint_sizes(
            zero.checkpoint_dir, manifests[1], "E", rank)

    settings = ["--alignment", "loco", "--rotation-rank", "4", "--loco-outer-iters", "2", "--loco-inner-steps", "3"]
    aligned = arguments("aligned", *settings)
    singleton, _ = loco.fit_group([torch.ones(6, 8)], [9],
                                  {"loco": loco.identity(runner._loco_options(aligned), .94)}, 0, "gate")
    assert not singleton["rotations"] and not calls
    runner.compress(aligned, copy.deepcopy(model), [0])
    assert len(calls) == 6
    assert len(list(aligned.loco_cache_dir.glob("*.pt"))) == 6
    assert loco_rotation_path(aligned.checkpoint_dir, 0).is_file()
    frozen = loco_rotation_path(aligned.checkpoint_dir, 0).read_bytes()
    runner.compress(aligned, copy.deepcopy(model), [0])
    runner.compress(arguments("other_residual", *settings, "--ranks", "1,3"), copy.deepcopy(model), [0])
    assert len(calls) == 6 and loco_rotation_path(aligned.checkpoint_dir, 0).read_bytes() == frozen
    runner.compress(arguments("other_seed", *settings, "--loco-seed", "43"), copy.deepcopy(model), [0])
    assert len(calls) == 12

    manifest = json.loads((aligned.checkpoint_dir / "manifest.json").read_text())
    with (aligned.output_dir / "per_expert.csv").open(newline="") as handle:
        runner._report_loco_comparison(zero.output_dir, manifest, list(csv.DictReader(handle)), aligned.output_dir)
    assert "loco_residual_weight_ratio" in (aligned.output_dir / "loco_vs_identity.csv").read_text()
    rotation = torch.load(loco_rotation_path(aligned.checkpoint_dir, 0), weights_only=True)
    base = torch.load(aligned.checkpoint_dir / "base_E_r2_layer_0.pt", weights_only=True)
    factors = torch.load(aligned.checkpoint_dir / "factor_E_r2_layer_0.pt", weights_only=True)
    loaded = copy.deepcopy(model)
    block = loaded.model.layers[0].mlp
    router, shared, top_k = block.gate, block.shared_expert, block.top_k
    load_checkpoint(loaded, aligned.checkpoint_dir, "E", "reference", 2)
    assert block.gate is router and block.shared_expert is shared and block.top_k == top_k
    for key, part in base["projections"].items():
        rotations = rotation["projections"][key]["rotations"]
        assert "rotations" not in part
        assert rotation["projections"][key]["groups"] == part["groups"]
        assert set(rotations) == {i for group in part["groups"] for i in group[1:]}
        assert all(r["loco_u"].dtype is torch.bfloat16 for r in rotations.values())
    x = torch.randn(4, 8).bfloat16()
    buffers = {}
    expert = 0
    for key, part in base["projections"].items():
        linear = block._compact_experts[expert].bases[key]
        width = part["shape"][1]
        code = unpack_signs(part["sketches"][part["group_id"][expert]], part["d"])
        dense = part["scales"][expert][:, None] * unscaled_base(code, linear.bank.get(width, x.device),
                                                                 qjl_correction=False)
        uv = factors["projections"][key][expert]
        q = rotation["projections"][key]["rotations"].get(expert)
        buffers[key] = rotate_rows(dense + uv["u"].float() @ uv["v"].float(), q, inverse=True)
        sample = x if key != "down" else torch.randn(4, 6).bfloat16()
        torch.testing.assert_close(block._compact_experts[expert]._projection(key, sample).float(),
                                   sample.float() @ buffers[key].T, atol=.04, rtol=.04)
    expected = (torch.nn.functional.silu(x.float() @ buffers["gate"].T) *
                (x.float() @ buffers["up"].T)) @ buffers["down"].T
    torch.testing.assert_close(block._compact_experts[expert](x).float(), expected, atol=.03, rtol=.04)
    size = checkpoint_sizes(aligned.checkpoint_dir, manifest, "E", 2)
    expected_bytes = sum(value.numel() * value.element_size() for part in rotation["projections"].values()
                         for f in part["rotations"].values() for value in (f["loco_u"], f["loco_v"]))
    assert size["loco_rotation_factor_bytes"] == expected_bytes
    assert size["effective_bpw"] == 8 * size["actual_checkpoint_bytes"] / size["routed_weight_count"]
    assert "loco_base_heldout_ffn_relative_l2" in (aligned.output_dir / "per_expert.csv").read_text()
    eval_args = arguments("aligned", "--case", "E", "--rank", "2", mode="eval")
    assert eval_args.alignment == "loco" and eval_args.rotation_rank == 4 and eval_args.loco_inner_steps == 3
    with pytest.raises(ValueError, match="evaluation alignment flags"):
        runner.main(["--mode", "eval", "--case", "E", "--output-dir", str(aligned.output_dir),
                     "--loco-seed", "43"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton parity requires CUDA")
def test_reference_triton_parity(encoded):
    source, bases, factors, refined, _, _ = encoded
    reference = copy.deepcopy(source).cuda()
    accelerated = copy.deepcopy(source).cuda()
    install_layer(reference.model.layers[0].mlp, bases["B"], factors["D"],
                  config(), {}, "reference")
    install_layer(accelerated.model.layers[0].mlp, bases["B"], factors["D"],
                  config(), {}, "triton")
    x = torch.randn(9, 8, device="cuda", dtype=torch.bfloat16)
    expected = reference.model.layers[0].mlp(x)[0]
    actual = accelerated.model.layers[0].mlp(x)[0]
    assert torch.allclose(actual.float(), expected.float(), atol=.08, rtol=.08)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_loco_runtime_cache_tracks_factor_updates_and_reload(device, monkeypatch):
    from rescode.qjl import activation_loco as loco

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    original_prepare = loco.prepare_loco
    prepared = []

    def prepare(*args, **kwargs):
        prepared.append(1)
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(loco, "prepare_loco", prepare)
    stored = {key: (torch.randn(8, 2) * .2).bfloat16() for key in ("loco_u", "loco_v")}
    rotation = loco.LocoInputRotation(stored).to(device)
    x = torch.randn(4, 8, device=device)
    with torch.inference_mode():
        first = rotation(x)
        torch.testing.assert_close(rotation(x), first, rtol=0, atol=0)
    assert len(prepared) == 1 and len(rotation.runtime_tensors()) == 3
    # A runtime built during inference can also be used by autograd.
    rotation(x.clone().requires_grad_(True)).sum().backward()
    assert len(prepared) == 1
    state = {key: value.clone() for key, value in rotation.state_dict().items()}
    assert set(state) == {"u", "v"}
    rotation.u.zero_()
    assert not torch.equal(rotation(x), first)
    assert len(prepared) == 2
    rotation.load_state_dict(state)
    assert not rotation.runtime_tensors()
    torch.testing.assert_close(rotation(x), first, rtol=0, atol=0)
    rotation.float()
    assert not rotation.runtime_tensors()
    torch.testing.assert_close(rotation(x), first, rtol=0, atol=0)
    rotation(x.bfloat16())
    assert len(prepared) == 5
    if device == "cuda":
        rotation.cpu()
        assert not rotation.runtime_tensors()
        torch.testing.assert_close(rotation(x.cpu()), first.cpu(), atol=1e-6, rtol=1e-6)


def test_loco_spectrum_and_initial_svd_reuse(monkeypatch):
    from rescode.qjl import activation_bundle_model as bundle
    from rescode.qjl import activation_loco as loco

    block = TinyModel().model.layers[0].mlp
    cfg = {**config(("E",)), "rank": 3, "ranks": [0, 2, 3], "alignment": "loco",
           "loco": loco.identity({**loco.OPTIONS, "rotation_rank": 4, "outer_iters": 2, "inner_steps": 2}, .94),
           "spectrum_analysis": "sampled", "spectrum_layers": [0]}
    # A fixed code and scale ensure that each candidate has the same residual,
    # so only the initial exact factorization/spectrum should run.
    monkeypatch.setattr(bundle, "optimized_scale", lambda w, *_: w.new_ones(len(w)))
    counts = dict(fits=0, roots=0)
    original_fit, original_roots = loco.fit_loco_gpa, bundle.regularized_roots

    def fit(*args, **kwargs):
        counts["fits"] += 1
        return original_fit(*args, **kwargs)

    def roots(*args, **kwargs):
        counts["roots"] += 1
        return original_roots(*args, **kwargs)

    monkeypatch.setattr(loco, "fit_loco_gpa", fit)
    monkeypatch.setattr(bundle, "regularized_roots", roots)
    cfg["refine_sweeps"] = 0
    profile = {}
    _, _, _, rows, spectra = compress_layer(block, 0, calibration(), cfg, {}, profile=profile)
    assert counts["fits"] == 9 and 9 < counts["roots"] <= 18
    assert profile["initial_svd_calls"] == profile["ordinary_spectrum_svd_calls"] == 18
    assert profile["refined_svd_calls"] == profile["activation_spectrum_svd_calls"] == 0
    assert "gate_0_initial_ordinary" in spectra and "gate_0_E_r3_ordinary" in spectra
    assert any(key.startswith("loco_refined_activation_") for row in rows for key in row)

    for layer, mode in ((1, "sampled"), (0, "none")):
        stats = {}
        _, _, _, rows, spectra = compress_layer(block, layer, calibration(), {**cfg, "spectrum_analysis": mode},
                                                {}, profile=stats)
        assert not spectra
        assert stats["ordinary_spectrum_svd_calls"] == stats["activation_spectrum_svd_calls"] == 0
        assert not any(key.startswith("loco_initial_ordinary_") for row in rows for key in row)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_loco_layer_oom_retries_use_cuda_and_clean_group_state(monkeypatch, tmp_path):
    from rescode.qjl import activation_loco as loco

    block = TinyModel().model.layers[0].mlp
    args = runner.arguments(["--mode", "compress", "--alignment", "loco", "--cases", "E",
                             "--device", "cuda", "--output-dir", str(tmp_path), "--profile"])
    cfg = {**config(("E",)), "alignment": "loco", "diagnostics": "minimal",
           "loco": loco.identity({**loco.OPTIONS, "rotation_rank": 4, "outer_iters": 2, "inner_steps": 2}, .94)}
    cov, calls, history, banks = calibration(), [], {}, {}
    original = runner.compress_layer

    def attempt(*values, **kwargs):
        residence = kwargs["residency"]
        calls.append(residence.mode)
        assert residence.device.type == "cuda" and next(block.parameters()).device.type == "cpu"
        if len(calls) == 1:
            history["discarded"] = True
            banks["discarded"] = object()
            raise torch.cuda.OutOfMemoryError("injected CUDA out of memory")
        assert "discarded" not in history and "discarded" not in banks
        return original(*values, **kwargs)

    monkeypatch.setattr(runner, "compress_layer", attempt)
    with runner.tqdm(disable=True) as bar:
        out, stats, meta = runner._compress_loco_layer(block, 0, cov, cfg, banks, cov, args,
                                                       bar, None, history, None)
    assert calls == ["layer", "projection"]
    assert meta["loco_layer_oom_retries"] == 1 and stats["initial_svd_calls"] == 18
    assert {row["loco_solver_execution_device"] for row in out[3]} <= {"cuda", "cuda:0"}
    assert all(row["loco_solver_execution_device"].startswith("cuda") for row in out[3])
    assert all(p.device.type == "cpu" for p in block.parameters())


def test_sweep_passes_memory_options_to_each_phase(tmp_path, monkeypatch):
    import subprocess

    commands = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **_: commands.append(cmd))
    monkeypatch.setattr(runner, "ensure_model_snapshot", lambda path: path)
    monkeypatch.setattr(runner, "model_spec_from_path", lambda _: {"num_layers": 1, "num_experts": 4})
    monkeypatch.setattr(runner, "cache_complete", lambda *_: False)
    monkeypatch.setattr(runner, "completed_eval_matches", lambda *_: False)
    memory = {"--calibration-device": "cuda", "--device": "cpu", "--hidden-cache": "disk",
              "--loco-layer-residency": "cpu", "--loco-memory-mode": "staged",
              "--loco-expert-chunk-size": "2", "--gpu-memory-fraction": "0.9"}
    argv = ["--mode", "sweep", "--output-dir", str(tmp_path / "out"), "--model-path", str(tmp_path),
            "--calibration-jsonl", str(tmp_path / "cal.jsonl"), "--heldout-jsonl", str(tmp_path / "held.jsonl"),
            "--alignment", "loco", "--cases", "E", "--rank", "2", "--group-size", "4", "--resume"]
    runner.main(argv + [arg for item in memory.items() for arg in item])
    assert [cmd[cmd.index("--mode") + 1] for cmd in commands] == ["calibrate", "compress", "eval", "report"]
    assert all(cmd[cmd.index(flag) + 1] == value for cmd in commands for flag, value in memory.items())
    assert all("--resume" in cmd for cmd in commands)
