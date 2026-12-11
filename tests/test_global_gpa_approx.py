"""Subspace GPA rotation and independent method-extension tests."""
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers.models.olmoe import OlmoeConfig, OlmoeForCausalLM
from transformers.models.qwen2_moe import Qwen2MoeConfig, Qwen2MoeForCausalLM

from rescode.qjl.gpa_approx import (approximate_rotation, deviation_basis,
                                     rotation_diagnostics)
from rescode.qjl.global_expert_alignment import (PROJECTIONS, apply_rotation,
    compressed_expert_output, expert_output, reconstruct_projection,
    rotation_macs, rotation_storage_bytes, similarity_metrics, storage_bytes)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/QJL"))
import run_global_expert_alignment as original_run
import run_global_gpa_approx as approx_run
from rescode.qjl.model_adapter import model_spec_from_path


def orthogonal(dim):
    torch.manual_seed(118)
    skew = torch.randn(dim, dim)
    return torch.matrix_exp(.09 * (skew - skew.T))


@pytest.mark.parametrize("rank", [0, 2, 4, 8])
def test_subspace_rotation_orthogonality_and_factorized_action(rank):
    q = orthogonal(8)
    w = torch.randn(11, 8)
    x = torch.randn(5, 8)
    basis, singular = deviation_basis(q, 8)
    factors = approximate_rotation(q, basis, rank)
    explicit = apply_rotation(torch.eye(8), factors)
    torch.testing.assert_close(apply_rotation(w, factors), w @ explicit,
                               atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(apply_rotation(x, factors), x @ explicit,
                               atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(apply_rotation(w, factors, transpose=True),
                               w @ explicit.T, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(explicit.T @ explicit, torch.eye(8),
                               atol=2e-5, rtol=2e-5)
    torch.testing.assert_close((w @ explicit) @ explicit.T, w,
                               atol=2e-5, rtol=2e-5)
    metrics = rotation_diagnostics(q, w, factors, singular)
    assert metrics["qhat_orthogonality_error"] < 1e-5
    assert metrics["gram_preservation_relative_error"] < 1e-5
    if rank == 0:
        torch.testing.assert_close(explicit, torch.eye(8))
        assert metrics["rotation_storage_bytes"] == 0
        assert metrics["rotation_macs_per_token"] == 0
    else:
        p, r = factors["p"], factors["r"]
        torch.testing.assert_close(p.T @ p, torch.eye(rank), atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(r.T @ r, torch.eye(rank), atol=2e-5, rtol=2e-5)
        assert metrics["rotation_storage_bytes"] == (8 * rank + rank * rank) * 4
        assert metrics["rotation_macs_per_token"] == 16 * rank + rank * rank
    if rank == 8:
        torch.testing.assert_close(explicit, q, atol=2e-5, rtol=2e-5)
        assert metrics["relative_rotation_error"] < 1e-5


def test_factorized_reconstruction_ffn_and_storage():
    torch.manual_seed(26)
    shape = {"gate": (6, 8), "up": (6, 8), "down": (8, 6)}
    state = {"bases": {}, "experts": {0: {}}}
    original = {}
    for key, (rows, cols) in shape.items():
        q = orthogonal(cols)
        basis, _ = deviation_basis(q, cols)
        factors = approximate_rotation(q, basis, min(3, cols))
        base = torch.randn(rows, cols)
        u = torch.randn(rows, 2).to(torch.bfloat16)
        v = torch.randn(2, cols).to(torch.bfloat16)
        state["bases"][key] = {0: base.to(torch.bfloat16)}
        state["experts"][0][key] = {"group": 0, "singleton": False,
            "rotation": factors, "u": u, "v": v}
        effective = (base.to(torch.bfloat16).float() + u.float() @ v.float())
        original[key] = apply_rotation(effective, factors, transpose=True)
        torch.testing.assert_close(reconstruct_projection(state, key, 0, 2),
                                   original[key], atol=2e-5, rtol=2e-5)
    x = torch.randn(4, 8)
    torch.testing.assert_close(compressed_expert_output(state, 0, 2, x),
                               expert_output(original, x), atol=2e-4, rtol=2e-4)
    sizes = storage_bytes(state, 2)
    actual_rotation = sum(rotation_storage_bytes(
        state["experts"][0][key]["rotation"]) for key in PROJECTIONS)
    assert sizes["rotation_bytes"] == actual_rotation
    assert sizes["total_bytes"] == sum(sizes[key] for key in
                                      ("base_bytes", "residual_bytes", "rotation_bytes"))
    assert all(rotation_macs(state["experts"][0][key]["rotation"]) > 0
               for key in PROJECTIONS)
    before = [torch.randn(9, 8), torch.randn(9, 8)]
    factor = approximate_rotation(orthogonal(8), deviation_basis(orthogonal(8), 4)[0], 4)
    after = [apply_rotation(w, factor) for w in before]
    a = similarity_metrics(before, top_k=4)
    b = similarity_metrics(after, top_k=4)
    assert np.allclose(a["cka"], b["cka"], atol=1e-5)
    for w, aligned in zip(before, after):
        torch.testing.assert_close(torch.linalg.svdvals(w), torch.linalg.svdvals(aligned),
                                   atol=2e-5, rtol=2e-5)


def test_identity_and_invalid_shapes():
    q = torch.eye(7)
    basis, singular = deviation_basis(q, 7)
    assert basis.shape == (7, 0)
    assert not torch.count_nonzero(singular)
    assert approximate_rotation(q, basis, 0) is None
    with pytest.raises(ValueError):
        deviation_basis(torch.randn(4, 5), 2)


@pytest.mark.parametrize("method", ["gpaapprox", "gpaapprox_weight", "gpa_direct_selective"])
def test_qwen_projection_dimensions_come_from_source_architecture(tmp_path, method):
    snapshot = tmp_path / "qwen"
    config = Qwen2MoeConfig(vocab_size=64, hidden_size=16, intermediate_size=24,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=12,
        shared_expert_intermediate_size=20, max_position_embeddings=64,
        use_cache=False)
    model = Qwen2MoeForCausalLM(config).eval()
    model.save_pretrained(snapshot, safe_serialization=True)
    spec = model_spec_from_path(snapshot)
    source = tmp_path / "source"
    source.mkdir()
    cfg = {"format": original_run.FORMAT, "model_path": str(snapshot),
        "model_identity": original_run._model_identity(snapshot),
           "architecture": spec, "layers": [0],
           "methods": ["none"] if method == approx_run.DIRECT else ["gpafull"],
        "ranks": [2], "singular_top_k": 2}
    original_run.atomic_json(source / "manifest.json", cfg)
    if method == approx_run.DIRECT:
        path = source / "groups.json"
        original_run.atomic_json(path, {"calibration_digest": original_run.digest(cfg),
                                        "layers": {"0": [[0, 2], [1], [3]]}})
        original_run.mark_complete(source / "groups.complete.json", cfg, [path])
    a = approx_run.arguments(["--mode", "report", "--source-dir", str(source),
        "--methods", method, "--layers", "0",
        "--rotation-ranks", "0,4,12,16", "--ranks", "0,2"])
    assert approx_run._source(a) == cfg
    assert a.output_dir == source / method
    assert spec["projection_shapes"]["gate"][1] == 16
    assert spec["projection_shapes"]["down"][1] == 12
    if method == approx_run.DIRECT:
        a.rotation_ranks, a.device = [4], "cpu"
        a.direct_settings = approx_run.DirectGPASettings(outer_iters=2, inner_iters=2)
        approx_run.align(a, model, cfg, a.layer_groups)
        path = approx_run._variant_root(a, 4) / "alignment/layer_0.pt"
        rotations = torch.load(path, weights_only=False)["rotations"]
        assert rotations["gate"][2]["p"].shape == (16, 4)
        assert rotations["down"][2]["p"].shape == (12, 4)


@pytest.mark.parametrize("method", ["gpaapprox", "gpaapprox_weight"])
def test_extension_reuses_source_and_resumes_each_rotation_rank(tmp_path, monkeypatch, method):
    snapshot = tmp_path / "model"
    cfg_model = OlmoeConfig(vocab_size=64, hidden_size=16, intermediate_size=24,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
        num_experts=4, num_experts_per_tok=2, max_position_embeddings=64,
        use_cache=False)
    model = OlmoeForCausalLM(cfg_model).eval().to(torch.bfloat16)
    model.save_pretrained(snapshot, safe_serialization=True)
    spec = model_spec_from_path(snapshot)
    source = tmp_path / "source"
    source.mkdir()
    cfg = {"format": original_run.FORMAT, "model_path": str(snapshot),
           "model_identity": original_run._model_identity(snapshot),
           "architecture": spec, "layers": [0], "methods": ["gpafull"],
           "ranks": [2], "singular_top_k": 2}
    original_run.atomic_json(source / "manifest.json", cfg)
    groups = [[0, 1], [2, 3]] if method == "gpaapprox" else [[0, 1], [2], [3]]
    group_path = source / "groups.json"
    original_run.atomic_json(group_path, {"calibration_digest": original_run.digest(cfg),
                                          "layers": {"0": groups}})
    original_run.mark_complete(source / "groups.complete.json", cfg, [group_path])
    transform = {"format": original_run.FORMAT, "method": "gpafull", "layer": 0,
                 "calibration_digest": original_run.digest(cfg),
                 "method_digest": original_run.digest({"source": "synthetic"})}
    for key, (_, dim) in spec["projection_shapes"].items():
        q = orthogonal(dim)[None]
        transform[key] = [None, q, q, q]
    path = source / "alignment/gpafull/layer_0.pt"
    original_run.atomic_torch(path, transform)
    original_run.mark_complete(path.with_suffix(".complete.json"),
                               {"source": "synthetic"}, [path])
    cache = source / "cache/global_calibration"
    info = {"frequency": torch.tensor([1, 2, 3, 4]),
            "samples": {"calibration": torch.randn(3, 16),
                        "heldout": torch.randn(2, 16)}}
    info_path = cache / "layer_0.pt"
    original_run.atomic_torch(info_path, info)
    cov = {"experts": {i: {key: {"covariance": torch.eye(shape[1])}
        for key, shape in spec["projection_shapes"].items()} for i in range(4)}}
    cal_path = cache / "covariance/calibration_layer_0.pt"
    held_path = cache / "covariance/heldout_layer_0.pt"
    original_run.atomic_torch(cal_path, cov)
    original_run.atomic_torch(held_path, cov)
    original_run.mark_complete(cache / "layer_0.complete.json", cfg,
                               [info_path, cal_path, held_path])
    out = tmp_path / "approx"
    def variant(rank):
        return out / approx_run.method_id(rank, method)

    common = ["--source-dir", str(source), "--output-dir", str(out),
              "--methods", method, "--layers", "0", "--rotation-ranks", "0,4,16,24",
              "--ranks", "0,2", "--device", "cpu",
              "--heatmap-layers", "none", "--resume"]
    approx_run.main(["--mode", "align", *common])
    assert (out / "q_minus_i_spectrum/layer_0.npz").is_file()
    full = torch.load(variant(24) / "alignment/layer_0.pt",
                      map_location="cpu", weights_only=False)
    for key in PROJECTIONS:
        dim = spec["projection_shapes"][key][1]
        target = torch.eye(dim) if method == "gpaapprox" else (
            getattr(model.model.layers[0].mlp.experts[1], f"{key}_proj").weight.float())
        torch.testing.assert_close(apply_rotation(target, full["rotations"][key][1]),
                                   target @ transform[key][1][0], atol=3e-5, rtol=3e-5)
    zero = torch.load(variant(0) / "alignment/layer_0.pt",
                      map_location="cpu", weights_only=False)
    assert all(q is None for key in PROJECTIONS for q in zero["rotations"][key])
    marker = variant(4) / "alignment/layer_0.complete.json"
    old_time = marker.stat().st_mtime_ns
    approx_run.main(["--mode", "align", *common])
    assert marker.stat().st_mtime_ns == old_time
    marker.unlink()
    approx_run.main(["--mode", "align", *common])
    assert marker.stat().st_mtime_ns != old_time
    approx_run.main(["--mode", "compress", *common])
    state = torch.load(variant(4) / "compression/layer_0.pt",
                       map_location="cpu", weights_only=False)
    assert isinstance(state["experts"][1]["gate"]["rotation"], dict)
    assert set(state["experts"][1]["gate"]["rotation"]) == {"p", "r"}
    assert state["experts"][0]["gate"]["rotation"] is None
    if method == "gpaapprox_weight":
        assert (out / "weight_deviation_spectrum/layer_0.npz").is_file()
        assert state["experts"][2]["gate"]["rotation"] is None
        assert state["experts"][2]["gate"]["singleton"]
        assert storage_bytes(state, 2)["rotation_bytes"] == sum(
            rotation_storage_bytes(state["experts"][1][key]["rotation"]) for key in PROJECTIONS)
    original = model.model.layers[0].mlp.experts
    gate_mean = (original[0].gate_proj.weight.float() +
                 original[1].gate_proj.weight.float() * 2) / 3
    no_alignment = torch.load(variant(0) / "compression/layer_0.pt",
                              map_location="cpu", weights_only=False)
    torch.testing.assert_close(no_alignment["bases"]["gate"][0].float(),
                               gate_mean.to(torch.bfloat16).float())
    x = torch.randn(2, 16)
    dense = {key: reconstruct_projection(state, key, 1, 2) for key in PROJECTIONS}
    torch.testing.assert_close(compressed_expert_output(state, 1, 2, x),
                               expert_output(dense, x), atol=1e-3, rtol=1e-3)
    assert (out / "comparison_summary.csv").is_file()
    assert (out / "plots/q_minus_i_spectrum_down.png").is_file()
    a = approx_run.arguments(["--mode", "benchmark-forward", *common])
    approx_run._source(a)
    a.rotation_ranks = [4]
    a.benchmark_rotation_rank = 4
    a.benchmark_residual_rank = 2
    a.benchmark_expert = 1
    a.benchmark_repeats = 1
    benchmark = approx_run.benchmark_forward(a, cfg)
    assert benchmark["rotation_macs_per_token"] > 0
    assert benchmark["relative_output_error"] < .1
    eval_args = approx_run.arguments(["--mode", "eval", *common,
                                      "--eval-ranks", "2"])
    approx_run._source(eval_args)
    eval_args.rotation_ranks = [4]
    monkeypatch.setattr(approx_run, "load_model", lambda *_: (deepcopy(model), object()))
    monkeypatch.setattr(approx_run, "evaluate_fewshot", lambda *args, **kwargs: {"ok": True})
    monkeypatch.setattr(approx_run, "report_eval_summary", lambda *args, **kwargs: {
        "avg": .5, "avg_norm": .6,
        "tasks": [["arc_easy", .7, .8], ["arc_challenge", .3, .4]]})
    approx_run.evaluate(eval_args, cfg)
    assert (variant(4) / "evaluation/rank_2/eval_metrics.json").is_file()
    assert not (variant(4) / "evaluation/rank_0/eval_metrics.json").exists()
    old_stat = path.stat()
    os.utime(path, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns + 1_000_000))
    _, changed_stamp = approx_run._source_rotation(eval_args, cfg, 0, load=False)
    assert not approx_run._cached_alignment(eval_args, cfg, 0, 4, changed_stamp)
    assert not approx_run._compression_complete(eval_args, cfg, 0, 4, changed_stamp)


def test_selective_full_gpa_sweep_without_all_expert_cache(tmp_path, monkeypatch):
    torch.manual_seed(42)
    snapshot = tmp_path / "model"
    model = OlmoeForCausalLM(OlmoeConfig(vocab_size=32, hidden_size=128, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
        num_experts=5, num_experts_per_tok=2, max_position_embeddings=32,
        use_cache=False)).eval().to(torch.bfloat16)
    model.save_pretrained(snapshot, safe_serialization=True)
    spec = model_spec_from_path(snapshot)
    source = tmp_path / "source"
    cfg = {"format": original_run.FORMAT, "model_path": str(snapshot),
           "model_identity": original_run._model_identity(snapshot), "architecture": spec,
           "layers": [0, 1], "methods": ["none"], "ranks": [128], "singular_top_k": 2}
    original_run.atomic_json(source / "manifest.json", cfg)
    groups = {"0": [[3, 1], [0], [4, 2]], "1": [[i] for i in range(5)]}
    active = [1, 2, 3, 4]
    group_path = source / "groups.json"
    original_run.atomic_json(group_path, {"calibration_digest": original_run.digest(cfg), "layers": groups})
    original_run.mark_complete(source / "groups.complete.json", cfg, [group_path])
    group_artifacts = {path: path.read_bytes() for path in (group_path, source / "groups.complete.json")}
    cache = source / "cache/global_calibration"
    cov = {"experts": {i: {key: {"covariance": torch.eye(shape[1])}
        for key, shape in spec["projection_shapes"].items()} for i in range(5)}}
    for layer in cfg["layers"]:
        data = cache / f"layer_{layer}.pt"
        cal = cache / f"covariance/calibration_layer_{layer}.pt"
        held = cache / f"covariance/heldout_layer_{layer}.pt"
        original_run.atomic_torch(data, {"frequency": torch.arange(1, 6),
            "samples": {"calibration": torch.randn(3, 128), "heldout": torch.randn(2, 128)}})
        original_run.atomic_torch(cal, cov)
        original_run.atomic_torch(held, cov)
        original_run.mark_complete(data.with_suffix(".complete.json"), cfg, [data, cal, held])

    monkeypatch.setattr(original_run, "work_device", lambda *args, **kwargs: torch.device("cpu"))
    monkeypatch.setattr(approx_run, "_plots", lambda *args: None)
    monkeypatch.setattr(approx_run, "load_model", lambda *_: (deepcopy(model), object()))
    full_calls, approx_calls, eval_calls, residual_calls = {}, [], [], []
    fit_full = original_run._gpa_fit
    fit_approx = approx_run.prepare_weight_rotation
    compress = approx_run.compress

    def observed_full(weights, args, method, layer, key):
        assert layer == 0 and key not in full_calls
        original = original_run.read_weights(model, layer, key, cfg)
        assert len(weights) == len(active)
        for weight, i in zip(weights, active, strict=True):
            torch.testing.assert_close(weight, original[i], atol=0, rtol=0)
        result = fit_full(weights, args, method, layer, key)
        full_calls[key] = dict(zip(active, result[0], strict=True))
        return result

    def observed_approx(weight, q, rank, **kwargs):
        key = PROJECTIONS[len(approx_calls) // len(active)]
        i = active[len(approx_calls) % len(active)]
        torch.testing.assert_close(weight, original_run.read_weights(model, 0, key, cfg)[i],
                                   atol=0, rtol=0)
        expected = full_calls[key][i]
        if expected is None:
            assert q is None
        else:
            torch.testing.assert_close(q, expected[0], atol=0, rtol=0)
        approx_calls.append((key, i, rank))
        return fit_approx(weight, q, rank, **kwargs)

    def observed_compress(*args):
        svd = torch.linalg.svd

        def observed_svd(residual, **kwargs):
            residual_calls.append(residual.shape)
            return svd(residual, **kwargs)

        with monkeypatch.context() as context:
            context.setattr(torch.linalg, "svd", observed_svd)
            compress(*args)

    def fake_evaluate(*args, **kwargs):
        eval_calls.append(kwargs["output_path"])
        return {"ok": True}

    monkeypatch.setattr(original_run, "_gpa_fit", observed_full)
    monkeypatch.setattr(approx_run, "prepare_weight_rotation", observed_approx)
    monkeypatch.setattr(approx_run, "compress", observed_compress)
    monkeypatch.setattr(approx_run, "evaluate_fewshot", fake_evaluate)
    monkeypatch.setattr(approx_run, "report_eval_summary", lambda *args, **kwargs: {
        "avg": .5, "avg_norm": .6, "tasks": [["arc_easy", .7, .8], ["arc_challenge", .3, .4]]})
    method = approx_run.SELECTIVE
    out = source / method
    common = ["--source-dir", str(source), "--methods", method, "--rotation-ranks", "0,16",
              "--ranks", "128", "--device", "cpu", "--heatmap-layers", "none", "--resume"]
    approx_run.main(["--mode", "sweep", *common])
    assert not (source / "alignment/gpafull").exists()
    assert all(path.read_bytes() == content for path, content in group_artifacts.items())
    assert len(full_calls) == len(PROJECTIONS)
    assert approx_calls == [(key, i, 16) for key in PROJECTIONS for i in active]
    assert len(residual_calls) == 2 * len(active) * len(PROJECTIONS)
    assert len(eval_calls) == 2

    def load(root, stage, layer):
        return torch.load(root / stage / f"layer_{layer}.pt", map_location="cpu", weights_only=False)

    zero = out / f"{method}_r0"
    variant = out / f"{method}_r16"
    identity = torch.eye(128)
    for layer in cfg["layers"]:
        full = load(out, approx_run.SELECTIVE_FULL, layer)
        factors = load(variant, "alignment", layer)
        state = load(variant, "compression", layer)
        assert state["groups"] == groups[str(layer)]
        assert full["config"]["active_experts"] == (active if layer == 0 else [])
        for key in PROJECTIONS:
            originals = original_run.read_weights(model, layer, key, cfg)
            full_weights = []
            for i, original in enumerate(originals):
                q = full["rotations"][key][i]
                rotation = factors["rotations"][key][i]
                if layer == 0 and i in active[1:]:
                    torch.testing.assert_close(q[0], full_calls[key][i][0], atol=0, rtol=0)
                    torch.testing.assert_close(q[0].T @ q[0], identity, atol=1e-5, rtol=1e-5)
                    qhat = apply_rotation(identity, rotation)
                    torch.testing.assert_close(qhat.T @ qhat, identity, atol=1e-5, rtol=1e-5)
                    direct = fit_approx(original, q[0], 16).factors(16)
                    torch.testing.assert_close(apply_rotation(original, rotation), apply_rotation(original, direct))
                    full_weights.append(original @ q[0])
                else:
                    assert q is rotation is None
                    full_weights.append(original)
                part = state["experts"][i][key]
                if [i] in groups[str(layer)]:
                    assert part["singleton"] and part["rotation"] is part["u"] is part["v"] is None
                    rebuilt = reconstruct_projection(state, key, i, 128, dtype=torch.bfloat16)
                    assert torch.equal(rebuilt, original.to(torch.bfloat16))
            full_path = out / approx_run.SELECTIVE_FULL / f"layer_{layer}_{key}_full.npz"
            with np.load(full_path) as metrics:
                np.testing.assert_allclose(metrics["cosine"],
                    similarity_metrics(full_weights, top_k=2)["cosine"], atol=1e-7)
        with np.load(out / "weight_deviation_spectrum" / f"layer_{layer}.npz") as spectra:
            seen = {name for name in spectra.files if not name.endswith("_cumulative_energy")}
            assert seen == ({f"{key}_{i}" for key in PROJECTIONS for i in active} if layer == 0 else set())
        with np.load(out / "q_minus_i_spectrum" / f"layer_{layer}.npz") as spectra:
            assert set(spectra.files) == seen

    metrics = original_run.read_csv(out / "comparison_summary.csv")
    row = next(row for row in metrics if row["method"] == f"{method}_r16")
    assert [int(row[field]) for field in ("total_expert_count", "singleton_expert_count",
        "non_singleton_expert_count", "gpa_processed_expert_count", "skipped_expert_count")] == [10, 6, 4, 4, 6]
    assert float(row["average_accuracy"]) == .5
    assert int(row["within_group_gate_expert_pairs"]) == 2
    assert int(row["non_singleton_gate_expert_pairs"]) == 6
    assert int(row["all_gate_expert_pairs"]) == 20
    assert float(row["effective_bpw"]) == int(row["total_bytes"]) * 16 / int(row["original_routed_bytes"])
    stages = [out / approx_run.SELECTIVE_FULL, variant / "alignment", variant / "compression",
              variant / "evaluation/rank_128"]
    checkpoints = {path: path.stat().st_mtime_ns for stage in stages
        for pattern in ("*.complete.json", "eval_metrics.json") for path in stage.glob(pattern)}
    with monkeypatch.context() as context:
        context.setattr(original_run, "load_staging_model", lambda *_: pytest.fail("staging model reloaded"))
        approx_run.main(["--mode", "sweep", *common])
    assert all(path.stat().st_mtime_ns == mtime for path, mtime in checkpoints.items())
    assert len(eval_calls) == 2

    # Compare rank zero with the original runner's unaligned residual r128 checkpoint.
    for layer in cfg["layers"]:
        original_run.atomic_torch(source / "alignment" / "none" / f"layer_{layer}.pt",
                                  {"calibration_digest": original_run.digest(cfg)})
    monkeypatch.setattr(original_run, "report", lambda *args: None)
    original_run.compress(SimpleNamespace(output_dir=source, methods=["none"], ranks=[128],
        resume=True), model, cfg)
    for layer in cfg["layers"]:
        none = load(source, "checkpoints/none", layer)
        rank_zero = load(zero, "compression", layer)
        assert storage_bytes(rank_zero, 128) == storage_bytes(none, 128)
        for key in PROJECTIONS:
            for i in range(5):
                torch.testing.assert_close(reconstruct_projection(rank_zero, key, i, 128),
                                           reconstruct_projection(none, key, i, 128), atol=0, rtol=0)

    # An interrupted rank is repaired from the same layer's completed Full GPA.
    rank_marker = variant / "alignment/layer_0.complete.json"
    rank_marker.unlink()
    approx_calls.clear()
    spectrum = out / "weight_deviation_spectrum/layer_0.npz"
    spectrum_time = spectrum.stat().st_mtime_ns
    approx_run.main(["--mode", "align", *common])
    assert rank_marker.is_file()
    assert len(approx_calls) == len(active) * len(PROJECTIONS)
    assert spectrum.stat().st_mtime_ns == spectrum_time
    repaired = original_run.read_csv(variant / "alignment/layer_0_rotation_metrics.csv")
    assert {row["q_minus_i_spectrum_source"] for row in repaired} == {"selective_cache"}
    assert all(path.stat().st_mtime_ns == mtime for path, mtime in checkpoints.items()
               if path.parent == out / approx_run.SELECTIVE_FULL)

    # A later grouping change invalidates only the affected layer's selective cache.
    a = approx_run.arguments(["--mode", "report", *common])
    approx_run._source(a)
    _, other_stamp = approx_run._rotation_source(a, cfg, 1, load=False)
    a.layer_groups["0"] = [[3, 1, 4, 2], [0]]
    assert approx_run._rotation_source(a, cfg, 0, load=False)[1] is None
    assert approx_run._rotation_source(a, cfg, 1, load=False)[1] == other_stamp


@pytest.mark.parametrize("backend", ["sequential", "batched"])
def test_direct_sweep_modes_and_resume_without_full_gpa(tmp_path, monkeypatch, backend):
    torch.manual_seed(113)
    snapshot = tmp_path / "model"
    model = OlmoeForCausalLM(OlmoeConfig(vocab_size=32, hidden_size=16, intermediate_size=12,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
        num_experts=5, num_experts_per_tok=2, max_position_embeddings=32,
        use_cache=False)).eval().to(torch.bfloat16)
    model.save_pretrained(snapshot, safe_serialization=True)
    spec = model_spec_from_path(snapshot)
    source = tmp_path / "source"
    cfg = {"format": original_run.FORMAT, "model_path": str(snapshot),
           "model_identity": original_run._model_identity(snapshot), "architecture": spec,
           "layers": [0, 1], "methods": ["none"], "ranks": [2], "singular_top_k": 2}
    original_run.atomic_json(source / "manifest.json", cfg)
    groups = {"0": [[3, 1], [0], [4, 2]], "1": [[i] for i in range(5)]}
    groups_path = source / "groups.json"
    original_run.atomic_json(groups_path, {"calibration_digest": original_run.digest(cfg), "layers": groups})
    original_run.mark_complete(source / "groups.complete.json", cfg, [groups_path])
    grouping_content = groups_path.read_bytes()
    cov = {"experts": {i: {key: {"covariance": torch.eye(shape[1])}
        for key, shape in spec["projection_shapes"].items()} for i in range(5)}}
    cache = source / "cache/global_calibration"
    for layer in (0, 1):
        info = cache / f"layer_{layer}.pt"
        cal = cache / f"covariance/calibration_layer_{layer}.pt"
        held = cache / f"covariance/heldout_layer_{layer}.pt"
        original_run.atomic_torch(info, {"frequency": torch.arange(1, 6),
            "samples": {"calibration": torch.randn(3, 16), "heldout": torch.randn(2, 16)}})
        original_run.atomic_torch(cal, cov)
        original_run.atomic_torch(held, cov)
        original_run.mark_complete(info.with_suffix(".complete.json"), cfg, [info, cal, held])
    monkeypatch.setattr(original_run, "work_device", lambda *args, **kwargs: torch.device("cpu"))
    monkeypatch.setattr(original_run, "_gpa_fit", lambda *_: pytest.fail("Full GPA was run"))
    monkeypatch.setattr(approx_run, "_source_rotation", lambda *args, **kwargs: pytest.fail("Full Q was read"))
    monkeypatch.setattr(approx_run, "load_model", lambda *_: (deepcopy(model), object()))
    fit_name = "fit_direct_gpa_batched" if backend == "batched" else "fit_direct_gpa"
    fit = getattr(approx_run, fit_name)
    fits, evaluations = [], []
    active = [1, 2, 3, 4]

    def instrumented_fit(weights, rank, **kwargs):
        layer, key = 0, PROJECTIONS[len(fits)]
        expected = original_run.read_weights(model, layer, key, cfg)
        assert len(weights) == len(active) and rank == 2
        for w, i in zip(weights, active, strict=True):
            torch.testing.assert_close(w, expected[i], atol=0, rtol=0)
        fits.append((layer, key))
        return fit(weights, rank, **kwargs)

    def evaluate(model, *args, **kwargs):
        assert isinstance(model.model.layers[0].mlp.experts[1], original_run.DenseExpert)
        evaluations.append(kwargs["output_path"])
        return {"ok": True}

    monkeypatch.setattr(approx_run, fit_name, instrumented_fit)
    monkeypatch.setattr(approx_run, "evaluate_fewshot", evaluate)
    monkeypatch.setattr(approx_run, "report_eval_summary", lambda *args, **kwargs: {
        "avg": .5, "avg_norm": .6, "tasks": [["arc_easy", .7, .8], ["arc_challenge", .3, .4]]})
    method = approx_run.DIRECT
    common = ["--source-dir", str(source), "--methods", method, "--rotation-ranks", "0,2",
              "--ranks", "2", "--device", "cpu", "--direct-outer-iters", "3",
              "--direct-backend", backend, "--direct-expert-chunk-size", "2", "--resume"]
    approx_run.main(["--mode", "sweep", *common])
    assert len(fits) == len(PROJECTIONS) and len(evaluations) == 2
    assert groups_path.read_bytes() == grouping_content
    assert not (source / "alignment/gpafull").exists()
    out = source / (approx_run.DIRECT_BATCHED_ROOT if backend == "batched" else method)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["backend"] == backend
    if backend == "sequential":
        # A previous manifest has no backend field and keeps all stage keys.
        del manifest["backend"]
        original_run.atomic_json(manifest_path, manifest)
    backend_rows = original_run.read_csv(out / "direct_backend_profile.csv")
    measured = [row for row in backend_rows if row["rotation_rank"] == "2" and row["layer"] == "0"]
    assert len(measured) == len(PROJECTIONS)
    assert {row["backend"] for row in measured} == {backend}
    assert {row["batch_size_used"] for row in measured} == {"2" if backend == "batched" else "1"}

    def variant(rank):
        return out / approx_run.method_id(rank, method)

    for layer in (0, 1):
        state = torch.load(variant(2) / f"compression/layer_{layer}.pt", weights_only=False)
        for key in PROJECTIONS:
            for i in (0, 1):
                part = state["experts"][i][key]
                assert part["rotation"] is None
                if part["singleton"]:
                    assert part["u"] is part["v"] is None
                    weight = original_run.read_weights(model, layer, key, cfg)[i].to(torch.bfloat16)
                    assert torch.equal(reconstruct_projection(state, key, i, 2, dtype=torch.bfloat16), weight)
            if layer == 0:
                assert state["experts"][2][key]["rotation"]["p"].dtype == torch.float32
            else:
                assert all(p[key]["rotation"] is None for p in state["experts"].values())

    cosine = original_run.read_csv(out / "cosine_retention_summary.csv")
    assert {r["scope"] for r in cosine} == {"all", "non_singleton", "within_group"}
    assert all(r["cosine_full"] == "N/A" for r in cosine)
    rows = original_run.read_csv(out / "comparison_summary.csv")
    assert all(float(row["average_accuracy"]) == .5 for row in rows)
    assert float(rows[0]["rotation_bytes"]) == 0.
    assert float(rows[1]["rotation_bytes"]) > 0.
    assert float(rows[1]["non_singleton_residual_norm_ratio"]) > float(rows[1]["residual_norm_ratio"])
    assert len(list((out / "plots").glob("*.png"))) == 10
    for layer in (0, 1):
        original_run.atomic_torch(source / f"alignment/none/layer_{layer}.pt",
                                  {"calibration_digest": original_run.digest(cfg)})
    monkeypatch.setattr(original_run, "report", lambda *_: None)
    original_run.compress(SimpleNamespace(output_dir=source, methods=["none"], ranks=[2], resume=True),
                          model, cfg)
    for layer in (0, 1):
        rank0 = torch.load(variant(0) / f"compression/layer_{layer}.pt", weights_only=False)
        none = torch.load(source / f"checkpoints/none/layer_{layer}.pt", weights_only=False)
        assert storage_bytes(rank0, 2) == storage_bytes(none, 2)
        for key in PROJECTIONS:
            for i in range(5):
                torch.testing.assert_close(reconstruct_projection(rank0, key, i, 2),
                                           reconstruct_projection(none, key, i, 2), atol=0, rtol=0)

    # Add a valid optional reference without a dense Q and regenerate the report.
    a = approx_run.arguments(["--mode", "report", *common])
    approx_run._source(a)
    full_root = source / approx_run.SELECTIVE / approx_run.SELECTIVE_FULL
    for layer in a.layers:
        config = approx_run._selective_gpa_config(a, cfg, layer)
        metadata = full_root / f"layer_{layer}_metadata.json"
        original_run.atomic_json(metadata, {"config": config})
        artifacts = [metadata]
        for key in PROJECTIONS:
            matrix = variant(2) / "alignment" / f"layer_{layer}_{key}/matrices.npz"
            artifact = full_root / f"layer_{layer}_{key}_full.npz"
            with np.load(matrix) as data:
                approx_run._save_spectrum(artifact, {"cosine": data["cosine"]})
            artifacts.append(artifact)
        original_run.mark_complete(full_root / f"layer_{layer}.complete.json", config, artifacts)

    markers = {p: p.stat().st_mtime_ns for p in out.rglob("*.complete.json")}
    cache_files = [variant(rank) / f"evaluation/rank_2/eval_metrics.json" for rank in (0, 2)]
    markers.update({p: p.stat().st_mtime_ns for p in cache_files})
    with monkeypatch.context() as context:
        context.setattr(original_run, "load_staging_model", lambda *_: pytest.fail("model reloaded on resume"))
        for mode in ("align", "compress", "eval", "sweep", "report"):
            approx_run.main(["--mode", mode, *common])
    assert len(fits) == len(PROJECTIONS) and len(evaluations) == 2
    assert all(p.stat().st_mtime_ns == stamp for p, stamp in markers.items())
    cosine = original_run.read_csv(out / "cosine_retention_summary.csv")
    row = next(r for r in cosine if r["rotation_rank"] == "2" and r["scope"] == "non_singleton")
    assert float(row["full_gpa_cosine_improvement_retention"]) == pytest.approx(1.)

    bench = approx_run.arguments(["--mode", "benchmark-forward", *common, "--benchmark-rotation-rank", "2",
                                   "--benchmark-residual-rank", "2", "--benchmark-repeats", "1"])
    approx_run._source(bench)
    benchmark = approx_run.benchmark_forward(bench, cfg)
    assert benchmark["rotation_macs_per_token"] > 0
    assert benchmark["relative_output_error"] < .1

    a.direct_settings = approx_run.DirectGPASettings(seed=43)
    _, stamp = approx_run._rotation_source(a, cfg, 0, load=False)
    assert not approx_run._cached_alignment(a, cfg, 0, 2, stamp)
