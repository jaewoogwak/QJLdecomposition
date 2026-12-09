"""Synthetic tests for the independent global alignment experiment."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import sys

import numpy as np
import pytest
import torch
from transformers.models.qwen2_moe import Qwen2MoeConfig, Qwen2MoeForCausalLM
from transformers.models.olmoe import OlmoeConfig, OlmoeForCausalLM

from rescode.qjl.activation_alignment import right_rotate
from rescode.qjl.activation_calibration import collect_layerwise
from rescode.qjl.activation_calibration import atomic_torch
from rescode.qjl.activation_bundle_model import materialize_expert_weight
from rescode.qjl.global_expert_alignment import (
    PROJECTIONS, align_layer, compressed_expert_output, compressed_projection,
    decompose_group, expert_output, group_experts, reconstruct_projection,
    similarity_metrics, storage_bytes)
from rescode.qjl.model_adapter import model_spec, validate_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/QJL"))
import run_global_expert_alignment as runner


def weights(n=4):
    torch.manual_seed(73)
    return [{"gate": torch.randn(6, 4), "up": torch.randn(6, 4),
             "down": torch.randn(4, 6)} for _ in range(n)]


def test_permutation_preserves_swiglu_and_grouping():
    original = weights()
    aligned, _, metadata = align_layer(original, "permutation")
    x = torch.randn(8, 4)
    for before, after in zip(original, aligned):
        torch.testing.assert_close(expert_output(before, x), expert_output(after, x),
                                   atol=1e-5, rtol=1e-5)
    for i, (before, after) in enumerate(zip(original, aligned)):
        for key in PROJECTIONS:
            torch.testing.assert_close(runner._original_neuron_coordinates(
                after[key], key, "permutation", metadata, i), before[key])
    assert len(metadata["permutations"]) == 4
    groups = group_experts(torch.tensor([[0., 0.], [.1, 0.], [10., 0.], [10.1, 0.]]), 2)
    assert groups == [[0, 1], [2, 3]]


def test_gpa_invariance_and_full_rank_reconstruction():
    original = weights()
    x = torch.randn(5, 4)
    for block_size in (2, 0):
        aligned, rotations, _ = align_layer(original, "gpa", block_size=block_size)
        for key in PROJECTIONS:
            for i in range(1, 4):
                q = rotations[key][i]
                dim = original[i][key].shape[1]
                torch.testing.assert_close(right_rotate(aligned[i][key], q.transpose(-1, -2)),
                                           original[i][key], atol=1e-5, rtol=1e-5)
                for part in q:
                    torch.testing.assert_close(part.T @ part, torch.eye(part.shape[0]),
                                               atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(aligned[i][key] @ aligned[i][key].T,
                                           original[i][key] @ original[i][key].T,
                                           atol=1e-4, rtol=1e-4)
        state = decompose_group(aligned, rotations, [[0, 1, 2], [3]], [1, 0, 2, 0],
                                max_rank=4, original_weights=original)
        for key in PROJECTIONS:
            torch.testing.assert_close(reconstruct_projection(state, key, 3, 0),
                                       original[3][key])
        assert all(state["experts"][3][k]["rotation"] is None for k in PROJECTIONS)
        for i in range(3):
            for key in PROJECTIONS:
                actual = reconstruct_projection(state, key, i, 4)
                assert torch.linalg.vector_norm(actual - original[i][key]) / torch.linalg.vector_norm(original[i][key]) < .01
                test_x = torch.randn(3, original[i][key].shape[1])
                torch.testing.assert_close(compressed_projection(state, key, i, 0, test_x),
                                           torch.nn.functional.linear(test_x,
                                               reconstruct_projection(state, key, i, 0)),
                                           atol=1e-5, rtol=1e-5)
        dense = {k: reconstruct_projection(state, k, 1, 4) for k in PROJECTIONS}
        torch.testing.assert_close(compressed_expert_output(state, 1, 4, x),
                                   expert_output(dense, x), atol=1e-3, rtol=1e-3)
        bf16_x = x.to(torch.bfloat16)
        bf16_dense = {k: v.to(torch.bfloat16) for k, v in dense.items()}
        bf16_reference = expert_output(bf16_dense, bf16_x)
        bf16_compact = compressed_expert_output(state, 1, 4, bf16_x)
        assert torch.linalg.vector_norm((bf16_compact - bf16_reference).float()) / \
               torch.linalg.vector_norm(bf16_reference.float()).clamp_min(1e-30) < .02
        sizes = storage_bytes(state, 4)
        assert sizes["total_bytes"] == sizes["base_bytes"] + sizes["residual_bytes"] + sizes["rotation_bytes"]
        assert sizes["rotation_bytes"] > 0
        assert len(state["spectra"]["gate"]) == 3


def test_similarity_cka_and_singular_invariant_under_right_rotation():
    original = weights()[:2]
    q = torch.linalg.qr(torch.randn(4, 4))[0]
    before = similarity_metrics([z["gate"] for z in original], top_k=2)
    after = similarity_metrics([original[0]["gate"] @ q,
                                original[1]["gate"] @ q.T], top_k=2)
    assert np.isclose(before["cka"][0, 1], after["cka"][0, 1], atol=1e-5)
    assert np.isclose(before["left_topk"][0, 1], after["left_topk"][0, 1], atol=1e-5)
    assert np.all(np.linalg.svd(original[0]["gate"].numpy(), compute_uv=False) >= 0)


def test_zero_frequency_and_rank_zero():
    original = weights()
    aligned, rotations, _ = align_layer(original, "none")
    state = decompose_group(aligned, rotations, [[0, 1], [2], [3]], [0, 0, 0, 0], 4)
    expected = (original[0]["gate"] + original[1]["gate"]) / 2
    torch.testing.assert_close(state["bases"]["gate"][0], expected)
    x = torch.randn(3, 4)
    torch.testing.assert_close(compressed_projection(state, "gate", 0, 0, x),
                               torch.nn.functional.linear(x, expected))


@pytest.mark.parametrize("kind", ["qwen", "olmoe"])
def test_adapter_and_dense_native_forward(kind):
    common = dict(vocab_size=64, hidden_size=16, num_hidden_layers=1,
                  num_attention_heads=4, num_key_value_heads=4, num_experts=4,
                  num_experts_per_tok=2, intermediate_size=24,
                  max_position_embeddings=64, use_cache=False)
    if kind == "qwen":
        cfg = Qwen2MoeConfig(**common, moe_intermediate_size=12,
                             shared_expert_intermediate_size=20)
        model = Qwen2MoeForCausalLM(cfg).eval()
    else:
        cfg = OlmoeConfig(**common)
        model = OlmoeForCausalLM(cfg).eval()
    spec = validate_model(model)
    assert spec["model_type"] == cfg.model_type
    assert spec["num_experts"] == 4
    tokens = torch.tensor([[1, 5, 6, 7]])
    with torch.no_grad():
        original = model(tokens).logits
        block = model.model.layers[0].mlp
        for i, expert in enumerate(block.experts):
            ws = {k: getattr(expert, k + "_proj").weight.detach().clone()
                  for k in PROJECTIONS}
            block.experts[i] = runner.DenseExpert(ws)
        restored = model(tokens).logits
    torch.testing.assert_close(restored, original, atol=1e-5, rtol=1e-5)


def test_manifest_resume_and_cache_fingerprint(tmp_path):
    path = tmp_path / "manifest.json"
    payload = {"format": "test", "seed": 7}
    runner.check_manifest(path, payload, resume=False)
    runner.check_manifest(path, payload, resume=True)
    with pytest.raises(FileExistsError):
        runner.check_manifest(path, payload, resume=False)
    with pytest.raises(ValueError):
        runner.check_manifest(path, {**payload, "seed": 8}, resume=True)


@pytest.mark.parametrize("kind", ["qwen", "olmoe"])
def test_synthetic_stage_resume_and_checkpoint(tmp_path, monkeypatch, kind):
    common = dict(vocab_size=64, hidden_size=16, intermediate_size=24,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
        num_experts=4, num_experts_per_tok=2, max_position_embeddings=64,
        use_cache=False)
    if kind == "qwen":
        cfg_model = Qwen2MoeConfig(**common, moe_intermediate_size=12,
                                   shared_expert_intermediate_size=20)
        model = Qwen2MoeForCausalLM(cfg_model).eval()
    else:
        cfg_model = OlmoeConfig(**common)
        model = OlmoeForCausalLM(cfg_model).eval()
    spec = validate_model(model)
    args = SimpleNamespace(output_dir=tmp_path,
        methods=["none", "permutation", "gpa256", "gpafull"],
        ranks=[0, 2], resume=True, expert_output_chunk=4, singular_top_k=2,
        gpa_solver="legacy", gpa_polar_backend="svd")
    cfg = {"format": runner.FORMAT, "model_path": str(tmp_path),
           "architecture": spec, "layers": [0], "groups": 2,
           "methods": args.methods, "ranks": args.ranks}
    root = tmp_path / "cache" / "global_calibration"
    batches = {split: [{"input_ids": torch.tensor([[1, 3, 4, 5]]),
                        "attention_mask": torch.ones(1, 4, dtype=torch.long)}]
               for split in ("calibration", "heldout")}
    observer = runner.OutputObserver(root, [0], 4, 4, resume=False)
    collect_layerwise(model.model, batches, [0], root / "covariance",
                      hidden_cache="cpu", observer=observer,
                      progress=lambda *x, **k: None)
    observer.flush()
    payload = torch.load(root / "layer_0.pt", weights_only=False)
    assert payload["calibration_tokens"] == 4
    assert payload["frequency"].sum() == 8
    with torch.no_grad():
        for i, expert in enumerate(model.model.layers[0].mlp.experts):
            torch.testing.assert_close(payload["mean_outputs"][i],
                expert(payload["samples"]["calibration"]).float().mean(0),
                atol=1e-5, rtol=1e-5)
    runner.grouping(args, cfg)
    monkeypatch.setattr(runner, "_save_analysis", lambda *x: [])
    runner.align(args, model, cfg)
    runner.compress(args, model, cfg)
    path = tmp_path / "checkpoints" / "gpa256" / "layer_0.pt"
    state = torch.load(path, weights_only=False)
    assert state["max_rank"] == 2
    assert state["config_digest"] == runner.digest(cfg)
    first_mtime = path.stat().st_mtime_ns
    runner.compress(args, model, cfg)
    assert path.stat().st_mtime_ns == first_mtime
    assert (tmp_path / "compression_summary.csv").exists()
    runner.report(args, cfg)
    assert (tmp_path / "summary.csv").exists()
    model = model.to(torch.bfloat16)
    expected = deepcopy(model)
    block = expected.model.layers[0].mlp
    for i in range(len(block.experts)):
        block.experts[i] = runner.DenseExpert({k: reconstruct_projection(
            state, k, i, 2, dtype=torch.bfloat16) for k in PROJECTIONS})
    runner.install_dense(model, args, cfg, "gpa256", 2)
    tokens = torch.tensor([[1, 3, 4, 5]])
    with torch.no_grad():
        torch.testing.assert_close(model(tokens).logits, expected(tokens).logits)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA offload")
def test_accelerate_offloaded_dense_install(tmp_path):
    from accelerate import cpu_offload
    cfg = Qwen2MoeConfig(vocab_size=64, hidden_size=16, intermediate_size=24,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=12,
        shared_expert_intermediate_size=20, max_position_embeddings=64,
        use_cache=False)
    model = Qwen2MoeForCausalLM(cfg).eval().to("cuda", dtype=torch.bfloat16)
    tokens = torch.tensor([[1, 3, 4, 5]], device="cuda")
    with torch.no_grad():
        baseline = model(tokens).logits.detach().cpu()
    block = model.model.layers[0].mlp
    state = {"format": runner.FORMAT, "layer": 0, "method": "none",
             "groups": [[i] for i in range(4)], "bases": {k: {} for k in PROJECTIONS},
             "experts": {}, "max_rank": 0, "config_digest": runner.digest({"layers": [0]})}
    for i, expert in enumerate(block.experts):
        state["experts"][i] = {}
        for key in PROJECTIONS:
            state["bases"][key][i] = getattr(expert, key + "_proj").weight.detach().cpu()
            state["experts"][i][key] = {"group": i, "singleton": True,
                                        "rotation": None, "u": None, "v": None}
    block.experts[0] = cpu_offload(block.experts[0], execution_device=torch.device("cuda"))
    assert next(block.experts[0].parameters()).is_meta
    w = materialize_expert_weight(block, 0, 0, "gate", {"model_path": None}, torch.device("cpu"))
    torch.testing.assert_close(w, state["bases"]["gate"][0])
    atomic_torch(tmp_path / "checkpoints/none/layer_0.pt", state)
    runner.install_dense(model, SimpleNamespace(output_dir=tmp_path), {"layers": [0]}, "none", 0)
    with torch.no_grad():
        actual = model(tokens).logits.detach().cpu()
    torch.testing.assert_close(actual, baseline)
