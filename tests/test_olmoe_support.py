"""Synthetic architecture, routing, calibration and deployment contracts."""

import copy
import json
import sys
from pathlib import Path

import pytest
import torch
from transformers import (OlmoeConfig, OlmoeForCausalLM,
                          Qwen2MoeConfig, Qwen2MoeForCausalLM)

from rescode.qjl.activation_bundle_model import (checkpoint_sizes, compress_layer,
                                                 load_checkpoint, make_groups)
from rescode.qjl.activation_calibration import collect_layerwise
from rescode.qjl.base_bundle_analysis import StreamingRoutedMoments
from rescode.qjl.exponent_model import _install
from rescode.qjl.model_adapter import validate_model
from rescode.qjl.core import pack_signs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/QJL"))
import run_activation_bundle as runner


def tiny_model(kind, experts=4):
    common = dict(vocab_size=64, hidden_size=16, intermediate_size=24,
                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                  num_experts=experts, num_experts_per_tok=2,
                  max_position_embeddings=64, use_cache=False)
    if kind == "olmoe":
        return OlmoeForCausalLM(OlmoeConfig(**common)).eval()
    return Qwen2MoeForCausalLM(Qwen2MoeConfig(
        **common, moe_intermediate_size=12, shared_expert_intermediate_size=24)).eval()


def tiny_batch():
    return {"input_ids": torch.tensor([[3, 7, 11, 5, 0], [2, 8, 9, 0, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]])}


def covariance(spec):
    torch.manual_seed(34)
    result = {}
    for expert in range(spec["num_experts"]):
        result[expert] = {}
        for projection in ("gate", "down"):
            dim = spec["projection_shapes"][projection][1]
            x = torch.randn(dim, dim)
            result[expert][projection] = {"covariance": x.T @ x / dim + torch.eye(dim),
                                          "count": 8}
        result[expert]["up"] = result[expert]["gate"]
    return {"experts": result}


def compression_config(spec, *, rank=2, alignment=False, block_size=4, refine=0):
    return {"format": "activation-aware-qjl-group-v1", "layers": [0], "rank": rank,
            "ranks": [rank], "cases": ["E"], "group_size": 2,
            "pairing": "random", "qjl_d_factor": 2., "projection_seed": 7,
            "pairing_seed": 11, "bundle_seed": 13, "ridge": 1e-4,
            "svd_method": "exact", "svd_oversample": 4, "svd_niter": 1,
            "svd_seed": 0, "row_chunk": 4, "refine_row_chunk": 16,
            "refine_sweeps": refine, "refine_block": 4, "conflict_only": True,
            "diagnostics": "minimal", "spectrum_analysis": "none",
            "alignment": alignment, "alignment_block_size": block_size,
            "architecture": spec}


@pytest.mark.parametrize("kind", ["qwen2_moe", "olmoe"])
def test_native_routing_and_logits_match_dispatch(kind):
    torch.manual_seed(10)
    model = tiny_model(kind)
    spec = validate_model(model)
    assert spec["model_type"] == kind and spec["num_experts"] == 4
    assert spec["top_k"] == 2 and spec["activation"] == "silu"
    assert spec["shared_expert"] is (kind == "qwen2_moe")
    batch = tiny_batch()
    with torch.no_grad():
        native = model(**batch).logits
        block = model.model.layers[0].mlp
        hidden = torch.randn(2, 5, 16)
        native_output, native_router = block(hidden)
        _install(block, list(block.experts))
        output, router = block(hidden)
        torch.testing.assert_close(output, native_output, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(router, native_router, atol=0, rtol=0)
        for layer in model.model.layers[1:]:
            _install(layer.mlp, list(layer.mlp.experts))
        torch.testing.assert_close(model(**batch).logits, native, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("kind", ["qwen2_moe", "olmoe"])
def test_reference_layerwise_covariance_and_token_count(kind, tmp_path):
    torch.manual_seed(12)
    model = tiny_model(kind)
    batch = tiny_batch()
    reference = StreamingRoutedMoments(model, [0], probe_limit=0)
    try:
        with torch.no_grad():
            reference.begin_batch(batch["attention_mask"])
            model.model(**batch, use_cache=False)
        expected = reference.snapshot()[0]
    finally:
        reference.close()
    collect_layerwise(model.model, {"calibration": [batch]}, [0], tmp_path,
                      hidden_cache="cpu", progress=lambda *a, **k: None)
    actual = torch.load(tmp_path / "calibration_layer_0.pt", weights_only=False)
    for expert in range(4):
        for projection in ("gate", "down"):
            a, b = actual["experts"][expert][projection], expected["experts"][expert][projection]
            assert a["count"] == b["count"]
            torch.testing.assert_close(a["covariance"], b["covariance"], atol=1e-5, rtol=1e-5)
        assert actual["experts"][expert]["up"] is actual["experts"][expert]["gate"]
    assert sum(actual["experts"][i]["gate"]["count"] for i in range(4)) == 7 * 2


def test_olmoe_grouping_compression_checkpoint_and_rank_zero(tmp_path):
    model = tiny_model("olmoe")
    spec = validate_model(model)
    packed = {i: pack_signs(torch.rand(2, 8) > .5) for i in range(4)}
    for size in (2, 4):
        assert len(make_groups(packed, 8, size, "similarity", 3)) == 4 // size
    with pytest.raises(ValueError, match="divisible"):
        make_groups(packed, 8, 3, "random", 3)
    cal = covariance(spec)
    for rank, alignment, refine, block_size in ((0, False, 0, 4),
                                                (2, True, 1, 4),
                                                (0, True, 0, 16)):
        cfg = compression_config(spec, rank=rank, alignment=alignment,
                                 block_size=block_size, refine=refine)
        base, factors, refined, _, _ = compress_layer(model.model.layers[0].mlp, 0,
                                                       cal, cfg, {}, cal)
        checkpoint = tmp_path / f"rank_{rank}_alignment_{alignment}"
        checkpoint.mkdir()
        (checkpoint / "manifest.json").write_text(json.dumps(cfg))
        torch.save(refined[rank], checkpoint / f"base_E_r{rank}_layer_0.pt")
        torch.save(factors["E"][rank], checkpoint / f"factor_E_r{rank}_layer_0.pt")
        storage = checkpoint_sizes(checkpoint, cfg, "E", rank)
        expected_weights = sum(expert.gate_proj.weight.numel() +
                               expert.up_proj.weight.numel() +
                               expert.down_proj.weight.numel()
                               for expert in model.model.layers[0].mlp.experts)
        assert storage["routed_weight_count"] == expected_weights
        assert storage["actual_checkpoint_bytes"] > 0
        assert (storage["alignment_bytes"] > 0) is alignment
        if rank == 0:
            assert storage["lowrank_residual_bytes"] == 0
        restored = copy.deepcopy(model)
        load_checkpoint(restored, checkpoint, "E", "reference", rank)
        with torch.no_grad():
            assert torch.isfinite(restored(**tiny_batch()).logits).all()
        if rank == 0:
            assert all(not expert.corrections for expert in
                       restored.model.layers[0].mlp._compact_experts)


def test_olmoe_all_cases_share_compression_implementation():
    model = tiny_model("olmoe")
    spec = validate_model(model)
    cfg = compression_config(spec, rank=1)
    cfg["cases"] = ["A", "B", "C", "D", "E"]
    base, factors, refined, records, _ = compress_layer(
        model.model.layers[0].mlp, 0, covariance(spec), cfg, {}, covariance(spec))
    assert set(base) == {"A", "B"}
    assert set(factors) == {"C", "D", "E"}
    assert set(refined) == {1}
    assert {row["case"] for row in records} == set(cfg["cases"])


@pytest.mark.parametrize("variant", ["offline", "qr_qdwh", "butterfly"])
def test_olmoe_alignment_variants(variant):
    from rescode.qjl.activation_bundle_model import install_layer
    torch.manual_seed(41)
    model = tiny_model("olmoe")
    spec = validate_model(model)
    cfg = compression_config(spec, rank=0, alignment=True,
                             block_size=16, refine=0)
    if variant == "offline":
        cfg.update(offline_gpa=True)
    elif variant == "qr_qdwh":
        cfg.update(gpa_solver="qr-reduced", gpa_polar_backend="qdwh")
    else:
        cfg.update(alignment="butterfly", butterfly_depth=1,
                   butterfly_steps=2, butterfly_lr=.01,
                   butterfly_patience=1, butterfly_improvement_tol=1e-5)
    _, factors, refined, _, _ = compress_layer(
        model.model.layers[0].mlp, 0, covariance(spec), cfg, {}, covariance(spec))
    state = refined[0]
    if variant == "offline":
        assert all(not part.get("rotations") for part in state["projections"].values())
    restored = copy.deepcopy(model)
    install_layer(restored.model.layers[0].mlp, state, factors["E"][0],
                  cfg, {}, "reference")
    with torch.no_grad():
        assert torch.isfinite(restored(**tiny_batch()).logits).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires CUDA")
def test_olmoe_reference_triton_parity():
    from rescode.qjl.activation_bundle_model import install_layer
    torch.manual_seed(19)
    model = tiny_model("olmoe").to(device="cuda", dtype=torch.bfloat16)
    spec = validate_model(model)
    cal = covariance(spec)
    cfg = compression_config(spec, rank=0)
    _, factors, refined, _, _ = compress_layer(model.model.layers[0].mlp, 0,
                                               cal, cfg, {}, cal)
    reference, triton = copy.deepcopy(model), copy.deepcopy(model)
    install_layer(reference.model.layers[0].mlp, refined[0], factors["E"][0],
                  cfg, {}, "reference")
    install_layer(triton.model.layers[0].mlp, refined[0], factors["E"][0],
                  cfg, {}, "triton")
    batch = {key: value.cuda() for key, value in tiny_batch().items()}
    with torch.no_grad():
        torch.testing.assert_close(triton(**batch).logits, reference(**batch).logits,
                                   atol=5e-2, rtol=5e-2)


def test_olmoe_lm_eval_adapter_smoke():
    from lm_eval.api.instance import Instance
    from lm_eval.models.huggingface import HFLM
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    model = tiny_model("olmoe")
    tokenizer_backend = Tokenizer(models.WordLevel(
        {"[PAD]": 0, "[UNK]": 1, "[BOS]": 2, "[EOS]": 3,
         "hello": 4, "world": 5}, unk_token="[UNK]"))
    tokenizer_backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer_backend,
        pad_token="[PAD]", unk_token="[UNK]", bos_token="[BOS]", eos_token="[EOS]")
    lm = HFLM(pretrained=model, tokenizer=tokenizer, device="cpu", batch_size=1)
    request = Instance(request_type="loglikelihood", doc={},
                       arguments=("hello", " world"), idx=0)
    value, exact = lm.loglikelihood([request])[0]
    assert isinstance(value, float) and torch.isfinite(torch.tensor(value))
    assert isinstance(exact, bool)


def test_olmoe_cache_identity_and_default_paths(tmp_path):
    model_dir = tmp_path / "OLMoE-1B-7B-0125-Instruct"
    model_dir.mkdir()
    model = tiny_model("olmoe")
    model.config.to_json_file(model_dir / "config.json")
    cal, held = tmp_path / "cal.jsonl", tmp_path / "held.jsonl"
    cal.write_text('{"text":"one"}\n')
    held.write_text('{"text":"two"}\n')
    args = runner.arguments(["--mode", "calibrate", "--model-path", str(model_dir),
                             "--group-size", "4", "--layers", "0",
                             "--calibration-size", "1", "--heldout-size", "1",
                             "--calibration-jsonl", str(cal), "--heldout-jsonl", str(held),
                             "--cache-dir", str(tmp_path / "cache")])
    assert "OLMoE-1B-7B-0125-Instruct" in str(args.output_dir)
    assert "OLMoE-1B-7B-0125-Instruct" in str(runner.arguments([
        "--mode", "calibrate", "--model-path", str(model_dir),
        "--group-size", "4"]).cache_dir)
    args.model_spec = validate_model(model)
    args.cache_dir.mkdir()
    runner.atomic_json(args.cache_dir / "calibration_manifest.json", runner._cache_source(args, [0]))
    collect_layerwise(model.model, {split: [tiny_batch()] for split in ("calibration", "heldout")},
                      [0], args.cache_dir, hidden_cache="cpu", progress=lambda *a, **kw: None)
    assert runner.cache_complete(args, [0])
    split = args.cache_dir / "heldout_layer_0.pt"
    split.write_bytes(b"incomplete archive")
    assert not runner.cache_complete(args, [0])
    collect_layerwise(model.model, {"heldout": [tiny_batch()]}, [0], args.cache_dir,
                      hidden_cache="cpu", resume=True, progress=lambda *a, **kw: None)
    assert runner.cache_complete(args, [0])
    args.model_spec = {**args.model_spec, "num_experts": 8}
    with pytest.raises(ValueError, match="architecture"):
        runner.cache_complete(args, [0])


@pytest.mark.parametrize("kind", ["qwen2_moe", "olmoe"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_staged_cuda_matches_resident_calibration_and_releases_layers(kind, tmp_path):
    import weakref
    from rescode.qjl import activation_calibration as calibration

    torch.manual_seed(103)
    model = tiny_model(kind).bfloat16()
    resident = copy.deepcopy(model).cuda()
    batches = {split: [tiny_batch()] for split in ("calibration", "heldout")}
    paths = {name: {i: tmp_path / name / f"probes_{i}.pt" for i in (0, 1)}
             for name in ("before", "after")}
    collect_layerwise(resident.model, batches, [0, 1], tmp_path / "before", hidden_cache="cpu",
                      probe_paths=paths["before"], progress=lambda *a, **kw: None)
    del resident
    seen = []

    def track(block, layer, **options):
        assert next(block.parameters()).is_cuda
        if layer and seen[-1][0] != layer:
            assert seen[-1][1]() is None
        collector = calibration.RoutedLayerCovariance(block, **options)
        seen.append((layer, weakref.ref(block), weakref.ref(collector)))
        if len(seen) >= 2:
            assert seen[-2][2]() is None
        return collector

    collect_layerwise(model.model, batches, [0, 1], tmp_path / "after", hidden_cache="disk",
                      layer_device="cuda", probe_paths=paths["after"], collector_factory=track,
                      progress=lambda *a, **kw: None)
    assert all(p.device.type == "cpu" for p in model.parameters())
    for cal, held in zip(seen[::2], seen[1::2], strict=True):
        assert cal[0] == held[0]
        assert cal[1] == held[1]  # one staged block per layer
    assert all(block() is None and collector() is None for _, block, collector in seen)
    for split in batches:
        for layer in (0, 1):
            a, b = (torch.load(tmp_path / mode / f"{split}_layer_{layer}.pt", weights_only=True)
                    for mode in paths)
            assert a["routed_counts"] == b["routed_counts"]
            for i in a["experts"]:
                assert b["experts"][i]["gate"] is b["experts"][i]["up"]
                for key in ("gate", "down"):
                    torch.testing.assert_close(a["experts"][i][key]["covariance"],
                                               b["experts"][i][key]["covariance"], atol=0, rtol=0)
            if split == "heldout":
                a, b = (torch.load(paths[mode][layer], weights_only=True)["probes"] for mode in paths)
                assert set(a) == set(b)
                for i in a:
                    torch.testing.assert_close(a[i], b[i], atol=0, rtol=0)
