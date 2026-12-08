"""Accelerate CPU-offloaded expert compression and checkpoint deployment."""

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from accelerate import dispatch_model

from rescode.qjl.activation_bundle_model import (analyze_offline_spectra, compress_layer,
                                                 load_checkpoint, materialize_expert_weight)
from rescode.qjl.model_adapter import validate_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_olmoe_support import (compression_config, covariance, tiny_batch, tiny_model)


def _same_tensors(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left.cpu(), right.cpu(), atol=0, rtol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _same_tensors(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            _same_tensors(a, b)
    else:
        assert left == right


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Accelerate CPU offload needs CUDA")
@pytest.mark.parametrize("kind", ["qwen2_moe", "olmoe"])
def test_offloaded_matches_resident_compression_and_checkpoint_forward(kind, tmp_path):
    torch.manual_seed(41)
    original = tiny_model(kind).to(torch.bfloat16)
    spec = validate_model(original)
    cal = covariance(spec)
    cfg = compression_config(spec, rank=2, alignment=True, block_size=4, refine=1)
    resident = copy.deepcopy(original).cuda()
    offloaded = dispatch_model(copy.deepcopy(original), {"model.layers.0": "cpu", "": 0})
    block = offloaded.model.layers[0].mlp
    assert block.experts[0].gate_proj.weight.is_meta
    expected = resident.model.layers[0].mlp.experts[0].gate_proj.weight.detach()
    actual = materialize_expert_weight(block, 0, 0, "gate", cfg, expected.device)
    torch.testing.assert_close(actual, expected)

    _, resident_factors, resident_base, _, _ = compress_layer(
        resident.model.layers[0].mlp, 0, cal, cfg, {}, cal)
    _, factors, base, rows, _ = compress_layer(block, 0, cal, cfg, {}, cal)
    assert len(rows) == spec["num_experts"] * 3
    _same_tensors(base[2], resident_base[2])
    _same_tensors(factors["E"][2], resident_factors["E"][2])

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "manifest.json").write_text(json.dumps(cfg))
    torch.save(base[2], checkpoint / "base_E_r2_layer_0.pt")
    torch.save(factors["E"][2], checkpoint / "factor_E_r2_layer_0.pt")
    load_checkpoint(resident, checkpoint, "E", "reference", 2)
    load_checkpoint(offloaded, checkpoint, "E", "reference", 2)
    assert next(offloaded.model.layers[0].mlp._compact_experts[0].buffers()).device.type == "cuda"
    with torch.no_grad():
        a = resident(**{key: value.cuda() for key, value in tiny_batch().items()}).logits
        b = offloaded(**tiny_batch()).logits
    torch.testing.assert_close(a.cpu(), b.cpu(), atol=0.02, rtol=0.02)

    triton_model = dispatch_model(copy.deepcopy(original), {"model.layers.0": "cpu", "": 0})
    load_checkpoint(triton_model, checkpoint, "E", "triton", 2)
    with torch.no_grad():
        c = triton_model(**tiny_batch()).logits
    torch.testing.assert_close(b.cpu(), c.cpu(), atol=0.02, rtol=0.02)


@pytest.mark.parametrize("kind", ["qwen2_moe", "olmoe"])
@pytest.mark.parametrize("sharded", [False, True])
def test_meta_weight_falls_back_to_original_safetensors(tmp_path, kind, sharded):
    model = tiny_model(kind).to(torch.bfloat16)
    model.save_pretrained(tmp_path)
    block = model.model.layers[0].mlp
    projection = block.experts[0].gate_proj
    expected = projection.weight.detach().clone()
    if sharded:
        original = tmp_path / "model.safetensors"
        shard = tmp_path / "model-00001-of-00001.safetensors"
        original.rename(shard)
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"model.layers.0.mlp.experts.0.gate_proj.weight": shard.name}}))
    projection.weight = torch.nn.Parameter(torch.empty(expected.shape, device="meta",
                                                        dtype=expected.dtype))
    actual = materialize_expert_weight(block, 0, 0, "gate",
                                       {"model_path": str(tmp_path)}, torch.device("cpu"))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Accelerate CPU offload needs CUDA")
def test_offloaded_gpa_only_and_offline_spectrum(tmp_path):
    model = dispatch_model(tiny_model("olmoe").to(torch.bfloat16),
                           {"model.layers.0": "cpu", "": 0})
    spec = validate_model(model)
    cal = covariance(spec)
    cfg = compression_config(spec, rank=2, alignment=True, block_size=4, refine=0)
    cfg.update(gpa_objective="activation-simple", gpa_cache_dir=str(tmp_path / "gpa"))
    block = model.model.layers[0].mlp
    compress_layer(block, 0, cal, cfg, {}, gpa_only=True)
    assert len(list((tmp_path / "gpa").glob("*.pt"))) == 6
    cfg["offline_gpa"] = True
    rotations = {}
    _, _, refined, rows, spectra = compress_layer(
        block, 0, cal, cfg, {}, cal, analysis_rotations=rotations)
    analyze_offline_spectra(block, 0, cal, cfg, {}, refined, rows, spectra, rotations)
    assert any(key.endswith("original_residual_activation_r2") for key in spectra)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Accelerate CPU offload needs CUDA")
@pytest.mark.parametrize("alignment,rank,block_size", [(False, 2, 4), (True, 0, 16)])
def test_offloaded_no_gpa_and_full_block_rank_zero(alignment, rank, block_size):
    torch.manual_seed(51)
    original = tiny_model("olmoe").to(torch.bfloat16)
    spec = validate_model(original)
    cal = covariance(spec)
    cfg = compression_config(spec, rank=rank, alignment=alignment,
                             block_size=block_size, refine=0)
    resident = copy.deepcopy(original).cuda()
    offloaded = dispatch_model(copy.deepcopy(original), {"model.layers.0": "cpu", "": 0})
    _, resident_factors, resident_base, _, _ = compress_layer(
        resident.model.layers[0].mlp, 0, cal, cfg, {}, cal)
    _, factors, base, _, _ = compress_layer(
        offloaded.model.layers[0].mlp, 0, cal, cfg, {}, cal)
    _same_tensors(base[rank], resident_base[rank])
    _same_tensors(factors["E"][rank], resident_factors["E"][rank])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Accelerate CPU offload needs CUDA")
def test_resume_completed_offloaded_layer_does_not_read_meta_weights(tmp_path, monkeypatch):
    import rescode.qjl.activation_bundle_model as bundle
    import run_activation_bundle as runner

    model = dispatch_model(tiny_model("olmoe").to(torch.bfloat16),
                           {"model.layers.0": "cpu", "": 0})
    spec = validate_model(model)
    cfg = compression_config(spec, rank=2, alignment=True, block_size=4)
    root = tmp_path / "checkpoint"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps(cfg))
    for path in runner._layer_paths(root, 0, cfg):
        path.touch()

    def forbidden(*args, **kwargs):
        raise AssertionError("completed layer was recompressed")

    monkeypatch.setattr(bundle, "materialize_expert_weight", forbidden)
    monkeypatch.setattr(runner, "cache_complete", lambda *args: True)
    monkeypatch.setattr(runner, "_config", lambda *args: cfg)
    monkeypatch.setattr(runner, "report", lambda *args: None)
    args = SimpleNamespace(checkpoint_dir=root, resume=True, profile=False)
    runner.compress(args, model, [0])
    assert isinstance(model.model.layers[0].mlp.experts[0], torch.nn.Identity)
