"""Case E uses raw sign projections while other QJL paths keep their scaling."""

import copy
import json
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/QJL"))
import run_activation_bundle as runner
from test_activation_bundle import TinyModel, calibration, config

from rescode.qjl.activation_bundle_model import (
    CASE_E_SCALE_CONVENTION, activation_loss, compress_layer, install_layer,
    refine_group, unscaled_base,
)
from rescode.qjl.base_bundle_analysis import optimized_scale
from rescode.qjl.core import pack_signs, qjl_reference


def test_same_sketch_scale_and_base_identity():
    torch.manual_seed(47)
    rows, cols, d = 7, 9, 18
    signs = torch.rand(rows, d) > .5
    g = torch.randn(cols, d).half()
    w = torch.randn(rows, cols)
    x = torch.randn(cols, cols)
    c = x.T @ x + torch.eye(cols)
    old_unscaled = unscaled_base(signs, g)
    new_unscaled = unscaled_base(signs, g, qjl_correction=False)
    old_scale = optimized_scale(w, old_unscaled, c)
    new_scale = optimized_scale(w, new_unscaled, c)
    coefficient = math.sqrt(math.pi / 2) / d
    torch.testing.assert_close(new_scale, coefficient * old_scale, rtol=2e-5, atol=2e-6)
    old_base = old_scale[:, None] * old_unscaled
    new_base = new_scale[:, None] * new_unscaled
    torch.testing.assert_close(new_base, old_base, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(w - new_base, w - old_base, rtol=2e-5, atol=2e-6)
    assert activation_loss(w, new_base, c) == pytest.approx(
        activation_loss(w, old_base, c), abs=2e-6)


def test_refinement_loss_and_output_match_old_coefficient():
    torch.manual_seed(81)
    rows, cols, d = 8, 7, 16
    signs = torch.rand(rows, d) > .5
    g = torch.randn(cols, d).half()
    weights = [torch.randn(rows, cols) for _ in range(3)]
    covariances = [torch.eye(cols) for _ in range(3)]
    old_base = unscaled_base(signs, g)
    new_base = unscaled_base(signs, g, qjl_correction=False)
    old_scales = [optimized_scale(w, old_base, c)
                  for w, c in zip(weights, covariances)]
    new_scales = [optimized_scale(w, new_base, c)
                  for w, c in zip(weights, covariances)]
    factors = [(torch.zeros(rows, 0), torch.zeros(0, cols)) for _ in range(3)]
    options = dict(sweeps=1, block_size=4, row_chunk=4, conflict_only=True, fused=False)
    old_signs, old_stats = refine_group(signs, weights, covariances,
                                        old_scales, factors, g, **options)
    new_signs, new_stats = refine_group(signs, weights, covariances,
                                        new_scales, factors, g,
                                        qjl_correction=False, **options)
    torch.testing.assert_close(new_signs, old_signs)
    assert new_stats["accepted_flips"] == old_stats["accepted_flips"]
    assert new_stats["loss_before"] == pytest.approx(old_stats["loss_before"], abs=2e-6)
    assert new_stats["loss_after"] == pytest.approx(old_stats["loss_after"], abs=2e-6)
    for old_scale, new_scale in zip(old_scales, new_scales):
        torch.testing.assert_close(
            new_scale[:, None] * unscaled_base(new_signs, g, qjl_correction=False),
            old_scale[:, None] * unscaled_base(old_signs, g),
            rtol=2e-5, atol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Triton required")
def test_fused_refinement_keeps_same_bits_with_raw_base():
    torch.manual_seed(82)
    rows, cols, d = 7, 9, 32
    device = "cuda"
    signs = torch.rand(rows, d, device=device) > .5
    g = torch.randn(cols, d, device=device).half()
    weights = [torch.randn(rows, cols, device=device) for _ in range(3)]
    covariances = [torch.eye(cols, device=device) for _ in range(3)]
    old_base = unscaled_base(signs, g)
    new_base = unscaled_base(signs, g, qjl_correction=False)
    old_scales = [optimized_scale(w, old_base, c)
                  for w, c in zip(weights, covariances)]
    new_scales = [optimized_scale(w, new_base, c)
                  for w, c in zip(weights, covariances)]
    factors = [(torch.zeros(rows, 0, device=device),
                torch.zeros(0, cols, device=device)) for _ in range(3)]
    settings = dict(sweeps=1, block_size=32, row_chunk=4, conflict_only=True)
    old_signs, old_stats = refine_group(signs, weights, covariances,
                                        old_scales, factors, g, **settings)
    new_signs, new_stats = refine_group(signs, weights, covariances,
                                        new_scales, factors, g,
                                        qjl_correction=False, **settings)
    torch.testing.assert_close(new_signs, old_signs)
    assert new_stats["accepted_flips"] == old_stats["accepted_flips"]
    assert new_stats["loss_after"] == pytest.approx(old_stats["loss_after"], abs=2e-6)


def test_e_checkpoint_marker_and_legacy_rejection(tmp_path):
    torch.manual_seed(19)
    model = TinyModel()
    cfg = config(("E",))
    cfg.update(group_size=3, pairing="similarity", alignment=True,
               alignment_block_size=2, diagnostics="minimal")
    _, factors, refined, _, _ = compress_layer(model.model.layers[0].mlp,
                                                0, calibration(), cfg, {}, calibration())
    state, correction = refined[3], factors["E"][3]
    assert state["scale_convention"] == correction["scale_convention"] == (
        CASE_E_SCALE_CONVENTION)
    old_state = copy.deepcopy(state)
    old_state.pop("scale_convention")
    with pytest.raises(ValueError, match="incompatible scaling convention"):
        install_layer(TinyModel().model.layers[0].mlp, old_state, correction,
                      cfg, {}, "reference")
    cfg["format"] = "activation-aware-qjl-group-v1"
    cfg["layers"] = [0]
    (tmp_path / "manifest.json").write_text(json.dumps(cfg))
    torch.save(old_state, tmp_path / "base_E_r3_layer_0.pt")
    torch.save(correction, tmp_path / "factor_E_r3_layer_0.pt")
    from rescode.qjl.activation_bundle_model import load_checkpoint
    with pytest.raises(ValueError, match="incompatible scaling convention"):
        load_checkpoint(TinyModel(), tmp_path, "E", "reference", rank=3)
    torch.save(state, tmp_path / "base_E_r3_layer_0.pt")
    load_checkpoint(TinyModel(), tmp_path, "E", "reference", rank=3)


def test_manifest_separates_case_e_conventions(tmp_path):
    args = runner.arguments(["--mode", "compress", "--cases", "E",
                             "--output-dir", str(tmp_path)])
    new_config = runner._config(args, [0])
    assert new_config["case_e_scale_convention"] == CASE_E_SCALE_CONVENTION
    old_config = dict(new_config)
    old_config.pop("case_e_scale_convention")
    assert old_config != new_config
    (tmp_path / "checkpoint").mkdir()
    (tmp_path / "checkpoint" / "manifest.json").write_text(json.dumps(old_config))
    with pytest.raises(ValueError, match="old QJL scaling convention"):
        runner.main(["--mode", "eval", "--case", "E", "--rank", "256",
                     "--checkpoint-dir", str(tmp_path / "checkpoint"),
                     "--output-dir", str(tmp_path),
                     "--model-path", str(tmp_path / "missing")])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Triton required")
@pytest.mark.parametrize("tokens,d", [(2, 64), (32, 512)])
def test_raw_reference_triton_and_legacy_qjl_unchanged(tokens, d):
    from rescode.qjl.triton_kernel import packed_qjl, packed_qjl_fused_gate_up
    torch.manual_seed(11)
    rows = 17
    signs = torch.rand(rows, d, device="cuda") > .5
    packed = pack_signs(signs)
    norms = torch.rand(rows, device="cuda") + .1
    z = torch.randn(tokens, d, device="cuda")
    raw = qjl_reference(z, packed, norms, d, qjl_correction=False)
    expected_raw = (z @ signs.float().mul(2).sub(1).T) * norms
    torch.testing.assert_close(raw, expected_raw, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(qjl_reference(z, packed, norms, d),
                               qjl_reference(z, packed, norms, d,
                                             qjl_correction=True))
    actual = packed_qjl(z, packed, norms, d, qjl_correction=False)
    torch.testing.assert_close(actual, raw, rtol=2e-4, atol=2e-4)
    gate, up = packed_qjl_fused_gate_up(z, packed, norms, packed, norms, d,
                                       qjl_correction=False)
    torch.testing.assert_close(gate, raw, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(up, raw, rtol=2e-4, atol=2e-4)
    corrected = packed_qjl(z, packed, norms, d)
    torch.testing.assert_close(corrected, raw * (math.sqrt(math.pi / 2) / d),
                               rtol=2e-4, atol=2e-4)
