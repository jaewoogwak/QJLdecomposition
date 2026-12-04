"""Model-free tests for the lossless alignment and Case E deployment path."""
import torch
import pytest

from rescode.qjl.activation_alignment import BlockRotation, block_gpa, right_rotate, rotate_covariance
from rescode.qjl.activation_bundle_model import compress_layer, install_layer, checkpoint_sizes
from test_activation_bundle import TinyModel, calibration, config


def test_block_gpa_recovers_known_rotations():
    torch.manual_seed(22)
    w = torch.randn(12, 8)
    q1 = torch.linalg.qr(torch.randn(2, 4, 4))[0]
    q2 = torch.linalg.qr(torch.randn(2, 4, 4))[0]
    weights = [w, right_rotate(w, q1), right_rotate(w, q2)]
    rotations, metrics = block_gpa(weights, 4)
    assert rotations[0] is None
    x = torch.randn(8, 5)
    c = x @ x.T
    for wi, qi in zip(weights, rotations):
        aligned = right_rotate(wi, qi)
        torch.testing.assert_close(aligned, w, atol=1e-5, rtol=1e-5)
        if qi is None:
            continue
        dense = torch.block_diag(*qi.unbind(0))
        torch.testing.assert_close(dense @ dense.T, torch.eye(8), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(right_rotate(aligned, qi.transpose(-1, -2)), wi,
                                   atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(rotate_covariance(c, qi), dense.T @ c @ dense)
        torch.testing.assert_close(aligned @ (dense.T @ x), wi @ x,
                                   atol=1e-5, rtol=1e-5)
    assert metrics["alignment_gpa_loss"] < 1e-9
    with pytest.raises(ValueError):
        block_gpa(weights, 0)


def test_block_rotation_keeps_stored_dtype_and_fp32_arithmetic():
    torch.manual_seed(25)
    q = torch.linalg.qr(torch.randn(2, 4, 4))[0].to(torch.bfloat16)
    x = torch.randn(3, 8, dtype=torch.bfloat16)
    rotation = BlockRotation(q)
    assert rotation.q.dtype == torch.bfloat16
    torch.testing.assert_close(rotation(x), right_rotate(x, q).to(x.dtype))
    if torch.cuda.is_available():
        gpu_rotation = BlockRotation(q.cuda())
        assert gpu_rotation.q.dtype == torch.bfloat16
        assert gpu_rotation.q.untyped_storage().nbytes() == q.numel() * 2
        torch.testing.assert_close(gpu_rotation(x.cuda()).cpu(), rotation(x))


def test_case_e_alignment_checkpoint_and_forward(tmp_path):
    torch.manual_seed(4)
    model = TinyModel()
    block = model.model.layers[0].mlp
    cfg = config(("E",))
    cfg.update(group_size=3, pairing="random", alignment=True, alignment_block_size=2)
    cal = calibration()
    banks = {}
    base, factor, refined, records, spectra = compress_layer(block, 0, cal, cfg, banks, cal)
    state = refined[3]
    for part in state["projections"].values():
        assert len(part["rotations"]) == 4
        assert all(q.dtype == torch.bfloat16 for q in part["rotations"].values())
        assert not any(group[0] in part["rotations"] for group in part["groups"])
    rows = [r for r in records if r["case"] == "E"]
    assert len(rows) == 18
    assert all(r["alignment_roundtrip_weight_rel_l2"] < .01 for r in rows)
    assert all(r["row_cosine_after"] >= r["row_cosine_before"] - 1e-5 for r in rows)
    install_layer(block, state, factor["E"][3], cfg, banks, "reference")
    for i, expert in enumerate(block._compact_experts):
        if hasattr(expert, "rotations"):
            assert all(rotation.q.dtype == torch.bfloat16
                       for rotation in expert.rotations.values())
        x = torch.randn(2, 8, dtype=torch.bfloat16)
        y = expert(x)
        assert y.shape == x.shape and torch.isfinite(y).all()
        for key, base_module in expert.bases.items():
            part = state["projections"][key]
            v = torch.randn(2, part["shape"][1], dtype=torch.bfloat16)
            transformed = right_rotate(v, part["rotations"].get(i)).to(v.dtype)
            expected = base_module(transformed) + expert.corrections[key](transformed)
            torch.testing.assert_close(expert._projection(key, v), expected)
    import json
    (tmp_path / "manifest.json").write_text(json.dumps(cfg))
    torch.save(state, tmp_path / "base_E_r3_layer_0.pt")
    torch.save(factor["E"][3], tmp_path / "factor_E_r3_layer_0.pt")
    size = checkpoint_sizes(tmp_path, cfg, "E", 3)
    expected = sum(q.numel() * q.element_size() for part in state["projections"].values()
                   for q in part["rotations"].values())
    assert size["alignment_bytes"] == expected > 0


def test_cli_alignment_flags():
    import run_activation_bundle as runner
    args = runner.arguments(["--mode", "sweep", "--cases", "E", "--group-size", "3",
                             "--alignment", "True", "--alignment_block_size", "128"])
    assert args.alignment and args.alignment_block_size == 128
    assert not runner.arguments(["--mode", "sweep", "--alignment", "False"]).alignment
    assert runner.arguments(["--mode", "sweep", "--cases", "E", "--alignment", "True",
                             "--alignment_block_size", "256"]).alignment_block_size == 256
