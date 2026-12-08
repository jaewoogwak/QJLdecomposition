"""Small, model-free and tiny-model contracts for activation-simple GPA."""

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rescode.qjl.activation_alignment import (activation_cross_blocks, block_gpa,
                                              gpa_center_metrics, right_rotate)
from rescode.qjl.activation_bundle_model import compress_layer, load_checkpoint
from rescode.qjl.model_adapter import validate_model
from test_olmoe_support import (compression_config, covariance, tiny_batch,
                                tiny_model)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/QJL"))
import analyze_gpa_rotation_spectrum as spectrum
import run_activation_bundle as runner


def test_identity_covariance_matches_weight_gpa_and_partial_padding():
    torch.manual_seed(4)
    weights = [torch.randn(7, 9) for _ in range(3)]
    covariance_matrices = [torch.eye(9) for _ in weights]
    old, old_metrics = block_gpa(weights, 4, max_iterations=20, tol=0,
                                 covariances=covariance_matrices)
    new, metrics = block_gpa(weights, 4, max_iterations=20, tol=0,
                             objective="activation-simple", covariances=covariance_matrices)
    assert new[0] is None
    assert metrics["alignment_gpa_loss"] == pytest.approx(old_metrics["alignment_gpa_loss"], abs=1e-5)
    assert metrics["alignment_activation_loss"] == pytest.approx(metrics["alignment_gpa_loss"], abs=1e-5)
    for weight, old_q, new_q in zip(weights, old, new):
        torch.testing.assert_close(right_rotate(weight, new_q), right_rotate(weight, old_q),
                                   atol=1e-4, rtol=1e-4)
        if new_q is not None:
            torch.testing.assert_close(new_q @ new_q.transpose(-1, -2),
                                       torch.eye(4).expand_as(new_q), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(new_q[-1, 1:, 1:], torch.eye(3))
            assert torch.count_nonzero(new_q[-1, 0, 1:]) == 0
    assert all(row["scope"] == "full" for row in metrics["alignment_iteration_history"])


def test_anisotropic_covariance_changes_rotation_and_dense_cross_matches():
    torch.manual_seed(18)
    weights = [torch.randn(9, 8) for _ in range(3)]
    cross = torch.randn(8, 8)
    dense = cross.T @ cross + torch.eye(8) * .2
    covariances = [dense * factor for factor in (1., 1.4, .8)]
    z = torch.nn.functional.normalize(torch.stack(weights), dim=2)
    center = z[0]
    expected = []
    for lo in (0, 4):
        expected.append(torch.stack([(ci @ zi.T @ center)[lo:lo + 4, lo:lo + 4]
                                     for zi, ci in zip(z, covariances)]))
    actual = activation_cross_blocks(z, torch.stack(covariances), center, 4)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    weight_q, _ = block_gpa(weights, 4)
    simple_q, metrics = block_gpa(weights, 4, objective="activation-simple",
                                  covariances=covariances)
    assert max(float((a - b).norm()) for a, b in zip(weight_q[1:], simple_q[1:])) > .01
    assert np.isfinite(metrics["alignment_activation_loss"])
    heldout = [torch.eye(8) * 2 for _ in weights]
    measured = gpa_center_metrics(weights, simple_q, covariances, heldout)
    assert measured["alignment_fp_center_calibration_activation_loss"] >= 0
    assert measured["alignment_fp_center_heldout_activation_loss"] >= 0


def test_singular_zero_covariance_and_invalid_inputs():
    torch.manual_seed(2)
    weights = [torch.randn(6, 5), torch.randn(6, 5)]
    singular = torch.diag(torch.tensor([2., 0., 1., 0., 0.]))
    _, metrics = block_gpa(weights, 4, objective="activation-simple",
                            covariances=[singular, torch.zeros(5, 5)])
    assert metrics["gpa_identity_covariance_fallback_slots"] == [1]
    assert torch.isfinite(torch.tensor(metrics["alignment_activation_loss"]))
    with pytest.raises(ValueError, match="NaN/Inf"):
        block_gpa(weights, 4, objective="activation-simple",
                  covariances=[singular, torch.full((5, 5), float("nan"))])
    with pytest.raises(ValueError, match="legacy solver"):
        block_gpa(weights, 4, solver="qr-reduced", objective="activation-simple",
                  covariances=[singular, singular])
    with pytest.raises(SystemExit):
        runner.arguments(["--mode", "compress", "--alignment", "True",
                          "--gpa-objective", "activation-simple", "--gpa-polar-backend", "qdwh"])


@pytest.mark.parametrize("kind", ["qwen2_moe", "olmoe"])
@pytest.mark.parametrize("rank", [0, 2])
def test_tiny_compression_checkpoint_and_runtime(kind, rank, tmp_path):
    torch.manual_seed(31)
    model = tiny_model(kind)
    spec = validate_model(model)
    cal = covariance(spec)
    config = compression_config(spec, rank=rank, alignment=True, block_size=4, refine=0)
    config["gpa_objective"] = "activation-simple"
    base, factors, refined, records, _ = compress_layer(model.model.layers[0].mlp, 0,
                                                         cal, config, {}, cal)
    assert base == {}
    assert all(row["alignment_fp_center_calibration_activation_loss"] >= 0
               for row in records if row["case"] == "E")
    if rank:
        assert all("activation_svd_absolute_tail_error_fro" in row
                   for row in records if row["case"] == "E")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "manifest.json").write_text(json.dumps(config))
    torch.save(refined[rank], checkpoint / f"base_E_r{rank}_layer_0.pt")
    torch.save(factors["E"][rank], checkpoint / f"factor_E_r{rank}_layer_0.pt")
    restored = copy.deepcopy(model)
    load_checkpoint(restored, checkpoint, "E", "reference", rank)
    with torch.no_grad():
        assert torch.isfinite(restored(**tiny_batch()).logits).all()


def test_gpa_only_cache_hit_and_objective_fingerprint(tmp_path, monkeypatch):
    torch.manual_seed(30)
    model = tiny_model("olmoe")
    spec = validate_model(model)
    cal = covariance(spec)
    cal["experts"][0]["gate"]["count"] = 0
    cal["experts"][0]["down"]["count"] = 0
    config = compression_config(spec, rank=0, alignment=True, block_size=4)
    config.update(gpa_objective="activation-simple", gpa_cache_dir=str(tmp_path / "gpa"),
                  calibration_source={"fixture": "same"})
    history = {}
    compress_layer(model.model.layers[0].mlp, 0, cal, config, {}, gpa_only=True,
                   alignment_history=history)
    cached = sorted((tmp_path / "gpa").glob("*.pt"))
    assert len(cached) == 6 and len(history) == 6
    payload = torch.load(cached[0], weights_only=False)
    assert payload["gpa_objective"] == "activation-simple"
    assert any(torch.load(path, weights_only=False)["metrics"]["gpa_zero_token_fallback_count"]
               for path in cached)
    assert payload["rotation"][0] is None
    assert all(q.dtype == torch.float32 for q in payload["rotation"][1:])
    import rescode.qjl.activation_bundle_model as bundle
    def forbidden(*args, **kwargs):
        raise AssertionError("GPA cache miss")
    monkeypatch.setattr(bundle, "block_gpa", forbidden)
    _, _, _, records, _ = compress_layer(model.model.layers[0].mlp, 0, cal,
                                         config, {}, cal)
    assert records and all(row["gpa_cache_hit"] for row in records)
    config["gpa_objective"] = "weight"
    with pytest.raises(AssertionError, match="cache miss"):
        compress_layer(model.model.layers[0].mlp, 0, cal, config, {}, cal)


def test_spectrum_covariance_and_comparison(tmp_path):
    architecture = {"model_type": "olmoe", "num_layers": 1, "num_experts": 2,
                    "projection_shapes": {"gate": [3, 6], "up": [3, 6], "down": [6, 3]}}
    cache_root = tmp_path / "caches"
    cal_root = tmp_path / "calibration"
    cal_root.mkdir()
    source = {"fixture": "same"}
    (cal_root / "calibration_manifest.json").write_text(json.dumps(source))
    experts = {i: {key: {"covariance": torch.eye(shape[1]), "count": 3}
                   for key, shape in architecture["projection_shapes"].items()}
               for i in range(2)}
    for split in ("calibration", "heldout"):
        torch.save({"experts": experts}, cal_root / f"{split}_layer_0.pt")
    for objective in ("weight", "activation-simple"):
        root = cache_root / objective
        root.mkdir(parents=True)
        for projection in spectrum.PROJECTIONS:
            fingerprint = hashlib.sha256(f"{objective}/{projection}".encode()).hexdigest()
            q = torch.eye(4).repeat(2 if projection != "down" else 1, 1, 1)
            q[0, 0, 0] = -1
            torch.save({"fingerprint": fingerprint, "rotation": [None, q],
                        "metrics": {}, "architecture": architecture, "members": [0, 1],
                        "gpa_objective": objective, "calibration_source": source},
                       root / f"layer_0_{projection}_group_0_{fingerprint[:16]}.pt")
    old, new = spectrum.compare_caches(cache_root / "weight",
                                       cache_root / "activation-simple", tmp_path / "analysis",
                                       [0], list(spectrum.PROJECTIONS), [1, 2, 4],
                                       input_dims={k: v[1] for k, v in
                                                   architecture["projection_shapes"].items()},
                                       expected_experts=2, calibration_cache_dir=cal_root,
                                       device="cpu")
    assert len(old) == len(new) == 5
    assert all(row["calibration_truncation_error_sq_rank_4"] == pytest.approx(0)
               for row in new)
    assert (tmp_path / "analysis" / "plots" /
            "overlay_gate_full_d4_singular.png").is_file()
    assert (tmp_path / "analysis" / "activation_simple" /
            "calibration_covariance_eigenvalues.npz").is_file()
    assert len(list((tmp_path / "analysis" / "weight").glob("anchor_metrics.csv"))) == 1
    changed = next((cache_root / "activation-simple").glob("*gate*.pt"))
    payload = torch.load(changed, weights_only=False)
    payload["members"] = [1, 0]
    torch.save(payload, changed)
    with pytest.raises(ValueError, match="grouping differs"):
        spectrum.compare_caches(cache_root / "weight", cache_root / "activation-simple",
                                tmp_path / "bad_analysis", [0], list(spectrum.PROJECTIONS),
                                [16, 32, 64], input_dims={k: v[1] for k, v in
                                                          architecture["projection_shapes"].items()},
                                expected_experts=2)
