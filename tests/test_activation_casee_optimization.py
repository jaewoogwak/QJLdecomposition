"""Case E fast path retains the reference bit refinement decisions."""

import pytest
import torch
import sys
import json
from pathlib import Path

from rescode.qjl.activation_bundle_model import refine_group, compress_layer, load_checkpoint
from rescode.qjl.activation_refine_kernel import available
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/QJL"))
import run_activation_bundle as runner
from test_activation_bundle import TinyModel, calibration, config


@pytest.mark.parametrize("conflict_only", [False, True])
@pytest.mark.parametrize("rows,d", [(5, 32), (7, 64), (4, 45)])
def test_fused_refinement_matches_reference(rows, d, conflict_only):
    if not torch.cuda.is_available() or not available(torch.empty(1, device="cuda")):
        pytest.skip("requires CUDA Triton")
    torch.manual_seed(101)
    device = "cuda"
    cols = 12
    g = torch.randn(cols, d, device=device)
    weights = [torch.randn(rows, cols, device=device) for _ in range(3)]
    covariances = []
    for _ in range(3):
        matrix = torch.randn(cols, cols, device=device)
        covariances.append(matrix @ matrix.T + torch.eye(cols, device=device))
    scales = [torch.rand(rows, device=device) + .1 for _ in range(3)]
    factors = [(torch.zeros(rows, 0, device=device),
                torch.zeros(0, cols, device=device)) for _ in range(3)]
    signs = torch.rand(rows, d, device=device) > .5
    args = (signs, weights, covariances, scales, factors, g)
    settings = dict(sweeps=1, block_size=32, row_chunk=3,
                    conflict_only=conflict_only)
    expected, reference = refine_group(*args, fused=False, **settings)
    actual, accelerated = refine_group(*args, fused=True, **settings)
    torch.testing.assert_close(actual, expected)
    assert accelerated["candidate_flips"] == reference["candidate_flips"]
    assert accelerated["accepted_flips"] == reference["accepted_flips"]
    assert accelerated["refinement_objective_rollback"] == reference[
        "refinement_objective_rollback"]


def test_diagnostics_manifest_and_e_only_paths(tmp_path):
    common = ["--mode", "compress", "--cases", "E", "--output-dir", str(tmp_path)]
    full = runner._config(runner.arguments(common), [12])
    minimal = runner._config(runner.arguments(common + ["--diagnostics", "minimal"]), [12])
    assert "diagnostics" not in full  # Existing full manifests remain compatible.
    assert minimal["diagnostics"] == "minimal"
    full_names = {path.name for path in runner._layer_paths(tmp_path, 12, full)}
    minimal_names = {path.name for path in runner._layer_paths(tmp_path, 12, minimal)}
    assert "base_A_layer_12.pt" not in full_names
    assert "base_B_layer_12.pt" not in full_names
    assert "factor_D_r256_layer_12.pt" not in full_names
    assert "base_E_r256_layer_12.pt" in full_names
    assert "spectrum_layer_12.npz" in full_names - minimal_names


def test_e_only_minimal_matches_full_checkpoint(tmp_path):
    torch.manual_seed(9)
    model = TinyModel()
    cfg = config(("E",))
    cfg.update(alignment=True, alignment_block_size=2)
    cfg["diagnostics"] = "minimal"
    _, factors_min, refined_min, rows_min, spectra_min = compress_layer(
        model.model.layers[0].mlp, 0, calibration(), cfg, {}, calibration())
    cfg["diagnostics"] = "full"
    _, factors_full, refined_full, rows_full, spectra_full = compress_layer(
        model.model.layers[0].mlp, 0, calibration(), cfg, {}, calibration())
    assert set(factors_min) == {"E"}
    assert not spectra_min and spectra_full
    assert len(rows_min) == len(rows_full) == 18
    for row in rows_min:
        assert all(field in row for field in (
            "row_cosine_after", "pairwise_bit_agreement_after",
            "residual_weight_ratio", "svd_energy", "heldout_activation_loss"))
    for key in ("gate", "up", "down"):
        a = refined_min[3]["projections"][key]
        b = refined_full[3]["projections"][key]
        assert a["groups"] == b["groups"]
        for group in a["sketches"]:
            torch.testing.assert_close(a["sketches"][group], b["sketches"][group])
        for expert in a["scales"]:
            torch.testing.assert_close(a["scales"][expert], b["scales"][expert])
            for name in ("u", "v"):
                torch.testing.assert_close(factors_min["E"][3]["projections"][key][expert][name],
                                           factors_full["E"][3]["projections"][key][expert][name])
    cfg["diagnostics"] = "minimal"
    (tmp_path / "manifest.json").write_text(json.dumps(cfg))
    torch.save(refined_min[3], tmp_path / "base_E_r3_layer_0.pt")
    torch.save(factors_min["E"][3], tmp_path / "factor_E_r3_layer_0.pt")
    reloaded = TinyModel()
    load_checkpoint(reloaded, tmp_path, "E", "reference", rank=3)
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    assert torch.isfinite(reloaded.model.layers[0].mlp(x)[0]).all()
