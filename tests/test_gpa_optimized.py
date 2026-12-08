"""GPA solver and polar backend checks independent of full-model evaluation."""

import pytest
import torch

from rescode.qjl.activation_alignment import block_gpa, right_rotate
from rescode.qjl.gpa_solvers import choose_svd_driver, polar_factor
from rescode.qjl.activation_bundle_model import make_groups, packed_affinity
from rescode.qjl.residual_bundle_model import hamming_agreement
from rescode.qjl.activation_bundle_model import analyze_offline_spectra, compress_layer
from test_activation_bundle import TinyModel, calibration, config, runner


def test_qr_reduced_matches_legacy_objective_and_orthogonality():
    generator = torch.Generator().manual_seed(16)
    weights = [torch.randn(7, 12, generator=generator) for _ in range(3)]
    legacy, old = block_gpa(weights, 12, max_iterations=8)
    reduced, new = block_gpa(weights, 12, max_iterations=8, solver="qr-reduced")
    assert abs(old["alignment_gpa_loss"] - new["alignment_gpa_loss"]) < 1e-5
    for rotation in reduced[1:]:
        q = rotation[0]
        assert torch.allclose(q.T @ q, torch.eye(12), atol=1e-5)
    old_aligned = [right_rotate(weight, q) for weight, q in zip(weights, legacy)]
    new_aligned = [right_rotate(weight, q) for weight, q in zip(weights, reduced)]
    for a, b in zip(old_aligned, new_aligned):
        assert torch.allclose(a, b, atol=2e-4)


def test_qr_hybrid_final_completion_reports_its_actual_objective():
    generator = torch.Generator().manual_seed(71)
    weights = [torch.randn(7, 12, generator=generator) for _ in range(3)]
    rotations, metrics = block_gpa(weights, 12, solver="qr-hybrid",
                                   polar_backend="qdwh")
    normalized = torch.stack([torch.nn.functional.normalize(w, dim=1)
                              for w in weights])
    aligned = torch.stack([right_rotate(w, q)
                           for w, q in zip(normalized, rotations)])
    direct_loss = 1 - len(weights) * aligned.mean(0).square().sum() / normalized.square().sum()
    assert metrics["gpa_solver_used"] == "qr-hybrid"
    assert metrics["gpa_completion"] == "final_full_svd"
    assert metrics["gpa_hybrid_completion_svd_count"] == len(weights)
    assert metrics["alignment_gpa_loss"] == pytest.approx(float(direct_loss), abs=1e-6)
    for rotation in rotations[1:]:
        torch.testing.assert_close(rotation[0].T @ rotation[0], torch.eye(12), atol=2e-5,
                                   rtol=2e-5)


def test_qr_hybrid_selects_legacy_polar_for_nonreduced_blocks():
    generator = torch.Generator().manual_seed(72)
    weights = [torch.randn(12, 7, generator=generator) for _ in range(3)]
    legacy, old = block_gpa(weights, 7, solver="legacy", polar_backend="svd")
    hybrid, new = block_gpa(weights, 7, solver="qr-hybrid", polar_backend="qdwh")
    assert new["alignment_gpa_loss"] == old["alignment_gpa_loss"]
    assert new["alignment_converged"] == old["alignment_converged"]
    assert new["gpa_hybrid_nonreduced_svd_count"] > 0
    for actual, expected in zip(hybrid[1:], legacy[1:]):
        torch.testing.assert_close(actual, expected)


def test_qdwh_polar_matches_svd_or_falls_back():
    generator = torch.Generator().manual_seed(13)
    cross = torch.randn(2, 6, 6, generator=generator)
    expected, _ = polar_factor(cross, "gesvdj", "svd")
    actual, metadata = polar_factor(cross, "gesvdj", "qdwh")
    assert torch.allclose(actual, expected, atol=1e-4)
    assert metadata["gpa_qdwh_fallback_count"] >= 0


def test_auto_driver_accepts_batched_gpa_cross():
    if not torch.cuda.is_available():
        return
    cross = torch.randn(3, 2, 6, 6, device="cuda")
    driver, metadata = choose_svd_driver(cross)
    assert driver in ("gesvdj", "gesvd")
    assert metadata["gpa_svd_driver_reason"] in (
        "baseline_polar_preserved", "faster_equivalent_polar", "jacobi_unavailable",
        "baseline_polar_preserved_cached", "faster_equivalent_polar_cached",
        "jacobi_unavailable_cached")


def test_blockwise_qr_request_uses_legacy():
    weights = [torch.randn(7, 12) for _ in range(2)]
    _, metrics = block_gpa(weights, 4, solver="qr-reduced")
    assert metrics["gpa_solver_used"] == "legacy"


def test_auto_solver_records_validation():
    weights = [torch.randn(7, 12) for _ in range(3)]
    _, metrics = block_gpa(weights, 12, solver="auto", validation_scope=(0, "gate"))
    assert isinstance(metrics["gpa_auto_approved"], bool)
    assert metrics["gpa_auto_objective_gap"] is not None


def test_gpu_hamming_preserves_integer_ties():
    sketches = [torch.randint(0, 256, (5, 3), dtype=torch.uint8) for _ in range(6)]
    for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        affinity = packed_affinity(sketches, 19, torch.device(device), batch_size=2)
        for i in range(len(sketches)):
            for j in range(i + 1, len(sketches)):
                assert affinity[i, j] == hamming_agreement(sketches[i], sketches[j], 19)


def test_gpu_grouping_matches_cpu_ties(monkeypatch):
    if not torch.cuda.is_available():
        return
    sketches = [torch.randint(0, 256, (5, 3), dtype=torch.uint8) for _ in range(6)]
    gpu = [make_groups(sketches, 19, size, "similarity", 11) for size in (2, 3)]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cpu = [make_groups(sketches, 19, size, "similarity", 11) for size in (2, 3)]
    assert gpu == cpu


def test_gpa_intermediate_cache_resume_matches_fresh(tmp_path):
    torch.manual_seed(29)
    model = TinyModel()
    options = config(("E",))
    options.update(alignment=True, alignment_block_size=8, offline_gpa=True,
                   gpa_solver="qr-reduced", gpa_cache_dir=str(tmp_path),
                   spectrum_analysis="none", diagnostics="minimal")
    first = compress_layer(model.model.layers[0].mlp, 0, calibration(),
                           options, {}, calibration())
    second = compress_layer(model.model.layers[0].mlp, 0, calibration(),
                            options, {}, calibration())
    assert list(tmp_path.glob("*_refined.pt"))
    assert all(row["gpa_cache_hit"] for row in second[3])
    for key in ("gate", "up", "down"):
        a = first[2][3]["projections"][key]
        b = second[2][3]["projections"][key]
        for group in a["sketches"]:
            torch.testing.assert_close(a["sketches"][group], b["sketches"][group])
        for expert in a["scales"]:
            torch.testing.assert_close(a["scales"][expert], b["scales"][expert])
            for factor in ("u", "v"):
                torch.testing.assert_close(first[1]["E"][3]["projections"][key][expert][factor],
                                           second[1]["E"][3]["projections"][key][expert][factor])


def test_gpa_only_cache_is_reused_by_case_e_compression(tmp_path, monkeypatch):
    import rescode.qjl.activation_bundle_model as bundle_module

    model_path = tmp_path / "model"
    model_path.mkdir()
    cache_dir = tmp_path / "calibration"
    cache_dir.mkdir()
    gpa_dir = tmp_path / "gpa"
    calibration_text = tmp_path / "calibration.jsonl"
    heldout_text = tmp_path / "heldout.jsonl"
    calibration_text.write_text('{"text":"calibration"}\n')
    heldout_text.write_text('{"text":"heldout"}\n')
    cli = [
        "--mode", "compress", "--gpa-only", "--model-path", str(model_path),
        "--output-dir", str(tmp_path / "output"), "--cache-dir", str(cache_dir),
        "--calibration-jsonl", str(calibration_text),
        "--heldout-jsonl", str(heldout_text), "--gpa-cache-dir", str(gpa_dir),
        "--layers", "0", "--cases", "E", "--rank", "3", "--group-size", "2",
        "--alignment", "True", "--alignment-block-size", "8",
        "--diagnostics", "minimal", "--backend", "reference"]
    args = runner.arguments(cli)
    runner.atomic_json(cache_dir / "calibration_manifest.json",
                       runner._cache_source(args, [0]))
    torch.manual_seed(29)
    with monkeypatch.context() as guard:
        def forbidden(*_args, **_kwargs):
            raise AssertionError("compression work reached during GPA-only")
        for name in ("rotate_covariance", "svd_factors", "refine_group", "vote"):
            guard.setattr(bundle_module, name, forbidden)
        guard.setattr(runner, "ensure_model_snapshot", lambda path: path)
        guard.setattr(runner, "model_spec_from_path", lambda path:
                      {"model_type": "qwen2_moe", "num_layers": 1, "num_experts": 6})
        guard.setattr(runner, "validate_model", lambda model: None)
        guard.setattr(runner, "load_model", lambda *_args: (TinyModel(), None))
        runner.main(cli)

    gpa_files = sorted(gpa_dir.glob("*.pt"))
    assert len(gpa_files) == 9  # 3 projections x 3 groups
    assert not list(gpa_dir.glob("*_refined.pt"))
    assert not args.checkpoint_dir.exists()
    assert not args.output_dir.exists()
    for path in gpa_files:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        assert len(payload["fingerprint"]) == 64
        assert payload["rotation"][0] is None
        assert payload["rotation"][1].dtype == torch.float32
    previous = {path.name: path.stat().st_mtime_ns for path in gpa_files}

    torch.manual_seed(29)
    options = runner._config(args, [0])
    with monkeypatch.context() as guard:
        guard.setattr(bundle_module, "block_gpa", forbidden)
        result = compress_layer(TinyModel().model.layers[0].mlp, 0, calibration(),
                                options, {}, calibration())
    assert all(row["gpa_cache_hit"] for row in result[3])
    assert previous == {path.name: path.stat().st_mtime_ns for path in gpa_files}


def test_gpa_only_cli_requires_alignment_and_cache(tmp_path):
    common = ["--mode", "compress", "--gpa-only"]
    with pytest.raises(SystemExit):
        runner.arguments(common)
    with pytest.raises(SystemExit):
        runner.arguments(common + ["--alignment", "True"])
    with pytest.raises(SystemExit):
        runner.arguments(["--mode", "sweep", "--gpa-only", "--alignment", "True",
                          "--gpa-cache-dir", str(tmp_path)])
    args = runner.arguments(common + ["--alignment", "True",
                                      "--gpa-cache-dir", str(tmp_path)])
    assert args.gpa_only


@pytest.mark.parametrize("driver,backend", [("gesvdj", "svd"), ("gesvd", "qdwh")])
def test_qr_offline_and_aligned_freeze_same_base(driver, backend):
    torch.manual_seed(31)
    model = TinyModel()
    options = config(("E",))
    options.update(group_size=3, alignment=True, alignment_block_size=8,
                   gpa_solver="qr-reduced", gpa_svd_driver=driver,
                   gpa_polar_backend=backend, diagnostics="minimal",
                   spectrum_analysis="none")
    _, _, aligned, _, _ = compress_layer(model.model.layers[0].mlp, 0,
                                         calibration(), options, {}, calibration())
    offline = dict(options, offline_gpa=True)
    _, factors, original, _, _ = compress_layer(model.model.layers[0].mlp, 0,
                                                calibration(), offline, {}, calibration())
    for key in ("gate", "up", "down"):
        a = aligned[3]["projections"][key]
        b = original[3]["projections"][key]
        assert "rotations" not in b
        for group in a["sketches"]:
            torch.testing.assert_close(a["sketches"][group], b["sketches"][group])
        for expert in a["scales"]:
            torch.testing.assert_close(a["scales"][expert], b["scales"][expert])
            assert set(factors["E"][3]["projections"][key][expert]) == {"u", "v"}


def test_post_checkpoint_spectra_match_inline_analysis():
    torch.manual_seed(41)
    model = TinyModel()
    options = config(("E",))
    options.update(alignment=True, alignment_block_size=8, offline_gpa=True,
                   diagnostics="minimal", spectrum_analysis="full")
    cal = calibration()
    direct = compress_layer(model.model.layers[0].mlp, 0, cal, options, {}, cal)
    context = {}
    staged = compress_layer(model.model.layers[0].mlp, 0, cal, options, {}, cal,
                            analysis_rotations=context)
    analyze_offline_spectra(model.model.layers[0].mlp, 0, cal, options, {},
                            staged[2], staged[3], staged[4], context)
    for a, b in zip(direct[3], staged[3]):
        assert a["aligned_residual_ordinary_source_energy"] == pytest.approx(
            b["aligned_residual_ordinary_source_energy"], rel=1e-4)
        assert a["original_residual_activation_energy_rank_32"] == pytest.approx(
            b["original_residual_activation_energy_rank_32"], abs=1e-4)
    assert set(direct[4]) == set(staged[4])
