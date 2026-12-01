"""Butterfly rotation and Case E checkpoint contracts."""

import json
import copy

import pytest
import torch
import torch.nn.functional as F

from rescode.qjl.activation_butterfly import (
    ButterflyRotation, apply_butterfly, apply_butterfly_batch,
    butterfly_angle_count, butterfly_cosine_loss, butterfly_plan,
    fit_joint_butterfly, _frobenius_cosine,
)
from rescode.qjl.activation_alignment import rotate_covariance, rotate_rows
from rescode.qjl.activation_bundle_model import (
    activation_loss, checkpoint_sizes, compress_layer, install_layer,
    load_checkpoint,
)
from test_activation_bundle import TinyModel, calibration, config, runner


def test_stage_counts_identity_and_truncation():
    assert butterfly_angle_count(2048) == 11264
    assert butterfly_angle_count(2048, 2) == 22528
    assert butterfly_angle_count(1408) == 7104
    plan, count = butterfly_plan(1408, "cpu")
    assert count == 7104 and len(plan) == 11
    assert plan[-1][0].numel() == 384
    for dimension in (8, 1408, 2048):
        x = torch.randn(3, dimension)
        for depth in (1, 2):
            angles = torch.zeros(depth, butterfly_angle_count(dimension))
            torch.testing.assert_close(apply_butterfly(x, angles), x, atol=0, rtol=0)
            torch.testing.assert_close(
                apply_butterfly(x, angles, inverse=True), x, atol=0, rtol=0)


@pytest.mark.parametrize("dimension", (8, 1408, 2048))
@pytest.mark.parametrize("depth", (1, 2))
def test_orthogonality_norm_singular_and_roundtrip(dimension, depth):
    torch.manual_seed(20 + dimension + depth)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weight = torch.randn(8, dimension, device=device)
    angles = torch.randn(depth, butterfly_angle_count(dimension),
                         device=device) * .05
    aligned = apply_butterfly(weight, angles)
    restored = apply_butterfly(aligned, angles, inverse=True)
    torch.testing.assert_close(restored, weight, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(aligned.norm(), weight.norm(), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(torch.linalg.svdvals(aligned),
                               torch.linalg.svdvals(weight), atol=2e-5, rtol=2e-5)
    if dimension == 8:
        q = apply_butterfly(torch.eye(8, device=device), angles)
        torch.testing.assert_close(q.T @ q, torch.eye(8, device=device),
                                   atol=2e-5, rtol=2e-5)
        x = torch.randn(20, 8, device=device)
        covariance = x.T @ x / len(x)
        spec = {"type": "butterfly", "angles": angles}
        torch.testing.assert_close(rotate_covariance(covariance, spec),
                                   q.T @ covariance @ q, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(weight @ x[0], aligned @ (q.T @ x[0]),
                                   atol=2e-5, rtol=2e-5)
        approximation = aligned + .01 * torch.randn_like(aligned)
        original_approx = rotate_rows(approximation, spec, inverse=True)
        assert activation_loss(aligned, approximation,
                               rotate_covariance(covariance, spec)) == pytest.approx(
            activation_loss(weight, original_approx, covariance), abs=2e-5)


@pytest.mark.parametrize("depth", (1, 2))
def test_joint_training_optimizes_all_experts(depth):
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = torch.randn(32, 8, device=device)
    weights = [apply_butterfly(base, torch.randn(
        depth, butterfly_angle_count(8), device=device) * .3) for _ in range(3)]
    angles, metrics, history = fit_joint_butterfly(
        weights, depth=depth, steps=35, lr=.04, label="test")
    assert len(angles) == 3 and len(history) == 36
    assert metrics["alignment_butterfly_best_cosine"] > (
        metrics["alignment_butterfly_initial_cosine"] + .05)
    assert all(float(a.abs().max()) > 0 for a in angles)
    normalized = [F.normalize(w, dim=1) for w in weights]
    actual = float(butterfly_cosine_loss(normalized, torch.stack(angles)))
    assert actual == pytest.approx(metrics["alignment_butterfly_best_loss"], abs=1e-6)
    assert all(row["best_cosine"] >= history[0]["best_cosine"] for row in history)


def test_cosine_scheduler_and_best_angle_restoration():
    torch.manual_seed(77)
    weights = [torch.randn(12, 8) for _ in range(3)]
    angles, metrics, history = fit_joint_butterfly(
        weights, steps=8, lr=.05, early_stopping=False, label="scheduler")
    assert [row["step"] for row in history] == list(range(9))
    assert history[0]["learning_rate"] == pytest.approx(.05)
    assert history[-1]["learning_rate"] == pytest.approx(0., abs=1e-12)
    assert all(a["learning_rate"] >= b["learning_rate"]
               for a, b in zip(history, history[1:]))
    assert metrics["alignment_butterfly_best_step"] == max(
        range(len(history)), key=lambda index: history[index]["mean_row_cosine"])
    normalized = [F.normalize(weight, dim=1) for weight in weights]
    actual = float(butterfly_cosine_loss(normalized, torch.stack(angles)))
    assert actual == pytest.approx(min(row["loss"] for row in history), abs=1e-6)
    assert all(angle.dtype == torch.float32 for angle in angles)


def test_early_stopping_patience_and_disabled_study_snapshots():
    torch.manual_seed(78)
    weights = [torch.randn(8, 8) for _ in range(3)]
    snapshots = []
    angles, metrics, history = fit_joint_butterfly(
        weights, steps=12, patience=3, improvement_tol=2.,
        snapshot_steps=(0, 3, 12),
        snapshot_callback=lambda step, state, elapsed: snapshots.append(step))
    assert metrics["alignment_butterfly_stopped_early"]
    assert history[-1]["step"] == 3
    assert snapshots == [0, 3]
    assert metrics["alignment_butterfly_best_step"] <= 3
    _, metrics, history = fit_joint_butterfly(
        weights, steps=12, patience=3, improvement_tol=2., early_stopping=False,
        snapshot_steps=(0, 3, 12),
        snapshot_callback=lambda step, state, elapsed: snapshots.append(step))
    assert not metrics["alignment_butterfly_stopped_early"]
    assert history[-1]["step"] == 12
    assert snapshots[-3:] == [0, 3, 12]


@pytest.mark.parametrize("dimension", (8, 1408, 2048))
@pytest.mark.parametrize("depth", (1, 2))
def test_batched_rotation_and_frobenius_objective_parity(dimension, depth):
    torch.manual_seed(dimension + depth)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = torch.randn(3, 6, dimension, device=device)
    normalized = F.normalize(weights, dim=-1)
    angles = torch.randn(3, depth, butterfly_angle_count(dimension),
                         device=device) * .02
    actual = apply_butterfly_batch(normalized, angles)
    expected = torch.stack([apply_butterfly(normalized[i], angles[i])
                            for i in range(3)])
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    old_cosine = 1. - float(butterfly_cosine_loss(list(normalized), angles))
    assert float(_frobenius_cosine(actual)) == pytest.approx(old_cosine, abs=2e-6)
    torch.testing.assert_close(apply_butterfly_batch(actual, angles, inverse=True),
                               normalized, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("depth", (1, 2))
def test_coordinate_ascent_monotone_best_state_and_checkpoint(tmp_path, depth):
    torch.manual_seed(140 + depth)
    base = torch.randn(24, 8)
    weights = [apply_butterfly(base, torch.randn(
        depth, butterfly_angle_count(8)) * .2) for _ in range(3)]
    angles, metrics, history = fit_joint_butterfly(
        weights, depth=depth, optimizer="coordinate", max_sweeps=12,
        sweep_tol=0., label="coordinate", profile=True)
    assert len(history) == 13
    assert all(history[i + 1]["mean_row_cosine"] >=
               history[i]["mean_row_cosine"] - 1e-6 for i in range(12))
    assert history[-1]["mean_row_cosine"] > history[0]["mean_row_cosine"] + .01
    assert metrics["alignment_butterfly_optimizer"] == "coordinate"
    assert metrics["butterfly_coordinate_update_seconds"] > 0
    normalized = [F.normalize(w, dim=1) for w in weights]
    actual = float(butterfly_cosine_loss(normalized, torch.stack(angles)))
    assert actual == pytest.approx(metrics["alignment_butterfly_best_loss"], abs=2e-6)
    path = tmp_path / "coordinate.pt"
    torch.save(angles, path)
    loaded = torch.load(path, weights_only=True)
    for before, after in zip(angles, loaded):
        torch.testing.assert_close(before, after)
        transformed = apply_butterfly(weights[0], after)
        torch.testing.assert_close(apply_butterfly(transformed, after, inverse=True),
                                   weights[0], atol=2e-5, rtol=2e-5)


def test_coordinate_conditional_angle_matches_atan2():
    torch.manual_seed(190)
    weights = [torch.randn(12, 2) for _ in range(2)]
    source, target = [F.normalize(weight, dim=1) for weight in weights]
    alpha = (source[:, 0] * target[:, 0] +
             source[:, 1] * target[:, 1]).sum()
    beta = (source[:, 0] * target[:, 1] -
            source[:, 1] * target[:, 0]).sum()
    expected = torch.atan2(beta, alpha)
    angles, _, history = fit_joint_butterfly(
        weights, optimizer="coordinate", max_sweeps=1, sweep_tol=0.)
    torch.testing.assert_close(angles[0][0, 0], expected, atol=1e-6, rtol=1e-6)
    assert history[1]["mean_row_cosine"] >= history[0]["mean_row_cosine"]


@pytest.mark.parametrize("depth", (1, 2))
def test_coordinate_truncated_down_updates_all_experts(depth):
    torch.manual_seed(192 + depth)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = [torch.randn(10, 1408, device=device) for _ in range(3)]
    angles, metrics, history = fit_joint_butterfly(
        weights, depth=depth, optimizer="coordinate", max_sweeps=3,
        sweep_tol=0.)
    assert all(torch.count_nonzero(angle).item() > 0 for angle in angles)
    assert history[-1]["mean_row_cosine"] >= history[0]["mean_row_cosine"] - 1e-6
    assert metrics["alignment_butterfly_angle_count"] == depth * 7104


def test_coordinate_compression_profile_and_checkpoint(tmp_path):
    torch.manual_seed(191)
    cfg = config(("E",))
    cfg.update(group_size=3, pairing="similarity", alignment="butterfly",
               butterfly_depth=1, butterfly_optimizer="coordinate",
               butterfly_max_sweeps=2, butterfly_sweep_tol=0.,
               butterfly_steps=2, butterfly_lr=.01)
    profile = {}
    _, factor, refined, _, _ = compress_layer(
        TinyModel().model.layers[0].mlp, 0, calibration(), cfg, {}, calibration(),
        profile=profile)
    for key in ("butterfly_coordinate_update_seconds", "alignment_diagnostics_seconds",
                "covariance_transformation_seconds", "activation_aware_residual_svd_seconds",
                "bit_refinement_seconds", "residual_reoptimization_seconds",
                "alignment_seconds"):
        assert key in profile and profile[key] >= 0
    (tmp_path / "manifest.json").write_text(json.dumps(cfg))
    torch.save(refined[3], tmp_path / "base_E_r3_layer_0.pt")
    torch.save(factor["E"][3], tmp_path / "factor_E_r3_layer_0.pt")
    model = TinyModel()
    load_checkpoint(model, tmp_path, "E", "reference", rank=3)
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    assert torch.isfinite(model.model.layers[0].mlp._compact_experts[0](x)).all()


def test_alignment_study_no_compression_and_resume(tmp_path):
    output = tmp_path / "study"
    output.mkdir()
    common = ["--mode", "alignment-study", "--model-path", str(tmp_path / "model"),
              "--output-dir", str(output), "--layers", "0", "--group-size", "3",
              "--pairing", "similarity", "--butterfly-steps", "2",
              "--study-depths", "1", "--study-lrs", "0.001,0.01"]
    args = runner.arguments(common)
    torch.manual_seed(79)
    model = TinyModel()
    runner.alignment_study(args, model, [0])
    data = json.loads((output / "summary.json").read_text())
    assert len(data["configurations"]) == 2
    assert {row["step"] for row in data["snapshots"]} == {0, 2}
    assert len(list((output / "study_groups").rglob("group_*.json"))) == 12
    assert len((output / "history.csv").read_text().splitlines()) == 37
    assert not (output / "checkpoint").exists()
    for projection in ("gate", "up", "down"):
        for group_id in (0, 1):
            first = json.loads((output / "study_groups" / "layer_0" / projection /
                                "depth_1" / "lr_0.001" / f"group_{group_id}.json").read_text())
            second = json.loads((output / "study_groups" / "layer_0" / projection /
                                 "depth_1" / "lr_0.01" / f"group_{group_id}.json").read_text())
            assert first["members"] == second["members"]
            for field in ("matrix_cosine", "mean_row_cosine", "pairwise_bit_agreement",
                          "majority_bit_preservation"):
                assert first["snapshots"][0][field] == pytest.approx(
                    second["snapshots"][0][field])
    resumed = runner.arguments([*common, "--resume"])
    runner.alignment_study(resumed, model, [0])
    assert json.loads((output / "summary.json").read_text()) == data
    changed = runner.arguments([*common, "--resume", "--study-lrs", "0.05"])
    with pytest.raises(ValueError, match="manifest"):
        runner.alignment_study(changed, model, [0])


def test_alignment_comparison_smoke_and_resume(tmp_path):
    torch.manual_seed(180)
    output = tmp_path / "comparison"
    model = TinyModel()
    common = ["--mode", "alignment-compare", "--model-path", str(tmp_path / "model"),
              "--output-dir", str(output), "--layers", "0", "--group-size", "3",
              "--butterfly-steps", "2", "--butterfly-max-sweeps", "2",
              "--study-depths", "1", "--study-lrs", "0.01", "--profile"]
    runner.alignment_compare(runner.arguments(common), model, [0])
    summary = json.loads((output / "summary.json").read_text())
    assert {row["method"] for row in summary["configurations"]} == {
        "legacy-adam", "adam", "coordinate"}
    assert len(list((output / "groups").rglob("group_*.json"))) == 18
    assert (output / "cosine_vs_runtime.png").is_file()
    assert (output / "agreement_vs_runtime.png").is_file()
    assert not (output / "checkpoint").exists()
    runner.alignment_compare(runner.arguments([*common, "--resume"]), model, [0])
    assert json.loads((output / "summary.json").read_text()) == summary


@pytest.mark.parametrize("depth", (1, 2))
def test_case_e_checkpoint_reload_and_backends(tmp_path, depth):
    torch.manual_seed(4)
    source = TinyModel()
    cfg = config(("E",))
    cfg.update(group_size=3, pairing="similarity", alignment="butterfly",
               butterfly_depth=depth, butterfly_steps=3, butterfly_lr=.01)
    history = {}
    _, factor, refined, rows, _ = compress_layer(
        source.model.layers[0].mlp, 0, calibration(), cfg, {}, calibration(),
        alignment_history=history)
    assert len(history) == 6
    assert len([r for r in rows if r["case"] == "E"]) == 18
    for part in refined[3]["projections"].values():
        assert len(part["rotations"]) == 6
        assert all(set(item) == {"type", "angles"}
                   for item in part["rotations"].values())
        assert all(item["angles"].dtype == torch.float32
                   for item in part["rotations"].values())
    (tmp_path / "manifest.json").write_text(json.dumps(cfg))
    torch.save(refined[3], tmp_path / "base_E_r3_layer_0.pt")
    torch.save(factor["E"][3], tmp_path / "factor_E_r3_layer_0.pt")
    size = checkpoint_sizes(tmp_path, cfg, "E", 3)
    assert size["alignment_parameter_count"] > 0
    assert size["alignment_bytes"] == 4 * size["alignment_parameter_count"]
    reference = TinyModel()
    load_checkpoint(reference, tmp_path, "E", "reference", rank=3)
    reloaded = TinyModel()
    load_checkpoint(reloaded, tmp_path, "E", "reference", rank=3)
    for first, second in zip(reference.model.layers[0].mlp._compact_experts,
                             reloaded.model.layers[0].mlp._compact_experts):
        x = torch.randn(2, 8, dtype=torch.bfloat16)
        torch.testing.assert_close(first(x), second(x))
        assert set(first.rotations) == {"gate", "up", "down"}
        assert all(isinstance(item, ButterflyRotation)
                   for item in first.rotations.values())
    if torch.cuda.is_available():
        accelerated = TinyModel().cuda()
        baseline = TinyModel().cuda()
        load_checkpoint(accelerated, tmp_path, "E", "triton", rank=3)
        load_checkpoint(baseline, tmp_path, "E", "reference", rank=3)
        x = torch.randn(3, 8, dtype=torch.bfloat16, device="cuda")
        for first, second in zip(accelerated.model.layers[0].mlp._compact_experts,
                                 baseline.model.layers[0].mlp._compact_experts):
            torch.testing.assert_close(first(x), second(x), atol=.08, rtol=.08)


def test_grouping_is_fixed_before_alignment():
    torch.manual_seed(123)
    source = TinyModel()
    base_config = config(("E",))
    base_config.update(group_size=3, pairing="similarity")
    aligned_config = {**base_config, "alignment": "butterfly",
                      "butterfly_depth": 1, "butterfly_steps": 1,
                      "butterfly_lr": .01}
    _, _, baseline, _, _ = compress_layer(
        copy.deepcopy(source).model.layers[0].mlp, 0, calibration(),
        base_config, {}, calibration())
    _, _, aligned, _, _ = compress_layer(
        copy.deepcopy(source).model.layers[0].mlp, 0, calibration(),
        aligned_config, {}, calibration())
    for key in ("gate", "up", "down"):
        assert (baseline[3]["projections"][key]["groups"] ==
                aligned[3]["projections"][key]["groups"])


def test_cli_and_manifest_isolation(tmp_path):
    defaults = runner.arguments(["--mode", "compress", "--cases", "E",
                                 "--alignment", "butterfly"])
    assert (defaults.butterfly_steps, defaults.butterfly_lr,
            defaults.butterfly_patience, defaults.butterfly_improvement_tol,
            defaults.butterfly_early_stopping) == (700, .01, 50, 1e-5, True)
    args = runner.arguments([
        "--mode", "compress", "--cases", "E", "--group-size", "3",
        "--alignment", "butterfly", "--butterfly-depth", "2",
        "--butterfly-steps", "20", "--butterfly-lr", ".02",
        "--output-dir", str(tmp_path)])
    cfg = runner._config(args, [0])
    assert cfg["alignment"] == "butterfly"
    assert (cfg["butterfly_depth"], cfg["butterfly_steps"], cfg["butterfly_lr"]) == (
        2, 20, .02)
    assert cfg["butterfly_patience"] == 50
    assert cfg["butterfly_improvement_tol"] == 1e-5
    assert cfg["butterfly_early_stopping"] is True
    assert cfg["butterfly_scheduler"] == "CosineAnnealingLR"
    assert cfg["butterfly_optimizer"] == "adam"
    coordinate = runner.arguments([
        "--mode", "compress", "--cases", "E", "--group-size", "3",
        "--alignment", "butterfly", "--butterfly-optimizer", "coordinate",
        "--butterfly-max-sweeps", "25"])
    coordinate_cfg = runner._config(coordinate, [0])
    assert coordinate_cfg["butterfly_optimizer"] == "coordinate"
    assert coordinate_cfg["butterfly_max_sweeps"] == 25
    assert coordinate_cfg != cfg
    assert cfg != runner._config(runner.arguments([
        "--mode", "compress", "--cases", "E", "--group-size", "3",
        "--alignment", "True", "--output-dir", str(tmp_path)]), [0])
    assert cfg != runner._config(runner.arguments([
        "--mode", "compress", "--cases", "E", "--group-size", "3",
        "--alignment", "False", "--output-dir", str(tmp_path)]), [0])
    with pytest.raises(SystemExit):
        runner.arguments(["--mode", "compress", "--cases", "E", "--group-size", "3",
                          "--alignment", "butterfly", "--butterfly-depth", "3"])


def test_compress_eval_report_smoke(tmp_path, monkeypatch):
    output = tmp_path / "run"
    cache = tmp_path / "cache"
    cache.mkdir()
    cal = calibration()
    torch.save(cal, cache / "calibration_layer_0.pt")
    torch.save(cal, cache / "heldout_layer_0.pt")
    first = tmp_path / "calibration.jsonl"
    second = tmp_path / "heldout.jsonl"
    first.write_text('{"text":"calibration"}\n')
    second.write_text('{"text":"heldout"}\n')
    common = ["--model-path", str(tmp_path / "model"),
              "--output-dir", str(output), "--cache-dir", str(cache),
              "--calibration-jsonl", str(first), "--heldout-jsonl", str(second),
              "--layers", "0", "--group-size", "3", "--rank", "2",
              "--cases", "E", "--alignment", "butterfly",
              "--butterfly-depth", "1", "--butterfly-steps", "2",
              "--backend", "reference"]
    args = runner.arguments(["--mode", "compress", *common])
    runner.atomic_json(cache / "calibration_manifest.json", runner._cache_source(args, [0]))
    runner.compress(args, TinyModel(), [0])
    root = output / "checkpoint"
    assert (root / "alignment_history_layer_0.json").is_file()
    assert len(json.loads((root / "alignment_history_layer_0.json").read_text())) == 6
    assert not (root / "base_A_layer_0.pt").exists()
    assert (output / "analysis_summary.json").exists()
    assert (output / "plots" / "cumulative_energy.png").exists()
    monkeypatch.setattr(runner, "evaluate_fewshot", lambda *args, **kwargs: {"results": {}})
    monkeypatch.setattr(runner, "report_eval_summary", lambda *args, **kwargs:
                        {"avg": .5, "avg_norm": .4,
                         "tasks": [("arc_easy", .5, .4)]})
    eval_args = runner.arguments(["--mode", "eval", "--case", "E", *common])
    runner.evaluate(eval_args, TinyModel(), None, [0])
    assert runner.completed_eval_matches(eval_args, "E", 2)
    assert (output / "E" / "rank_2" / "eval_metrics.json").is_file()
    changed = runner.arguments(["--mode", "eval", "--case", "E", *common,
                                "--butterfly-depth", "2"])
    with pytest.raises(ValueError, match="alignment flags"):
        runner.main(["--mode", "eval", "--case", "E", *common,
                     "--butterfly-depth", "2"])
    with pytest.raises(ValueError, match="alignment flags"):
        runner.main(["--mode", "eval", "--case", "E", *common,
                     "--butterfly-patience", "25"])
    with pytest.raises(ValueError, match="alignment flags"):
        runner.main(["--mode", "eval", "--case", "E", *common,
                     "--butterfly-improvement-tol", "0.001"])
    with pytest.raises(ValueError, match="alignment flags"):
        runner.main(["--mode", "eval", "--case", "E", *common,
                     "--no-butterfly-early-stopping"])
    with pytest.raises(ValueError, match="alignment flags"):
        runner.main(["--mode", "eval", "--case", "E", *common,
                     "--butterfly-optimizer", "coordinate"])
