"""Offline-only GPA keeps sketch fitting aligned and inference unrotated."""

import copy
import csv
import json

import pytest
import torch

from rescode.qjl.activation_bundle_model import (
    activation_loss, checkpoint_sizes, compress_layer, install_layer,
    load_checkpoint, regularized_roots, svd_factors, unscaled_base,
)
from rescode.qjl.base_bundle_model import BundledBaseExpert
from rescode.qjl.codebook_model import bank_for
from rescode.qjl.core import unpack_signs
from test_activation_bundle import TinyModel, calibration, config


@pytest.mark.parametrize("block_size", [2, 16])
def test_offline_gpa_preserves_refined_base_and_uses_original_covariance(
        block_size, tmp_path, monkeypatch):
    torch.manual_seed(47)
    source = TinyModel()
    original = copy.deepcopy(source)
    aligned = copy.deepcopy(source)
    cfg = config(("E",))
    cfg.update(group_size=3, pairing="random", alignment=True,
               alignment_block_size=block_size, diagnostics="minimal")
    offline_cfg = dict(cfg, offline_gpa=True)
    cal = calibration()
    _, _, gpa_base, _, _ = compress_layer(aligned.model.layers[0].mlp, 0, cal,
                                         cfg, {}, cal)
    _, offline_factor, offline_base, records, spectra = compress_layer(
        source.model.layers[0].mlp, 0, cal, offline_cfg, {}, cal)
    for key, part in offline_base[3]["projections"].items():
        reference = gpa_base[3]["projections"][key]
        assert "rotations" not in part
        assert part["groups"] == reference["groups"]
        for group_id in part["sketches"]:
            torch.testing.assert_close(part["sketches"][group_id],
                                       reference["sketches"][group_id])
        for expert_id, scale in part["scales"].items():
            torch.testing.assert_close(scale, reference["scales"][expert_id])
            weight = getattr(original.model.layers[0].mlp.experts[expert_id],
                             key + "_proj").weight.detach().float()
            bank = bank_for({}, part["shape"][1], cfg["qjl_d_factor"],
                            cfg["projection_seed"])
            projection = bank.get(part["shape"][1], torch.device("cpu"))
            bits = unpack_signs(part["sketches"][part["group_id"][expert_id]],
                                part["d"])
            base = scale[:, None] * unscaled_base(bits, projection,
                                                 qjl_correction=False)
            residual = weight - base
            torch.testing.assert_close(base + residual, weight, atol=1e-6, rtol=1e-6)
            covariance = cal["experts"][expert_id][key]["covariance"]
            roots = regularized_roots(covariance, cfg["ridge"])
            expected_u, expected_v, _, _ = svd_factors(residual, 3, covariance,
                cfg["ridge"], roots=roots)
            pair = offline_factor["E"][3]["projections"][key][expert_id]
            torch.testing.assert_close(pair["u"], expected_u)
            torch.testing.assert_close(pair["v"], expected_v)
            row = next(row for row in records if row["projection"] == key and
                       row["expert"] == expert_id and row["case"] == "E")
            approximation = base + pair["u"].float() @ pair["v"].float()
            assert row["activation_loss"] == pytest.approx(
                activation_loss(weight, approximation, covariance), abs=1e-6)
            for label in ("aligned_residual", "rotation_correction",
                          "original_residual"):
                for kind in ("ordinary", "activation"):
                    assert f"{key}_{expert_id}_{label}_{kind}_r3" in spectra
                    assert f"{label}_{kind}_energy_rank_1024" in row
                    assert f"{label}_{kind}_rank_for_95pct" in row
                    assert f"{label}_{kind}_absolute_tail_error_rank_32" in row

    root = tmp_path / "checkpoint"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps(offline_cfg))
    torch.save(offline_base[3], root / "base_E_r3_layer_0.pt")
    torch.save(offline_factor["E"][3], root / "factor_E_r3_layer_0.pt")
    assert checkpoint_sizes(root, offline_cfg, "E", 3)["alignment_bytes"] == 0
    deployed = copy.deepcopy(original)
    load_checkpoint(deployed, root, "E", "reference", 3)
    assert all(type(expert) is BundledBaseExpert for expert in
               deployed.model.layers[0].mlp._compact_experts)
    assert all(expert.bases["gate"].bank is expert.bases["up"].bank for expert in
               deployed.model.layers[0].mlp._compact_experts)
    import rescode.qjl.activation_alignment as alignment_module
    monkeypatch.setattr(alignment_module, "right_rotate", lambda *args, **kwargs:
                        (_ for _ in ()).throw(AssertionError("rotation in inference")))
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    assert torch.isfinite(deployed.model.layers[0].mlp(x)[0]).all()


def test_full_rank_original_space_identity_fp32():
    torch.manual_seed(48)
    weight = torch.randn(7, 8)
    base = torch.randn(7, 8)
    residual = weight - base
    c = torch.randn(8, 8)
    c = c.T @ c + torch.eye(8)
    root, inverse = regularized_roots(c, 1e-4)
    left, singular, right = torch.linalg.svd(residual @ root, full_matrices=False)
    recovered = (left * singular) @ (right @ inverse)
    x = torch.randn(8, 5)
    torch.testing.assert_close(base @ x + recovered @ x, weight @ x,
                               atol=2e-5, rtol=2e-5)


def test_offline_cli_requires_gpa():
    from test_activation_bundle import runner
    args = runner.arguments(["--mode", "sweep", "--cases", "E", "--alignment",
                             "True", "--offline-gpa", "True"])
    assert args.offline_gpa
    assert not runner.arguments(["--mode", "sweep"]).offline_gpa
    with pytest.raises(SystemExit):
        runner.arguments(["--mode", "sweep", "--cases", "E",
                          "--offline-gpa", "True"])


def test_comparison_rejects_mismatched_conditions_and_base(tmp_path):
    import compare_offline_gpa as comparison
    common = dict(config(("E",)), ranks=[3])
    no_gpa = dict(common)
    gpa = dict(common, alignment=True, alignment_block_size=2)
    offline = dict(gpa, offline_gpa=True)
    manifests = {"no_gpa": no_gpa, "gpa": gpa, "offline_gpa": offline}
    assert comparison._validate(manifests) == 3
    with pytest.raises(ValueError, match="alignment_block_size"):
        comparison._validate({**manifests, "offline_gpa": dict(offline,
                                                              alignment_block_size=16)})
    with pytest.raises(ValueError, match="gpa_solver"):
        comparison._validate({**manifests, "offline_gpa": dict(offline,
                                                              gpa_solver="qr-reduced")})
    roots = [tmp_path / name for name in ("gpa", "offline")]
    for root in roots:
        (root / "checkpoint").mkdir(parents=True)
    part = {"groups": [[0, 1]], "group_id": {0: 0, 1: 0},
            "sketches": {0: torch.tensor([[1]], dtype=torch.uint8)},
            "scales": {0: torch.ones(1), 1: torch.ones(1)}}
    state = {"projections": {name: copy.deepcopy(part)
                             for name in ("gate", "up", "down")}}
    name = "base_E_r3_layer_0.pt"
    for root in roots:
        torch.save(state, root / "checkpoint" / name)
    assert comparison._check_frozen_base(*roots, [0], 3) == 6
    different = copy.deepcopy(state)
    different["projections"]["gate"]["scales"][1][0] = 2
    torch.save(different, roots[1] / "checkpoint" / name)
    with pytest.raises(ValueError, match="scale differs"):
        comparison._check_frozen_base(*roots, [0], 3)
    torch.save(dict(state, offline_gpa=True), roots[1] / "checkpoint" / name)
    no_gpa_root = tmp_path / "no_gpa"
    (no_gpa_root / "checkpoint").mkdir(parents=True)
    torch.save(state, no_gpa_root / "checkpoint" / name)
    for method, root, manifest in (("no_gpa", no_gpa_root, no_gpa),
                                   ("gpa", roots[0], gpa),
                                   ("offline_gpa", roots[1], offline)):
        for projection in state["projections"].values():
            projection["shape"] = (1, 2)
        torch.save(dict(state, **({"offline_gpa": True} if method == "offline_gpa" else {})),
                   root / "checkpoint" / name)
        factors = {"projections": {projection: {expert: {
            "u": torch.ones(1, 1), "v": torch.ones(1, 2)} for expert in (0, 1)}
            for projection in ("gate", "up", "down")}}
        if method == "offline_gpa":
            factors["offline_gpa"] = True
        torch.save(factors, root / "checkpoint" / "factor_E_r3_layer_0.pt")
        (root / "checkpoint" / "manifest.json").write_text(json.dumps(manifest))
        (root / "analysis_summary.json").write_text(json.dumps([{
            "case": "E", "rank": 3, "mean_weight_error_fro": 1.}]))
        (root / "analysis_summary_by_projection.json").write_text(json.dumps([
            {"case": "E", "rank": 3, "projection": projection,
             "mean_weight_error_fro": 1.} for projection in ("gate", "up", "down")]))
    destination = tmp_path / "comparison"
    checked = comparison.compare({"no_gpa": no_gpa_root, "gpa": roots[0],
                                  "offline_gpa": roots[1]}, destination)
    assert checked == 6
    assert len(list(csv.DictReader((destination / "comparison.csv").open()))) == 3
    assert len(list(csv.DictReader((destination / "comparison_by_projection.csv").open()))) == 9


def test_offline_compress_resume_and_eval_report(tmp_path, monkeypatch):
    from test_activation_bundle import runner
    output = tmp_path / "offline"
    cache = tmp_path / "cache"
    cache.mkdir()
    cal = calibration()
    torch.save(cal, cache / "calibration_layer_0.pt")
    torch.save(cal, cache / "heldout_layer_0.pt")
    calibration_jsonl = tmp_path / "calibration.jsonl"
    heldout_jsonl = tmp_path / "heldout.jsonl"
    calibration_jsonl.write_text('{"text":"calibration"}\n')
    heldout_jsonl.write_text('{"text":"heldout"}\n')
    common = ["--model-path", str(tmp_path / "model"), "--output-dir", str(output),
              "--cache-dir", str(cache), "--calibration-jsonl", str(calibration_jsonl),
              "--heldout-jsonl", str(heldout_jsonl), "--layers", "0", "--group-size", "3",
              "--rank", "3", "--cases", "E", "--alignment", "True",
              "--alignment-block-size", "2", "--offline-gpa", "True",
              "--diagnostics", "minimal", "--backend", "reference", "--resume"]
    args = runner.arguments(["--mode", "compress", *common])
    runner.atomic_json(cache / "calibration_manifest.json", runner._cache_source(args, [0]))
    runner.compress(args, TinyModel(), [0])
    base_path = output / "checkpoint" / "base_E_r3_layer_0.pt"
    first_mtime = base_path.stat().st_mtime_ns
    assert (output / "checkpoint" / "spectrum_layer_0.npz").exists()
    assert (output / "plots" / "offline_residual_gate_activation_spectrum.png").exists()
    runner.compress(args, TinyModel(), [0])
    assert base_path.stat().st_mtime_ns == first_mtime
    assert json.loads((output / "checkpoint" / "manifest.json").read_text())["offline_gpa"]
    monkeypatch.setattr(runner, "evaluate_fewshot", lambda *args, **kwargs:
                        {"results": {}})
    monkeypatch.setattr(runner, "report_eval_summary", lambda *args, **kwargs:
                        {"avg": .5, "avg_norm": .4, "tasks": [("arc_easy", .5, .4)]})
    eval_args = runner.arguments(["--mode", "eval", "--case", "E", *common])
    runner.evaluate(eval_args, TinyModel(), None, [0])
    assert (output / "E" / "rank_3" / "eval_metrics.json").exists()
    assert runner.completed_eval_matches(eval_args, "E", 3)
    corrupt = torch.load(base_path, map_location="cpu", weights_only=False)
    corrupt["projections"]["gate"]["rotations"] = {0: torch.eye(2).unsqueeze(0)}
    torch.save(corrupt, base_path)
    with pytest.raises(ValueError, match="cannot contain rotations"):
        runner.compress(args, TinyModel(), [0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires CUDA")
def test_offline_reference_triton_parity(monkeypatch):
    torch.manual_seed(49)
    source = TinyModel().cuda()
    cfg = config(("E",))
    cfg.update(group_size=3, pairing="random", alignment=True,
               alignment_block_size=2, offline_gpa=True, diagnostics="minimal")
    _, factors, refined, _, _ = compress_layer(source.model.layers[0].mlp,
                                                0, calibration(), cfg, {}, calibration())
    reference = copy.deepcopy(source)
    accelerated = copy.deepcopy(source)
    install_layer(reference.model.layers[0].mlp, refined[3], factors["E"][3],
                  cfg, {}, "reference")
    install_layer(accelerated.model.layers[0].mlp, refined[3], factors["E"][3],
                  cfg, {}, "triton")
    import rescode.qjl.base_bundle_model as base_module
    fused = base_module.qjl_triton_fused_gate_up
    calls = []
    def counted_fused(*args, **kwargs):
        calls.append(True)
        return fused(*args, **kwargs)
    monkeypatch.setattr(base_module, "qjl_triton_fused_gate_up", counted_fused)
    x = torch.randn(9, 8, device="cuda", dtype=torch.bfloat16)
    expected = reference.model.layers[0].mlp(x)[0]
    actual = accelerated.model.layers[0].mlp(x)[0]
    assert calls
    torch.testing.assert_close(actual.float(), expected.float(), atol=.08, rtol=.08)
