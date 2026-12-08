"""Small cached-rotation contracts; no model or GPA fitting required."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/QJL"))
import analyze_gpa_rotation_spectrum as spectrum


def synthetic_cache(root):
    root.mkdir()
    for projection in spectrum.PROJECTIONS:
        for group in range(2):
            q = torch.eye(4).repeat(2, 1, 1)
            if projection == "down":
                q[1, 0, 0] = -1  # Active 2x2 only; the final 2 dims are padding.
            else:
                q[0, 0, 0] = -1
            fingerprint = hashlib.sha256(f"0/{projection}/{group}".encode()).hexdigest()
            path = root / f"layer_0_{projection}_group_{group}_{fingerprint[:16]}.pt"
            torch.save({"fingerprint": fingerprint, "rotation": [None, q, torch.eye(4).repeat(2, 1, 1)],
                        "metrics": {}}, path)


def test_analyzes_nonanchors_and_separates_partial_blocks(tmp_path):
    cache, output = tmp_path / "cache", tmp_path / "output"
    synthetic_cache(cache)
    before = {p.name: p.stat().st_mtime_ns for p in cache.glob("*.pt")}
    rows, summary = spectrum.analyze_cache(
        cache, output, [0], list(spectrum.PROJECTIONS), [16, 32, 64, 128],
        input_dims={"gate": 8, "up": 8, "down": 6}, expected_experts=6,
        device="cpu")
    assert len(rows) == 24
    assert len([r for r in rows if r["block_type"] == "partial"]) == 4
    assert all(r["dimension"] == 2 for r in rows if r["block_type"] == "partial")
    assert {r["non_anchor_slot"] for r in rows} == {1, 2}
    assert len(summary) == 4  # Gate/Up full; Down full and partial.
    assert {r["block_type"] for r in summary} == {"full", "partial"}
    assert any(r["zero_energy"] for r in rows)
    for row in rows:
        if row["zero_energy"]:
            assert row["rank95"] == 0
            assert row["energy_rank_16"] == 0
        else:
            assert row["energy_rank_16"] == pytest.approx(1.)
    npz = np.load(output / "singular_values.npz")
    assert npz["full_singular_values"].shape == (20, 4)
    assert npz["partial_singular_values"].shape == (4, 2)
    assert (output / "per_block_metrics.csv").is_file()
    assert (output / "layer_projection_summary.csv").is_file()
    assert len(list((output / "plots").glob("*.png"))) == 12
    assert len(list((output / "plots").glob("*.pdf"))) == 12
    assert before == {p.name: p.stat().st_mtime_ns for p in cache.glob("*.pt")}


def test_energy_and_identity_exception():
    metrics, cumulative = spectrum.spectrum_metrics(np.array([3., 2., 1., 0.]), [1, 2, 4])
    assert np.all(np.diff(cumulative) >= 0)
    assert cumulative[-1] == pytest.approx(1.)
    assert metrics["energy_rank_4"] == pytest.approx(1.)
    zero, curve = spectrum.spectrum_metrics(np.zeros(4), [1, 4])
    assert zero["zero_energy"] and zero["rank90"] == zero["rank95"] == zero["rank99"] == 0
    assert np.array_equal(curve, np.zeros(4))


def test_olmoe_cache_architecture_supplies_dimensions_and_expert_count(tmp_path):
    cache, output = tmp_path / "cache", tmp_path / "output"
    synthetic_cache(cache)
    architecture = {"model_type": "olmoe", "num_layers": 1, "num_experts": 6,
                    "projection_shapes": {"gate": [6, 8], "up": [6, 8], "down": [8, 6]}}
    for path in cache.glob("*.pt"):
        payload = torch.load(path, weights_only=False)
        payload["architecture"] = architecture
        torch.save(payload, path)
    assert spectrum.cache_architecture(cache) == architecture
    rows, _ = spectrum.analyze_cache(cache, output, [0], list(spectrum.PROJECTIONS),
                                     [16, 32, 64, 128], device="cpu")
    assert len(rows) == 24
    assert {row["dimension"] for row in rows if row["block_type"] == "partial"} == {2}
    assert spectrum.parse_selection("0", range(architecture["num_layers"])) == [0]


def test_rejects_missing_duplicate_and_invalid_padding(tmp_path):
    cache = tmp_path / "cache"
    synthetic_cache(cache)
    files, group_size = spectrum.inventory(cache, [0], list(spectrum.PROJECTIONS), 6)
    down = files[(0, "down", 0)][0]
    payload = torch.load(down, map_location="cpu", weights_only=False)
    payload["rotation"][1][-1, 3, 2] = .1
    torch.save(payload, down)
    with pytest.raises(ValueError, match="padding"):
        spectrum.checked_rotations(down, files[(0, "down", 0)][1], group_size, 6)
    payload["rotation"][1][-1, 3, 2] = 0
    payload["rotation"][1] = payload["rotation"][1].bfloat16()
    torch.save(payload, down)
    with pytest.raises(ValueError, match="FP32"):
        spectrum.checked_rotations(down, files[(0, "down", 0)][1], group_size, 6)
    down.unlink()
    with pytest.raises(ValueError, match="missing"):
        spectrum.inventory(cache, [0], list(spectrum.PROJECTIONS), 6)
    original = files[(0, "gate", 0)][0]
    duplicate = cache / "layer_0_gate_group_0_ffffffffffffffff.pt"
    duplicate.write_bytes(original.read_bytes())
    with pytest.raises(ValueError, match="duplicate"):
        spectrum.inventory(cache, [0], list(spectrum.PROJECTIONS), 6)
