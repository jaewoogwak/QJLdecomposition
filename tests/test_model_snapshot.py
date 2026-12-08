"""Default Qwen snapshot recovery without downloading model weights in tests."""

import json
from pathlib import Path

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/QJL"))
import run_base_bundling as runner


def _write_snapshot(path, *, shard=True):
    path.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        (path / name).write_text("{}")
    (path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"x": "model-00001-of-00001.safetensors"}}))
    if shard:
        (path / "model-00001-of-00001.safetensors").write_bytes(b"snapshot")


def test_default_snapshot_downloads_missing_shard_and_reuses_complete(tmp_path, monkeypatch):
    source = tmp_path / "Qwen1.5-MoE-A2.7B-Chat"
    _write_snapshot(source, shard=False)
    monkeypatch.setattr(runner, "DEFAULT_MODEL_PATH", source)
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        (source / "model-00001-of-00001.safetensors").write_bytes(b"snapshot")
        return str(source)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    assert runner.ensure_model_snapshot(source) == source
    assert calls[0]["repo_id"] == "Qwen/Qwen1.5-MoE-A2.7B-Chat"
    assert calls[0]["revision"] == "ec052fda178e241c7c443468d2fa1db6618996be"
    assert runner.ensure_model_snapshot(source) == source
    assert len(calls) == 1


def test_custom_missing_snapshot_does_not_download(tmp_path, monkeypatch):
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kwargs:
                        pytest.fail("unexpected download"))
    with pytest.raises(FileNotFoundError, match="model snapshot incomplete"):
        runner.ensure_model_snapshot(tmp_path / "custom-model")


@pytest.mark.parametrize("name", ["OLMoE-1B-7B-0125", "OLMoE-1B-7B-0125-Instruct"])
def test_known_olmoe_snapshot_downloads_only_when_missing(tmp_path, monkeypatch, name):
    source = tmp_path / name
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        _write_snapshot(source)
        return str(source)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    assert runner.ensure_model_snapshot(source) == source
    assert calls[0]["repo_id"] == "allenai/" + name
    assert runner.ensure_model_snapshot(source) == source
    assert len(calls) == 1


def test_single_safetensors_snapshot_is_valid(tmp_path):
    source = tmp_path / "OLMoE-1B-7B-0125"
    source.mkdir()
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        (source / name).write_text("{}")
    (source / "model.safetensors").write_bytes(b"snapshot")
    assert runner._missing_snapshot_files(source) == []


def test_invalid_index_is_recovered_at_default_path(tmp_path, monkeypatch):
    source = tmp_path / "Qwen1.5-MoE-A2.7B-Chat"
    _write_snapshot(source)
    (source / "model.safetensors.index.json").write_text("invalid")
    monkeypatch.setattr(runner, "DEFAULT_MODEL_PATH", source)

    def download(**kwargs):
        _write_snapshot(source)
        return str(source)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    assert runner.ensure_model_snapshot(source) == source
