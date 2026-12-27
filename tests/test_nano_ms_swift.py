"""Offline regression tests for the Nano ms-swift data path."""
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples/ms_swift"))
try:
    import nano_data
    import train as recipe
finally:
    sys.path.pop(0)


def write_rows(folder, *rows):
    path = folder / "examples.jsonl"
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    return path


def test_manifest_relative_paths_and_overlap(tmp_path, monkeypatch):
    folder = tmp_path / "my recordings"
    folder.mkdir()
    for name in ["one.wav", "copy.wav"]:
        sf.write(folder / name, np.arange(4000) / 8000, 16000)
    path = write_rows(folder, {"audio": "one.wav", "text": " 你好！ "})
    monkeypatch.chdir(tmp_path)
    train = nano_data.read_split(path)
    assert train[0]["audios"] == [str(folder / "one.wav")]
    assert train[0]["messages"] == [
        {"role": "user", "content": "<audio>"}, {"role": "assistant", "content": "你好！"},
    ]
    native = {"messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "语音转写：<|startofspeech|>!copy.wav<|endofspeech|>"},
        {"role": "assistant", "content": "你好！"},
    ]}
    validation = nano_data.read_split(write_rows(folder, native))
    with pytest.raises(ValueError, match="share audio"):
        nano_data.check_splits(train, validation)


@pytest.mark.parametrize("text", ["", "  ", None, 42, "<|im_end|>", "extra<audio>"])
def test_refuse_invalid_transcripts(text):
    with pytest.raises(ValueError):
        nano_data.training_row("a.wav", text)


@pytest.mark.parametrize("item", [
    {"audio": "https://example.invalid/voice.wav", "text": "no remote access"},
    {"audio": "missing.wav", "text": "missing"},
    {"messages": []},
    {"messages": [{"role": "user", "content": "two files"}, {"role": "assistant", "content": "a"}]},
])
def test_invalid_data_fails_before_training(tmp_path, item):
    path = write_rows(tmp_path, item)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=r"examples.jsonl:1:"):
        recipe.main(["--train", path.as_posix(), "--validation", path.as_posix(), "--output", str(out)])
    assert not out.exists()


@pytest.mark.parametrize("rate,frames,channels", [(8000, 4000, 1), (16000, 100, 1), (16000, 3200, 2),
                                                   (16000, 480001, 1)])
def test_bad_audio_is_not_silently_trimmed(tmp_path, rate, frames, channels):
    path = tmp_path / "sample.wav"
    sf.write(path, np.zeros((frames, channels)), rate)
    with pytest.raises(ValueError, match="16000"):
        nano_data.read_audio(path)


def test_download_is_verified(tmp_path, monkeypatch):
    from io import BytesIO
    monkeypatch.setattr(nano_data, "urlopen", lambda *a, **kw: BytesIO(b"invalid"))
    with pytest.raises(ValueError, match="recording changed"):
        nano_data.demo_split("train", tmp_path)
    assert not list(tmp_path.glob("*.wav"))


def test_only_language_attention_is_adapted():
    pattern = re.compile(recipe.TARGET)
    assert pattern.fullmatch("model.language_model.layers.27.self_attn.q_proj")
    assert pattern.fullmatch("model.language_model.layers.0.self_attn.v_proj")
    assert not pattern.fullmatch("model.language_model.layers.0.self_attn.k_proj")
    for branch in ["audio_tower", "multi_modal_projector"]:
        assert not pattern.fullmatch(f"model.{branch}.layers.0.self_attn.q_proj")


def test_output_is_never_reused(tmp_path):
    with pytest.raises(SystemExit):
        recipe.main(["--output", str(tmp_path)])
    with pytest.raises(SystemExit):
        recipe.main(["--output", str(tmp_path / "run"), "--train", "train.jsonl"])
    assert not (tmp_path / "run").exists()


def test_reloading_requires_the_final_step(tmp_path):
    (tmp_path / "logging.jsonl").write_text('{"global_step": 4}\n')
    for step in [2, 4]:
        if step == 4:
            with pytest.raises(RuntimeError, match="checkpoint-4"):
                recipe.final_adapter(tmp_path)
        folder = tmp_path / f"checkpoint-{step}"
        folder.mkdir()
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            (folder / name).touch()
    assert recipe.final_adapter(tmp_path) == tmp_path / "checkpoint-4"


@pytest.mark.parametrize("offline", [True, False])
def test_cached_revision_respects_offline_mode(tmp_path, monkeypatch, offline):
    from types import SimpleNamespace
    from unittest.mock import Mock

    (tmp_path / "config.json").write_text('{"model_type":"fun_asr_nano"}')
    download = Mock(return_value=str(tmp_path))
    hub = SimpleNamespace(constants=SimpleNamespace(HF_HUB_OFFLINE=offline), snapshot_download=download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    assert nano_data.checkpoint(None) == tmp_path
    download.assert_called_once_with(nano_data.MODEL_ID, revision=nano_data.REVISION,
                                     token=False, local_files_only=offline)
    assert nano_data.checkpoint(tmp_path) == tmp_path
    download.assert_called_once()
