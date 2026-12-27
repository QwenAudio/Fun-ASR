"""Audio input regressions for the local FunASRNano implementation."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import model


def load_speech(*audio, **kwargs):
    prompts = [("<|startofspeech|>!!<|endofspeech|>", item) for item in audio]
    contents = {"system": [""] * len(audio), "user": prompts, "assistant": [""] * len(audio)}
    return load_contents(contents, **kwargs)


def load_contents(contents, **kwargs):
    frontend = SimpleNamespace(fs=16000, frame_shift=10, lfr_n=1)
    tokenizer = SimpleNamespace(encode=lambda text: [1])
    return model.FunASRNano.data_load_speech(
        SimpleNamespace(use_low_frame_rate=False),
        contents,
        tokenizer,
        frontend,
        meta_data={},
        **kwargs,
    )


@pytest.mark.parametrize("options", [{}, {"fs": 16000}, {"fs": 48000, "audio_fs": 8000}])
def test_audio_loader_uses_frontend_rate_once(monkeypatch, options):
    # VAD passes fs along with the segment. The frontend owns the target rate.
    audio = torch.zeros(1600)
    seen = []

    def load(segment, *, fs, **other):
        assert segment is audio
        seen.append((fs, other))
        return segment

    def features(data, **kwargs):
        assert data is audio
        return torch.ones(1, 10, 4), torch.tensor([10])

    monkeypatch.setattr(model, "load_audio_text_image_video", load)
    monkeypatch.setattr(model, "extract_fbank", features)
    result = load_speech(audio, **options)
    assert seen == [(16000, {"audio_fs": options.get("audio_fs", 16000)})]
    assert result["speech"].shape == (1, 10, 4)


@pytest.mark.parametrize("fail_at", [0, 1])
def test_audio_error_stops_before_using_missing_or_previous_data(monkeypatch, fail_at):
    error = OSError("could not read segment")
    seen = []

    def load(segment, **kwargs):
        if segment == fail_at:
            raise error
        return segment

    def features(data, **kwargs):
        seen.append(data)
        return torch.ones(1, 10, 4), torch.tensor([10])

    monkeypatch.setattr(model, "load_audio_text_image_video", load)
    monkeypatch.setattr(model, "extract_fbank", features)
    with pytest.raises(OSError) as caught:
        load_speech(0, 1)
    assert caught.value is error
    assert seen == list(range(fail_at))


@pytest.mark.parametrize("kind", ["numpy", "tensor", "soundfile"])
def test_generate_resamples_in_memory_audio(monkeypatch, kind):
    # 100 ms at 8 kHz must still be 100 ms at the frontend's 16 kHz.
    samples = np.zeros(800, dtype=np.float64 if kind == "soundfile" else np.float32)
    if kind == "tensor":
        samples = torch.from_numpy(samples)
    nano = object.__new__(model.FunASRNano)
    contents = nano.data_template(nano.generate_chatml("prompt", samples))
    seen = []

    def features(data, **kwargs):
        seen.append((len(data), data.dtype))
        return torch.ones(1, 10, 4), torch.tensor([10])

    monkeypatch.setattr(model, "extract_fbank", features)
    load_contents(contents, fs=8000)
    assert seen == [(1600, torch.float32)]


@pytest.mark.parametrize("path", [Path("语音.wav"), "!sample.wav"])
def test_generate_keeps_audio_path(monkeypatch, path):
    nano = object.__new__(model.FunASRNano)
    contents = nano.data_template(nano.generate_chatml("prompt", path))
    seen = []

    def load(source, **kwargs):
        seen.append(source)
        return torch.zeros(1600)

    def features(data, **kwargs):
        return torch.ones(1, 10, 4), torch.tensor([10])

    monkeypatch.setattr(model, "load_audio_text_image_video", load)
    monkeypatch.setattr(model, "extract_fbank", features)
    load_contents(contents)
    assert seen == [str(path)]
