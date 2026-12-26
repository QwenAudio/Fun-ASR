"""Exercise the cumulative audio example without a model checkpoint."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf


@pytest.mark.parametrize("frames", [11519, 11520, 23040, 23041, 34560])
def test_each_audio_prefix_is_decoded_once(tmp_path, frames, monkeypatch):
    example = tmp_path / "example"
    example.mkdir()
    # Use lossless PCM at the demo's fixed path so the frame count is exact.
    sf.write(example / "zh.mp3", np.zeros(frames), 16000, format="WAV")
    model = Mock()
    model.inference.return_value = [[{"text": "prefix12345"}]]
    tokenizer = SimpleNamespace(encode=list, decode="".join)
    nano = Mock()
    nano.from_pretrained.return_value = model, {"model_path": str(tmp_path), "tokenizer": tokenizer}

    monkeypatch.setitem(sys.modules, "model", SimpleNamespace(FunASRNano=nano))
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "demo2.py"), run_name="__main__")

    # The initial file inference is separate from the cumulative prefix loop.
    calls = model.inference.call_args_list[1:]
    expected = list(range(11520, frames, 11520)) + [frames]
    assert [call.args[0][0].numel() for call in calls] == expected
    assert [call.kwargs["prev_text"] for call in calls] == [""] + ["prefix"] * (len(expected) - 1)
