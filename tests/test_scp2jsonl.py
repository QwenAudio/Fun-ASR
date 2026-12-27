"""Exercise the converter without downloading the Qwen tokenizer."""

import json
import runpy
import sys
import wave
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest


@pytest.fixture
def open_url(monkeypatch):
    opener = Mock()
    monkeypatch.setattr("urllib.request.urlopen", opener)
    return opener


@pytest.fixture
def convert(tmp_path, monkeypatch, open_url):
    tokenizer = Mock()
    tokenizer.from_pretrained.return_value.tokenize.side_effect = str.split
    modules = {
        "hydra": Mock(main=lambda **kwargs: lambda fn: fn),
        "modelscope": Mock(AutoTokenizer=tokenizer),
        "omegaconf": Mock(DictConfig=dict, ListConfig=list),
        "tqdm": MagicMock(),
    }
    # Restore only these stubs, keeping any native modules imported by SoundFile.
    with monkeypatch.context() as stubs:
        for name, module in modules.items():
            stubs.setitem(sys.modules, name, module)
        main = runpy.run_path(str(Path(__file__).parents[1] / "tools/scp2jsonl.py"))["main_hydra"]

    def run(scp, text, output="output.jsonl"):
        (tmp_path / "wav.scp").write_text(scp, encoding="utf-8")
        (tmp_path / "text").write_text(text, encoding="utf-8")
        main({
            "scp_file": str(tmp_path / "wav.scp"),
            "transcript_file": str(tmp_path / "text"),
            "jsonl_file": str(tmp_path / output),
            "max_workers": 2,
        })

    return run, tokenizer.from_pretrained


def _wav(path, samples, rate=16000):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, samples, "NONE", ""))
        stream.writeframes(b"\0\0" * samples)
    return path


@pytest.mark.parametrize("rate", [8000, 16000, 48000])
def test_speech_length_counts_complete_frames(tmp_path, convert, rate):
    run, _ = convert
    # At 1.005 s the 99th 25 ms window ends exactly on the last sample.
    boundary = rate * 1005 // 1000
    samples = [rate // 100, boundary - 1, boundary, boundary + 1]
    paths = [_wav(tmp_path / f"{n}.wav", n, rate) for n in samples]
    scp = "".join(f"u{i} {path}\n" for i, path in enumerate(paths))
    text = "".join(f"u{i} sample\n" for i in range(len(paths)))
    run(scp, text)
    lines = (tmp_path / "output.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["speech_length"] for line in lines] == [0, 98, 99, 99]


def test_local_path_starting_with_http(tmp_path, convert, open_url, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run, _ = convert
    _wav(tmp_path / "http interview.wav", 1600)
    run("u http interview.wav", "u sample")
    open_url.assert_not_called()
    row = json.loads((tmp_path / "output.jsonl").read_text(encoding="utf-8"))
    assert row["speech_length"] == 8


@pytest.mark.parametrize("url", ["https://example.org/clip.wav", "HTTP://example.org/clip.wav"])
def test_url_response_is_closed(tmp_path, convert, open_url, url):
    run, _ = convert
    response = BytesIO(_wav(tmp_path / "clip.wav", 3200).read_bytes())
    response.status = 200
    open_url.return_value = response
    run(f"u {url}", "u sample")
    open_url.assert_called_once_with(url)
    assert response.closed
    row = json.loads((tmp_path / "output.jsonl").read_text(encoding="utf-8"))
    assert row["speech_length"] == 18


@pytest.mark.parametrize("signed", ["audio", "text", "both"])
def test_utf8_signature_is_not_part_of_the_first_id(tmp_path, convert, signed):
    run, _ = convert
    audio = _wav(tmp_path / "first.wav", 1600)
    scp = f"a {audio}\nb {audio}\n"
    text = "b second\na first\n"
    run(("\ufeff" if signed != "text" else "") + scp,
        ("\ufeff" if signed != "audio" else "") + text)
    rows = (tmp_path / "output.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(row)["messages"][-1]["content"] for row in rows] == ["first", "second"]


def test_duplicate_after_utf8_signature_fails_before_loading(tmp_path, convert):
    run, load = convert
    with pytest.raises(ValueError, match="duplicate utterance ID 'a'"):
        run("\ufeffa one.wav\na two.wav", "a first")
    load.assert_not_called()


def test_join_by_id_preserves_scp_order_and_chatml(tmp_path, convert, capsys):
    run, load = convert
    first = _wav(tmp_path / "file one.wav", 1600)
    second = _wav(tmp_path / "另一个.wav", 3200)
    run(f"b {first}\n \t\na\t{second}\n", "\na 你好\nb\thello world\n")
    load.assert_called_once_with("Qwen/Qwen3-0.6B")
    lines = (tmp_path / "output.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    for line, path, label, frames, tokens in zip(
        lines, [first, second], ["hello world", "你好"], [8, 18], [2, 1]
    ):
        assert json.loads(line) == {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"语音转写：<|startofspeech|>!{path}<|endofspeech|>"},
                {"role": "assistant", "content": label},
            ],
            "speech_length": frames,
            "text_length": tokens,
        }
    assert "Total lines: 2\n  Successfully processed: 2\n  Failed: 0" in capsys.readouterr().out


@pytest.mark.parametrize(("scp", "text", "error"), [
    ("a one\na two", "a hello", "duplicate.*'a'"),
    ("a one", "a hello\na hi", "duplicate.*'a'"),
    ("a one\nb two", "a hello", "missing.*'b'"),
    ("a one", "a hello\nb hi", "missing.*'b'"),
    ("a one", "b hi", "missing.*'a'"),
    ("a   ", "a hello", "missing value"),
    ("a one", "a", "missing value"),
    ("\n", " ", "no utterances"),
])
def test_invalid_inputs_leave_output_intact(tmp_path, convert, scp, text, error):
    run, load = convert
    output = tmp_path / "output.jsonl"
    output.write_bytes(b"previous")
    with pytest.raises(ValueError, match=error):
        run(scp, text)
    load.assert_not_called()
    assert output.read_bytes() == b"previous"


def test_partial_audio_failure_does_not_publish(tmp_path, convert, capsys):
    run, _ = convert
    wav = _wav(tmp_path / "one.wav", 1600)
    output = tmp_path / "output.jsonl"
    output.write_bytes(b"previous")
    with pytest.raises(ValueError, match="not updated"):
        run(f"a {wav}\nb {tmp_path / 'missing.wav'}", "a first\nb second")
    assert "Successfully processed: 1\n  Failed: 1" in capsys.readouterr().out
    assert output.read_bytes() == b"previous"
    assert {p.name for p in tmp_path.iterdir()} == {"one.wav", "output.jsonl", "wav.scp", "text"}


def test_output_cannot_replace_input(tmp_path, convert):
    run, load = convert
    with pytest.raises(ValueError, match="must differ"):
        run("a one", "a hello", output="text")
    load.assert_not_called()
    assert (tmp_path / "text").read_text() == "a hello"
