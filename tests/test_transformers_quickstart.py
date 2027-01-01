"""Offline contract tests; speech quality is verified separately on real audio."""
import contextlib
import importlib.util
import ast
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("native_example", ROOT / "examples/transformers/transcribe.py")
native = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(native)


class NativeExampleTests(unittest.TestCase):
    def test_pipeline_recipe_uses_registered_task_and_pinned_public_input(self):
        guide = (ROOT / 'examples/transformers/README.md').read_text()
        blocks = re.findall(r'<!-- native-example: pipeline -->\s*```python\n(.*?)```', guide, re.S)
        self.assertEqual(len(blocks), 1, 'Missing unique runnable pipeline recipe')
        tree = ast.parse(blocks[0])
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        factory = next(n for n in calls if isinstance(n.func, ast.Name) and n.func.id == 'pipeline')
        self.assertEqual(ast.literal_eval(factory.args[0]), 'any-to-any')
        options = {kw.arg: kw.value for kw in factory.keywords}
        self.assertEqual(ast.literal_eval(options['model']), native.MODEL_ID)
        self.assertEqual(ast.literal_eval(options['revision']), native.REVISION)
        self.assertEqual(ast.literal_eval(options['device']), 'cpu')
        self.assertIs(ast.literal_eval(options['trust_remote_code']), False)
        self.assertIs(ast.literal_eval(options['token']), False)
        constants = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        self.assertIn(f'https://huggingface.co/{native.SAMPLE_MODEL}/resolve/{native.SAMPLE_REVISION}/example/en.mp3', constants)
        self.assertIn('automatic-speech-recognition', guide)

    def test_runtime_choices_fail_closed_without_silent_cpu_fallback(self):
        validate = getattr(native, 'validate_runtime', None)
        self.assertTrue(callable(validate), 'Explicit runtime validation is missing')
        validate('cpu', 'float32')
        validate('cuda', 'float32', cuda_available=True)
        validate('cuda', 'bfloat16', cuda_available=True, bf16_supported=True)
        for device, dtype, available, bf16 in [
            ('cuda', 'float32', False, False),
            ('cuda', 'bfloat16', True, False),
            ('cpu', 'bfloat16', False, False),
            ('auto', 'float32', False, False),
            ('cuda', 'float16', True, True),
        ]:
            with self.subTest(device=device, dtype=dtype), self.assertRaises(ValueError):
                validate(device, dtype, cuda_available=available, bf16_supported=bf16)

    def test_native_installs_reuse_compatible_packages(self):
        for name in ("requirements.txt", "requirements-gpu.txt"):
            requirements = (ROOT / "examples/transformers" / name).read_text()
            self.assertIn("transformers>=5.17.0", requirements.splitlines())
            self.assertNotIn("==", requirements)
        notebook = json.loads((ROOT / "examples/colab/fun_asr_nano_transformers.ipynb").read_text())
        commands = [line for cell in notebook["cells"] for line in cell["source"]
                    if line.startswith("%pip install")]
        self.assertTrue(any("transformers>=5.17.0" in cmd for cmd in commands))
        for cmd in commands:
            self.assertNotRegex(cmd, r"==|--upgrade| -U\b|--index-url")

    def test_gpu_recipe_keeps_cpu_requirements_separate(self):
        guide = (ROOT / 'examples/transformers/README.md').read_text()
        self.assertIn("whl/cpu torch torchaudio", guide)
        self.assertIn("whl/cu128 torch torchaudio", guide)
        for marker in ('--device cuda --dtype bfloat16', 'requirements-gpu.txt', 'H100', '550.127.08'):
            self.assertIn(marker, guide)

    def test_fixed_native_artifact(self):
        self.assertEqual(native.MODEL_ID, "FunAudioLLM/Fun-ASR-Nano-2512-hf")
        self.assertEqual(native.REVISION, "d93b302ee7fd505e1b3576120fc142fc6f7820e1")

    def test_audio_is_resampled_and_downmixed_explicitly(self):
        out = native.prepare_audio(np.ones((48000, 2), dtype=np.float32), 48000)
        self.assertEqual(out.shape, (16000,))
        self.assertEqual(out.dtype, np.float32)

    def test_invalid_audio_is_rejected(self):
        for audio in [np.array([]), np.array([np.nan]), np.array([np.inf]), np.zeros((2, 2, 2))]:
            with self.subTest(shape=audio.shape), self.assertRaises(ValueError):
                native.prepare_audio(audio, 16000)
        with self.assertRaises(ValueError):
            native.prepare_audio(np.zeros(61 * 16000), 16000)
        with self.assertRaises(ValueError):
            native.prepare_audio(np.ones(10), 0)

    def test_language_contract(self):
        self.assertEqual(native.languages_for_batch(["en"], 2), ["en", "en"])
        self.assertEqual(native.languages_for_batch(["zh", "en"], 2), ["zh", "en"])
        for languages, count in [([], 1), (["en"], 0), (["zh", "en"], 3), (["ko"], 1)]:
            with self.subTest(languages=languages), self.assertRaises(ValueError):
                native.languages_for_batch(languages, count)

    def test_readmes_offer_native_before_toolkit_install(self):
        for suffix in ["", "_zh", "_ja", "_ko", "_vi"]:
            text = (ROOT / f"README{suffix}.md").read_text()
            self.assertIn("examples/transformers/", text)
            command = next(line for line in text.splitlines() if "pip install" in line and "transformers" in line)
            self.assertIn('"transformers>=5.17.0"', command)
            self.assertNotRegex(command, r"==|--upgrade| -U\b")
            self.assertLess(text.index(command), text.index("pip install -r requirements.txt"))

    def test_notebook_is_unexecuted_and_python_cells_parse(self):
        notebook = json.loads((ROOT / "examples/colab/fun_asr_nano_transformers.ipynb").read_text())
        ids = [cell["id"] for cell in notebook["cells"]]
        self.assertEqual(len(ids), len(set(ids)))
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            self.assertIsNone(cell["execution_count"])
            self.assertEqual(cell["outputs"], [])
            source = "".join(cell["source"])
            if not source.startswith("%pip"):
                ast.parse(source)

    def test_clone_directory_and_legacy_anchors_remain_clear(self):
        guide = (ROOT / "examples/transformers/README.md").read_text()
        self.assertIn("git clone https://github.com/QwenAudio/Fun-ASR.git", guide)
        self.assertIn("cd Fun-ASR", guide)
        for suffix, anchor, heading in [("_ja", "主要機能", "主要機能"), ("_ko", "주요-기능", "주요 기능")]:
            text = (ROOT / f"README{suffix}.md").read_text()
            self.assertIn(f'<a name="{anchor}"></a>\n\n# {heading}', text)


@pytest.mark.parametrize("suffix", ["", "_zh", "_ja", "_ko"])
@pytest.mark.parametrize("entry", ["directory", "table"])
def test_model_download_entries_distinguish_native_and_toolkit(suffix, entry):
    text = (ROOT / f"README{suffix}.md").read_text()
    if entry == "directory":
        line = next(line for line in text.splitlines()
                    if "**Fun-ASR-Nano**" in line and "**Fun-ASR-MLT-Nano**" in line)
        nano, mlt = line.split("**Fun-ASR-MLT-Nano**", 1)
    else:
        nano = next(line for line in text.splitlines()
                    if line.startswith("|") and "Fun-ASR-Nano <br>" in line)
        mlt = next(line for line in text.splitlines()
                   if line.startswith("|") and "Fun-ASR-MLT-Nano" in line)
    links = dict(re.findall(r"\[([^\]]+)\]\(([^)\s]+)\)", nano))
    assert links.get("HF / Transformers") == "https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf"
    assert links.get("HF / FunASR") == "https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512"
    assert "https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512" in mlt
    assert "Fun-ASR-Nano-2512-hf" not in mlt


@pytest.mark.parametrize("keywords", [["OpenAI", "recording.wav"], ["recording.wav"], ["dir/clip.wav"], ["VIDEO.MP4"], ["memo.mov"]])
def test_keywords_swallowing_audio_are_rejected(keywords, monkeypatch):
    hub = Mock()
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(SystemExit) as error:
        native.main(["--keywords", *keywords])
    assert error.value.code == 2
    hub.hf_hub_download.assert_not_called()


@pytest.mark.parametrize("second", ["second.WAV", "more clips/second.mp3"])
def test_keywords_cannot_swallow_an_existing_batch_file(second, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    path = Path(second)
    path.parent.mkdir(exist_ok=True)
    path.touch()
    decode = Mock(side_effect=AssertionError("must reject before decoding"))
    monkeypatch.setattr(native, "load_audio", decode)
    with pytest.raises(SystemExit) as error:
        native.main(["first.wav", "--keywords", "term", second])
    assert error.value.code == 2
    assert "all audio files before --keywords" in capsys.readouterr().err
    decode.assert_not_called()


@pytest.mark.parametrize("files_first", [True, False])
def test_batch_preserves_keywords_and_input_order(files_first, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    files = ["first.wav", "second.WAV"]
    for path in files:
        Path(path).touch()
    keywords = ["AC/DC", "营业时间", "release.wav"]
    if not files_first:
        keywords.append("second.WAV")
    args = ["--keywords", *keywords]
    argv = [*files, *args] if files_first else [*args, "--", *files]
    decode = Mock(side_effect=[[0.1], [0.2]])
    monkeypatch.setattr(native, "load_audio", decode)
    monkeypatch.setitem(sys.modules, "torch", Mock())
    transformers = Mock()
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    request = transformers.AutoProcessor.from_pretrained.return_value.apply_transcription_request
    request.side_effect = StopIteration
    with pytest.raises(StopIteration):
        native.main(argv)
    assert [call.args[0] for call in decode.call_args_list] == list(map(Path, files))
    assert request.call_args.kwargs["audio"] == [[0.1], [0.2]]
    assert request.call_args.kwargs["keywords"] == keywords


@pytest.mark.parametrize("argv", [
    ["recording.wav", "--keywords", "OpenAI"],
    ["recording.wav", "--keywords", "开放时间", "营业时间"],
    ["--keywords", "OpenAI", "--", "recording.wav"],
    ["--prompt", "test", "recording.wav"],
])
def test_cli_decodes_local_audio(argv, monkeypatch, tmp_path):
    import soundfile as sf

    monkeypatch.chdir(tmp_path)
    sf.write("recording.wav", np.zeros(16000), 16000)
    load_audio = native.load_audio

    def check_audio(path):
        assert path == Path("recording.wav")
        assert load_audio(path).shape == (16000,)
        raise StopIteration

    monkeypatch.setattr(native, "load_audio", check_audio)
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(StopIteration):
        native.main(argv)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_phone_recording_and_video_in_script_and_notebook(tmp_path):
    path = tmp_path / "会议 memo.M4A"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-n", "-i", str(ROOT / "examples/reading.mp4"),
        "-vn", "-ar", "44100", "-ac", "2", "-c:a", "aac", str(path),
    ], check=True)
    original = path.read_bytes()
    notebook = json.loads((ROOT / "examples/colab/fun_asr_nano_transformers.ipynb").read_text())
    cell = next(c for c in notebook["cells"] if c["id"] == "native-06")
    prefix = "".join(cell["source"]).split("inputs = processor.apply_transcription_request")[0]
    for media in (path, ROOT / "examples/reading.mp4"):
        waveform = native.load_audio(media)
        assert waveform.ndim == 1 and waveform.dtype == np.float32
        assert 8.9 * 16000 < len(waveform) < 9.1 * 16000
        assert np.isfinite(waveform).all() and np.any(waveform)
        scope = {}
        exec(prefix.replace('"/content/audio.wav"', repr(str(media))), scope)
        np.testing.assert_array_equal(scope["waveform"], waveform)
    assert path.read_bytes() == original


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="requires FFmpeg and ffprobe",
)
@pytest.mark.parametrize("samples", [60 * 16000, 60 * 16000 + 16])
def test_aac_presentation_duration(tmp_path, samples):
    path = tmp_path / "minute.m4a"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "s16le", "-ar", "16000",
        "-ac", "1", "-i", "pipe:0", "-c:a", "aac", str(path),
    ], input=bytes(samples * 2), check=True)
    if samples > 60 * 16000:
        with pytest.raises(ValueError, match="60 seconds"):
            native.load_audio(path)
    else:
        assert native.load_audio(path).shape == (samples,)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_phone_recording_over_limit_is_rejected(tmp_path):
    path = tmp_path / "long.m4a"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "s16le", "-ar", "16000",
        "-ac", "1", "-i", "pipe:0", "-c:a", "aac", str(path),
    ], input=bytes(62 * 16000 * 2), check=True)
    with pytest.raises(ValueError, match="60 seconds"):
        native.load_audio(path)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_invalid_movie_does_not_fall_back_to_the_sample(tmp_path):
    path = tmp_path / "bad.mov"
    path.write_bytes(b"invalid movie")
    with pytest.raises(ValueError, match="first audio track"):
        native.load_audio(path)


def test_phone_recording_without_ffmpeg_fails_before_loading_model(tmp_path, monkeypatch, capsys):
    media = tmp_path / "memo.m4a"
    media.touch()
    monkeypatch.setenv("PATH", "")
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(SystemExit) as caught:
        native.main([str(media)])
    assert caught.value.code == 2
    assert "FFmpeg" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [[], ["--keywords", "OpenAI"]])
def test_cli_defaults_to_pinned_sample(argv, monkeypatch):
    hub = Mock()
    hub.hf_hub_download.side_effect = StopIteration
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "torch", Mock())
    with pytest.raises(StopIteration):
        native.main(argv)
    hub.hf_hub_download.assert_called_once_with(
        native.SAMPLE_MODEL, "example/en.mp3", revision=native.SAMPLE_REVISION, token=False)


if __name__ == "__main__":
    unittest.main()


def test_split_respects_internal_pauses_and_keeps_context():
    frame = native.SAMPLE_RATE // 50
    voice = np.full(frame, 0.05, dtype=np.float32)
    # Exactly 100 quiet frames separate these islands, with a partial final frame.
    clip = np.concatenate([voice, np.zeros(100 * frame), voice[:1]])
    assert native.speech_ranges(clip) == [(0, 16 * frame), (86 * frame, len(clip))]
    short_gap = np.concatenate([voice, np.zeros(99 * frame), voice, np.zeros(120 * frame)])
    assert native.speech_ranges(short_gap) == [(0, len(short_gap))]
    assert native.speech_ranges(np.zeros(16000)) == []


def test_split_quiet_clip_never_invokes_the_decoder():
    result = native.transcribe_segments(np.zeros(16000), "en", Mock(side_effect=AssertionError))
    assert result == {"text": "", "reached_eos": False, "segments": []}


@pytest.mark.parametrize("second, eos", [("two", True), ("", True), ("two", False)])
def test_split_cli_preserves_file_order_and_checks_each_part(second, eos, monkeypatch, capsys):
    first = np.r_[np.ones(16000), np.zeros(32000), -np.ones(16000)]
    last = np.full(16000, 0.1)
    monkeypatch.setattr(native, "load_audio", Mock(side_effect=[first, last]))
    torch = Mock()
    torch.inference_mode.return_value = contextlib.nullcontext()
    monkeypatch.setitem(sys.modules, "torch", torch)
    transformers = Mock(__version__="test")
    torch.__version__ = "test"
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    processor = transformers.AutoProcessor.from_pretrained.return_value
    request = processor.apply_transcription_request
    request.return_value.to.return_value = Batch(input_ids=np.zeros((1, 1)))
    processor.batch_decode.side_effect = [["one"], [second], ["三"]]
    model = transformers.AutoModelForSpeechSeq2Seq.from_pretrained.return_value.to.return_value.eval.return_value
    model.generation_config.eos_token_id = [2, 3]
    model.parameters.return_value = iter([Mock(device="cpu")])
    model.generate.side_effect = [np.array([[0, end]]) for end in (2, 3 if eos else 4, 3)]
    argv = ["a.wav", "b.wav", "--language", "en", "zh", "--keywords", "AC/DC",
            "--split-on-silence", "--prompt", "Interview"]
    if second and eos:
        native.main(argv)
    else:
        with pytest.raises(SystemExit, match="Incomplete generation"):
            native.main(argv)
    a, b = json.loads(capsys.readouterr().out)["results"]
    assert (a["file"], b["file"]) == ("a.wav", "b.wav")
    assert a["text"] == "one\n" + second and b["text"] == "三"
    assert a["reached_eos"] is eos
    assert [(s["start_seconds"], s["end_seconds"]) for s in a["segments"]] == [(0, 1.3), (2.7, 4)]
    calls = [call.kwargs for call in request.call_args_list]
    assert [call["language"] for call in calls] == [["en"], ["en"], ["zh"]]
    assert all(call["keywords"] == ["AC/DC"] and call["prompt"] == "Interview" for call in calls)
    np.testing.assert_array_equal(calls[0]["audio"][0], first[:20800])
    np.testing.assert_array_equal(calls[1]["audio"][0], first[43200:])
    np.testing.assert_array_equal(calls[2]["audio"][0], last)


class Batch(dict):
    @property
    def input_ids(self):
        return self["input_ids"]
