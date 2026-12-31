import ast
import asyncio
import contextlib
import hashlib
import io
import json
import re
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_FILES = [
    Path("examples/quickstart.py"),
    Path("examples/direct_inference.py"),
    Path("examples/speaker_diarization.py"),
    Path("examples/align_speakers.py"),
    Path("examples/vllm_batch.py"),
    Path("examples/streaming_sdk.py"),
]
README_EXAMPLE_LINKS = {
    "README.md": "[Runnable examples](examples/README.md)",
    "README_zh.md": "[可运行示例脚本](examples/README.md)",
    "README_ja.md": "[実行可能なサンプル](examples/README.md)",
    "README_ko.md": "[실행 가능한 예제](examples/README.md)",
}


def has_main_guard(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if not isinstance(test, ast.Compare):
            continue
        if not isinstance(test.left, ast.Name) or test.left.id != "__name__":
            continue
        if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
            continue
        if len(test.comparators) != 1:
            continue
        comparator = test.comparators[0]
        if isinstance(comparator, ast.Constant) and comparator.value == "__main__":
            return True
    return False


class RunnableExamplesSmokeTest(unittest.TestCase):
    def test_documented_examples_exist(self):
        missing = [str(path) for path in EXAMPLE_FILES if not (ROOT / path).is_file()]
        self.assertEqual([], missing)

    def test_examples_parse_and_define_main(self):
        for rel_path in EXAMPLE_FILES:
            with self.subTest(example=str(rel_path)):
                source = (ROOT / rel_path).read_text(encoding="utf-8")
                tree = ast.parse(source, filename=str(rel_path))
                top_level_functions = {
                    node.name for node in tree.body if isinstance(node, ast.FunctionDef)
                }
                self.assertIn("main", top_level_functions)
                self.assertTrue(has_main_guard(tree))

    def test_readmes_point_to_runnable_examples(self):
        for readme_path, marker in README_EXAMPLE_LINKS.items():
            with self.subTest(readme=readme_path):
                readme = (ROOT / readme_path).read_text(encoding="utf-8")
                self.assertIn(marker, readme)

    def test_bentoml_loads_nano_only_in_the_worker(self):
        # The builder imports the service without installing FunASR or fetching weights.
        bento, starlette, server = Mock(), Mock(), Mock()
        bento.service.return_value = bento.asgi_app.return_value = lambda cls: cls
        modules = {
            "bentoml": bento,
            "starlette.applications": starlette,
            "funasr.bin._server_app": server,
        }
        with patch.dict("sys.modules", modules):
            service = runpy.run_path(str(ROOT / "examples/bentoml/service.py"))
            server.create_app.assert_not_called()
            service["NanoASR"]()
            server.create_app.assert_called_once_with(
                preload_model="fun-asr-nano", hub="hf", device="cpu"
            )
            starlette.Starlette.return_value.mount.assert_called_once_with(
                "/", server.create_app.return_value
            )

    def test_readmes_do_not_show_stale_vllm_api(self):
        stale_snippets = [
            "from funasr import AutoModelVLLM",
            'AutoModelVLLM(model="FunAudioLLM/Fun-ASR-Nano-2512", device="cuda", dtype="bf16")',
            'model.generate(input="audio.wav", batch_size=32)',
        ]
        for readme_path in README_EXAMPLE_LINKS:
            readme = (ROOT / readme_path).read_text(encoding="utf-8")
            for snippet in stale_snippets:
                with self.subTest(readme=readme_path, snippet=snippet):
                    self.assertNotIn(snippet, readme)

    def test_nano_cpu_first_transcript_uses_the_regression_clip(self):
        runtime = ROOT / "runtime/llama.cpp"
        guide = (runtime / "README.md").read_text(encoding="utf-8")
        section = guide.split("## First CPU transcript\n", 1)[-1].split("\n## ", 1)[0]
        sample = runtime / "tests/sample.wav"
        expected = (runtime / "tests/golden/nano.txt").read_text(encoding="utf-8").strip()
        self.assertIn(hashlib.sha256(sample.read_bytes()).hexdigest(), section)
        self.assertIn(expected, section)
        command = (
            "./llama-funasr-cli --enc funasr-encoder-f16.gguf "
            "-m qwen3-0.6b-q8_0.gguf -a sample.wav"
        )
        self.assertIn("tar --no-same-owner -xzf runtime.tar.gz ./llama-funasr-cli", section)
        self.assertIn(command, section)
        self.assertNotIn("--vad", section)
        self.assertNotIn("*.gguf", section)
        for path in ("README.md", "README_zh.md"):
            with self.subTest(readme=path):
                text = (ROOT / path).read_text(encoding="utf-8")
                self.assertIn("runtime/llama.cpp/README.md#first-cpu-transcript", text)
                self.assertIn(command, text)
                self.assertIn(expected, text)

    def test_localized_readmes_surface_nano_gguf_edge_path(self):
        required_links = [
            "https://www.funasr.com/llama-cpp.html",
            "https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF",
            "https://huggingface.co/FunAudioLLM/fsmn-vad-GGUF",
        ]
        for readme_path in ("README_ja.md", "README_ko.md"):
            readme = (ROOT / readme_path).read_text(encoding="utf-8")
            for link in required_links:
                with self.subTest(readme=readme_path, link=link):
                    self.assertIn(link, readme)

    def test_vllm_websocket_audio_format(self):
        import numpy as np
        import soundfile as sf

        samples = np.array([-32768, 0, 32767], dtype=np.int16)
        with tempfile.TemporaryDirectory() as folder:
            wav = Path(folder) / "audio.wav"
            for suffix in ("", "_zh", "_vi"):
                guide = ROOT / "docs" / f"vllm_guide{suffix}.md"
                blocks = re.findall(r"```python\n(.*?)\n```", guide.read_text(encoding="utf-8"), re.S)
                for name in ("offline_ws", "stream"):
                    block, = [b for b in blocks if f"async def {name}(" in b]
                    # Run the documented audio preparation without opening a socket.
                    prepare, boundary, _ = block.partition("    async with websockets.connect")
                    self.assertTrue(boundary)
                    namespace = {}
                    exec(prepare + "    return pcm", namespace)
                    with self.subTest(guide=guide.name, client=name):
                        sf.write(wav, samples, 16000)
                        pcm = asyncio.run(namespace[name](wav))
                        self.assertEqual(pcm.tobytes(), samples.tobytes())
                    with self.subTest(guide=guide.name, client=name, frames=0):
                        sf.write(wav, samples[:0], 16000)
                        with self.assertRaisesRegex(ValueError, "no frames"):
                            asyncio.run(namespace[name](wav))
                    for rate, audio in ((8000, samples), (16000, np.column_stack([samples, samples]))):
                        with self.subTest(guide=guide.name, client=name, rate=rate):
                            sf.write(wav, audio, rate)
                            with self.assertRaisesRegex(ValueError, "16 kHz mono"):
                                asyncio.run(namespace[name](wav))

    def test_vllm_guides_clone_canonical_service_scripts_before_use(self):
        script_dir = "examples/industrial_data_pretraining/fun_asr_nano"
        required = [
            "git clone --depth 1 https://github.com/modelscope/FunASR.git",
            "https://github.com/modelscope/FunASR/tree/main/" + script_dir,
            f"python {script_dir}/demo_vllm.py",
            f"python {script_dir}/serve_vllm.py",
            f"python {script_dir}/serve_realtime_ws.py",
            f"python {script_dir}/client_python.py",
            f"`{script_dir}/client_mic.html`",
            'pip install "vllm>=0.12.0"',
        ]
        for relpath in ("docs/vllm_guide.md", "docs/vllm_guide_zh.md", "docs/vllm_guide_vi.md"):
            text = (ROOT / relpath).read_text(encoding="utf-8")
            for marker in required:
                with self.subTest(guide=relpath, marker=marker):
                    self.assertIn(marker, text)
            self.assertNotIn("pip install vllm>=0.12.0", text)
            self.assertNotIn(f"cd {script_dir}", text)
            self.assertLess(text.index("git clone --depth 1"), text.index(f"python {script_dir}/"))


class QuickstartInputTests(unittest.TestCase):
    script = str(ROOT / "examples/quickstart.py")

    def test_hotwords_default_only_to_the_bundled_clip(self):
        with tempfile.TemporaryDirectory() as folder:
            sample = Path(folder) / "example/zh.mp3"
            sample.parent.mkdir()
            sample.touch()
            clip = ROOT / "runtime/llama.cpp/tests/sample.wav"
            factory = Mock()
            factory.return_value.model_path = folder
            factory.return_value.generate.return_value = [{"text": "ok"}]
            for args, audio, hotwords in (
                ([], sample, ["开放时间"]),
                (["--hotwords"], sample, []),
                (["--hotwords", "AC/DC", "x" * 5000], sample, ["AC/DC", "x" * 5000]),
                (["--hotwords", "上海", "--", str(clip)], clip, ["上海"]),
                ([str(clip), "--hotwords", "intro.wav", str(sample)], clip, ["intro.wav", str(sample)]),
                ([str(clip)], clip, []),
                ([str(clip), "--hotwords", "上海", "滨海新区"], clip, ["上海", "滨海新区"]),
            ):
                with (
                    self.subTest(args=args),
                    patch.dict("sys.modules", {"funasr": Mock(AutoModel=factory)}),
                    patch("sys.argv", [self.script, "--device", "cpu", *args]),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    runpy.run_path(self.script, run_name="__main__")
                    options = factory.return_value.generate.call_args.kwargs
                    self.assertEqual(options["input"], [str(audio)])
                    self.assertEqual(options["hotwords"], hotwords)

    def test_audio_path_after_hotwords_fails_before_loading_the_demo(self):
        for path in (
            "missing.MP3", "a memo.m4a", "movie.MOV", "video.mkv",
            str(ROOT / "LICENSE"), str(ROOT / "runtime/llama.cpp/tests/sample.wav"),
        ):
            with (
                self.subTest(path=path),
                patch.dict("sys.modules", {"funasr": None}),
                patch("sys.argv", [self.script, "--hotwords", "London", path]),
                contextlib.redirect_stderr(io.StringIO()) as stderr,
            ):
                with self.assertRaises(SystemExit) as caught:
                    runpy.run_path(self.script, run_name="__main__")
                self.assertEqual(caught.exception.code, 2)
                self.assertIn("before --hotwords", stderr.getvalue())

    def test_missing_audio_fails_before_loading_funasr(self):
        with tempfile.TemporaryDirectory() as folder:
            for path in (Path(folder) / "missing.wav", Path(folder)):
                with (
                    self.subTest(path=path),
                    patch.dict("sys.modules", {"funasr": None}),
                    patch("sys.argv", [self.script, str(path)]),
                    contextlib.redirect_stderr(io.StringIO()) as stderr,
                ):
                    with self.assertRaises(SystemExit) as caught:
                        runpy.run_path(self.script, run_name="__main__")
                    self.assertEqual(caught.exception.code, 2)
                    self.assertIn(f"Audio file not found: {path}", stderr.getvalue())


class SpeakerDiarizationTests(unittest.TestCase):
    script = str(ROOT / "examples/speaker_diarization.py")

    def test_missing_audio_fails_before_loading_funasr(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict("sys.modules", {"funasr": None}),
            patch("sys.argv", [self.script, str(Path(folder) / "missing.wav")]),
            contextlib.redirect_stderr(io.StringIO()) as stderr,
        ):
            with self.assertRaises(SystemExit) as caught:
                runpy.run_path(self.script, run_name="__main__")
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("Audio file not found", stderr.getvalue())

    def run_example(self, result, *args):
        clip = ROOT / "runtime/llama.cpp/tests/sample.wav"
        factory = Mock()
        factory.return_value.generate.return_value = [result]
        with (
            patch.dict("sys.modules", {"funasr": Mock(AutoModel=factory)}),
            patch("sys.argv", [self.script, str(clip), "--device", "cpu", *args]),
            contextlib.redirect_stdout(io.StringIO()) as stdout,
            contextlib.redirect_stderr(io.StringIO()) as stderr,
        ):
            runpy.run_path(self.script, run_name="__main__")
        self.options = factory.call_args.kwargs
        self.generate = factory.return_value.generate.call_args.kwargs
        return stdout.getvalue(), stderr.getvalue()

    def test_silence_without_sentence_info_is_not_an_error(self):
        out, err = self.run_example({"text": "", "timestamp": []})
        self.assertEqual(out, "")
        self.assertIn("No speech detected", err)

    def test_missing_labels_for_speech_are_not_silence(self):
        with self.assertRaisesRegex(SystemExit, "speaker labels"):
            self.run_example({"text": "Hello"})

    def test_vad_speaker_boundaries_do_not_require_a_punctuation_model(self):
        out, _ = self.run_example({"sentence_info": [
            {"spk": 0, "start": 200, "end": 810, "sentence": "你好。"},
            {"spk": 1, "start": 950, "end": 1540, "sentence": "Hello!"},
        ]})
        self.assertEqual(self.options["spk_model"], "cam++")
        self.assertEqual(self.options["spk_mode"], "vad_segment")
        self.assertNotIn("punc_model", self.options)
        self.assertNotIn("preset_spk_num", self.generate)
        self.assertEqual(out.splitlines(), [
            "Speaker 0: [200ms - 810ms] 你好。",
            "Speaker 1: [950ms - 1540ms] Hello!",
        ])

    def test_known_count_is_a_hint_and_does_not_invent_labels(self):
        out, err = self.run_example({"sentence_info": [
            {"spk": 0, "start": 90, "end": 710, "sentence": "Hi."},
        ]}, "--speakers", "2")
        self.assertEqual(self.generate["preset_spk_num"], 2)
        self.assertEqual(out.strip(), "Speaker 0: [90ms - 710ms] Hi.")
        self.assertIn("requested 2, observed 1", err)

    def test_export_turns_without_transcripts_or_overwrites(self):
        clip = {"sentence_info": [{"spk": 0, "start": 90, "end": 710, "sentence": "Hi."}]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "turns.json"
            out, _ = self.run_example(clip, "--turns-json", str(path))
            self.assertEqual(out.strip(), "Speaker 0: [90ms - 710ms] Hi.")
            with self.assertRaises(SystemExit):
                self.run_example({"text": ""}, "--turns-json", str(path))
            self.assertEqual(json.loads(path.read_text()), [{"spk": 0, "start": 90, "end": 710}])

    def test_export_silence_and_count_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "turns.json"
            clip = {"sentence_info": [{"spk": 0, "start": 90, "end": 710, "sentence": "Hi."}]}
            with self.assertRaisesRegex(SystemExit, "Speaker count mismatch"):
                self.run_example(clip, "--speakers", "2", "--turns-json", str(path))
            self.assertFalse(path.exists())
            self.run_example({"text": ""}, "--turns-json", str(path))
            self.assertEqual(json.loads(path.read_text()), [])

    def test_invalid_speaker_count_fails_before_loading_funasr(self):
        for count in ("0", "-1", "1.5", "16"):
            with (
                self.subTest(count=count),
                patch.dict("sys.modules", {"funasr": None}),
                patch("sys.argv", [self.script, "--speakers", count]),
                contextlib.redirect_stderr(io.StringIO()) as stderr,
            ):
                with self.assertRaises(SystemExit) as caught:
                    runpy.run_path(self.script, run_name="__main__")
                self.assertEqual(caught.exception.code, 2)
                self.assertIn("--speakers", stderr.getvalue())


def meeting_turn(start, end, speaker):
    return {"start": start, "end": end, "spk": speaker}


def local_sentence(start, end):
    return {"begin_time": start, "end_time": end, "text": "Hi!", "speaker_id": 0}


class SpeakerAlignmentTests(unittest.TestCase):
    script = ROOT / "examples" / "align_speakers.py"

    def setUp(self):
        self.align = runpy.run_path(str(self.script))["align_speakers"]

    def test_request_local_speaker_zero_switches_people(self):
        turns = [meeting_turn(240100, 241000, 3), meeting_turn(100, 1000, 0)]
        response = {"sentences": [local_sentence(100, 1000)]}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "part one.json"
            path.write_text(json.dumps(response), encoding="utf-8")
            timeline = Path(root) / "turns.json"
            timeline.write_text(json.dumps(turns), encoding="utf-8")
            output = subprocess.check_output([
                sys.executable, "-IS", str(self.script), str(timeline),
                "--chunk", "240000", str(path), "--chunk", "0", str(path),
            ])
        rows = json.loads(output)
        self.assertEqual([row["speaker"] for row in rows], [0, 3])
        self.assertEqual([row["start_ms"] for row in rows], [100, 240100])
        self.assertEqual([row["end_ms"] for row in rows], [1000, 241000])
        self.assertEqual([row["text"] for row in rows], ["Hi!", "Hi!"])

    def test_word_uses_greatest_coverage_but_sentence_cannot_be_split(self):
        # The duplicate first turn must not count twice.
        turns = [meeting_turn(100, 300, 3), meeting_turn(100, 300, 3), meeting_turn(300, 600, 7)]
        word = {"word": "你好", "start": 0.1, "end": 0.6}
        rows = self.align(turns, [(0, {"words": [word]})])
        self.assertEqual(rows, [{
            "start_ms": 100, "end_ms": 600, "text": "你好",
            "speaker": 7, "status": "assigned",
        }])
        rows = self.align(turns, [(0, {"sentences": [local_sentence(100, 600)]})])
        self.assertIsNone(rows[0]["speaker"])
        self.assertEqual(rows[0]["status"], "multiple_speakers")

    def test_turn_boundaries_gaps_ties_and_simultaneous_speech(self):
        turns = [meeting_turn(0, 100, 0), meeting_turn(100, 200, 1), meeting_turn(170, 180, 2)]
        for start, end, status in [
            (200, 300, "uncovered"),
            (190, 300, "insufficient_coverage"),
            (90, 110, "tie"),
            (130, 200, "overlap"),
        ]:
            with self.subTest(status=status):
                rows = self.align(turns, [(0, {"sentences": [local_sentence(start, end)]})])
                self.assertEqual(rows[0]["status"], status)
                self.assertIsNone(rows[0]["speaker"])
        self.assertEqual(self.align(turns, [(0, {"sentences": []})]), [])
        self.assertIsNone(self.align([], [(0, {"sentences": [local_sentence(0, 1)]})])[0]["speaker"])

    def test_native_caption_times_use_milliseconds(self):
        row = {"text": "Hello", "start": 100, "end": 250}
        result = self.align([meeting_turn(600, 750, 2)], [(500, {"sentence_info": [row]})])
        self.assertEqual(result[0]["speaker"], 2)
        self.assertEqual(result[0]["start_ms"], 600)

    def test_bad_input_is_not_silence(self):
        for response in [
            {"code": "AUDIO_DURATION_TOO_LONG"},
            {"sentences": [local_sentence(1.5, 3)]},
            {"sentences": [local_sentence(5, 5)]},
            {"words": [{"word": "a", "end": 1}]},
            {"words": [{"word": "a", "start": False, "end": 1}]},
        ]:
            with self.subTest(response=response), self.assertRaises(ValueError):
                self.align([], [(0, response)])
        with self.assertRaises(ValueError):
            self.align([meeting_turn(10, 2, 1)], [])
        with self.assertRaises(ValueError):
            self.align([meeting_turn(0, 10, None)], [])
        with self.assertRaises(ValueError):
            self.align([], [(-1, {"words": []})])


class NativeCaptionTests(unittest.TestCase):
    def setUp(self):
        self.script = str(ROOT / "examples/quickstart.py")

    def run_example(self, path, result, *args):
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / "clip.wav"
            clip.touch()
            factory = Mock()
            factory.return_value.model = SimpleNamespace()
            factory.return_value.generate.return_value = [result]
            argv = [self.script, str(clip), "--device", "cpu", "--output", str(path), *args]
            modules = {
                "funasr": Mock(AutoModel=factory),
                "model": SimpleNamespace(FunASRNano=SimpleNamespace),
                "websockets": None,
            }
            with (
                patch.dict("sys.modules", modules),
                patch("sys.argv", argv),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                sys.modules.pop("client_python", None)
                runpy.run_path(self.script, run_name="__main__")
            self.model_options = factory.call_args.kwargs
            return factory.return_value.generate.call_args.kwargs

    @staticmethod
    def result(*spans):
        return {
            "text": "".join(token for token, _, _ in spans),
            "timestamps": [
                dict(token=token, start_time=start, end_time=end) for token, start, end in spans
            ],
        }

    def test_offline_caption_formats(self):
        result = self.result(("郗", 0.12, 0.24), ("明", 0.42, 0.54), ("。", 0.54, 0.54),
                             (" A", 1.9, 2.1), (" & B", 2.2, 2.32))
        with tempfile.TemporaryDirectory() as folder:
            for ext in ("srt", "VTT", "json"):
                path = Path(folder) / ("clip." + ext)
                options = self.run_example(path, result)
                self.assertIs(options["merge_byte_tokens"], True)
                self.assertNotIn("vad_model", self.model_options)
                self.assertNotIn("sentence_timestamp", options)
                self.assertEqual(options["hotwords"], [])
                text = path.read_text(encoding="utf-8")
                if ext == "srt":
                    self.assertIn("1\n00:00:00,120 --> 00:00:00,540\n郗明。", text)
                    self.assertIn("2\n00:00:01,900 --> 00:00:02,320\nA & B", text)
                elif ext == "VTT":
                    self.assertTrue(text.startswith("WEBVTT\n\n"))
                    self.assertIn("00:00:01.900 --> 00:00:02.320\nA &amp; B", text)
                else:
                    self.assertEqual(json.loads(text)["sentence_info"], [
                        {"start": 120, "end": 540, "text": "郗明。"},
                        {"start": 1900, "end": 2320, "text": "A & B"},
                    ])
                with self.assertRaises(SystemExit):
                    self.run_example(path, result)
                self.assertEqual(path.read_text(encoding="utf-8"), text)

    def test_vad_exports_each_region_once_on_the_original_timeline(self):
        result = self.result(("你好", 0.5, 1.2), ("再见", 1.7, 2.4))
        result.update(text="你好 再见", sentence_info=[
            {"text": "你好", "timestamp": [[500, 1200]]},
            {"text": "再见", "timestamp": [[1700, 2400]]},
        ])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.srt"
            options = self.run_example(path, result, "--vad")
            self.assertEqual(self.model_options["vad_model"], "fsmn-vad")
            self.assertIs(options["merge_vad"], False)
            self.assertEqual(options["sentence_timestamp"], "vad")
            self.assertNotIn("max_end_silence_time", options)
            text = path.read_text(encoding="utf-8")
            self.assertIn("1\n00:00:00,500 --> 00:00:01,200\n你好", text)
            self.assertIn("2\n00:00:01,700 --> 00:00:02,400\n再见", text)

    def test_vad_fails_before_writing_partial_subtitles(self):
        first = {"text": "one", "timestamp": [[0, 500]]}
        last = {"text": "two", "timestamp": [[1200, 1500]]}
        valid = self.result(("one", 0, 0.5), ("two", 1.2, 1.5))
        valid.update(text="one two", sentence_info=[first, last])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.vtt"
            for change in (
                {"sentence_info": []},
                {"text": "one more two"},
                {"sentence_info": [first]},
                {"sentence_info": [first, dict(last, timestamp=[])]},
                {"sentence_info": [first, dict(last, timestamp=[[0, 300]])]},
                {"timestamps": valid["timestamps"][:1]},
                {"timestamps": valid["timestamps"] + valid["timestamps"][-1:]},
            ):
                with self.subTest(change=change), self.assertRaises(SystemExit) as caught:
                    self.run_example(path, {**valid, **change}, "--vad")
                self.assertIn("timestamp", str(caught.exception).lower())
                self.assertFalse(path.exists())

    def test_short_pause_tuning_enables_vad_without_changing_defaults(self):
        result = self.result(("hello", 0.1, 0.5))
        result["sentence_info"] = [{"text": "hello", "timestamp": [[100, 500]]}]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.json"
            options = self.run_example(path, result, "--vad-silence-ms", "800")
            self.assertEqual(self.model_options["vad_model"], "fsmn-vad")
            self.assertEqual(options["max_end_silence_time"], 800)
            self.assertIs(options["merge_vad"], False)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["sentence_info"], [
                {"start": 100, "end": 500, "text": "hello"},
            ])

    def test_invalid_vad_silence_fails_before_model_load(self):
        for value in ("0", "-100"):
            with (
                self.subTest(value=value),
                patch.dict("sys.modules", {"funasr": None}),
                patch("sys.argv", [self.script, "--vad-silence-ms", value]),
                contextlib.redirect_stderr(io.StringIO()) as stderr,
                self.assertRaises(SystemExit),
            ):
                runpy.run_path(self.script, run_name="__main__")
            self.assertIn("positive", stderr.getvalue())

    def test_never_publish_a_partial_or_untimed_track(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "out.srt"
            for result in (
                {"text": "hello"},
                self.result(),
                dict(self.result(("Hi", 0, 1)), text="Hi there"),
                self.result(("a", 0, float("nan"))),
                self.result(("a", 0.7, 0.2)),
                self.result(("a", 0.1, 0.5), ("b", 0.2, 0.7)),
                self.result(("。", 0, 0)),
            ):
                with self.subTest(result=result), self.assertRaises(SystemExit) as caught:
                    self.run_example(path, result)
                self.assertIn("timestamp", str(caught.exception).lower())
                self.assertFalse(path.exists())

    def test_sentence_breaks_do_not_split_bpe_words_or_leave_punctuation_alone(self):
        cues = runpy.run_path(self.script)["caption_rows"]
        result = self.result(("The", 0, 0.12), (" ch", 1, 1.12), ("ief", 4.5, 4.6),
                             ("tain", 4.7, 4.8), (" called", 4.9, 5.1), (".", 6, 6.1))
        self.assertEqual([r["text"] for r in cues(result)], ["The chieftain", "called."])

    def test_length_limit_does_not_cut_inside_a_spaced_word(self):
        cues = runpy.run_path(self.script)["caption_rows"]
        head = "Honestly nobody in the main office truly"
        for pieces in ((" don", "'t"), (" caf", "é"), (" 2", ".", "5"),
                       (" well", "-", "known"), (" Мос", "ква"), (" 안녕", "하세요"),
                       (" 12", ",", "345"), (" 12", ":", "30"), (" can", "’", "t"),
                       (" C", ":", "\\", "Users"), (" https", ":", "//", "example.org")):
            with self.subTest(pieces=pieces):
                tokens = (head, *pieces, " today")
                result = self.result(*((t, i * 0.1, i * 0.1 + 0.1) for i, t in enumerate(tokens)))
                self.assertEqual([r["text"] for r in cues(result)],
                                 [head + "".join(pieces), "today"])

    def test_unspaced_text_can_still_be_split(self):
        cues = runpy.run_path(self.script)["caption_rows"]
        for first, second in (("开" * 42, "放"), ("あ" * 42, "ア"), ("ก" * 42, "ข"),
                              ("开" * 42, "GPT"), ("a" * 42, "放"), ("Wait!", "Stop")):
            with self.subTest(second=second):
                result = self.result((first, 0, 1), (second, 1, 2))
                self.assertEqual([r["text"] for r in cues(result)], [first, second])

    def test_phrase_breaks_before_unspaced_english_after_punctuation(self):
        cues = runpy.run_path(self.script)["caption_rows"]
        for left, right, start in (
            ("答案是,", "OpenAI", 2.3), ("答案是，", "OpenAI", 2.3),
            ("答えは、", "OK", 2.3), ("更新时间:", "UTC", 3.5),
            ("彼は「はい！」", "Hello", 3.5), ("Ready;", "Go", 3.5),
        ):
            with self.subTest(left=left):
                result = self.result((left, 0, 2.2), (right, start, 4))
                self.assertEqual(cues(result), [
                    {"start": 0, "end": 2200, "text": left},
                    {"start": round(start * 1000), "end": 4000, "text": right},
                ])
