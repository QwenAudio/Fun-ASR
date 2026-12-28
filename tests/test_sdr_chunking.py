import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

from tools.sdr_eval_demo.split_chunks_by_dur_sdr import (
    chunk_whole_audio,
    group_segments_into_chunks,
)


SCRIPT = Path(__file__).resolve().parents[1] / "tools/sdr_eval_demo/split_chunks_by_dur_sdr.py"


class TestSdrChunking(unittest.TestCase):
    def test_invalid_limit_is_rejected_before_opening_the_manifest(self):
        for limit in ("0", "-1", "nan", "inf"):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as directory:
                result = subprocess.run(
                    [sys.executable, str(SCRIPT), "--max-duration", limit,
                     "--input-jsonl", "missing.jsonl", "--output-jsonl", "out.jsonl",
                     "--cache-dir", "cache"],
                    cwd=directory, capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("--max-duration must be finite and positive", result.stderr)

    def test_fractional_limit_does_not_add_an_empty_chunk(self):
        chunks = chunk_whole_audio(1.0, 0.1)
        self.assertEqual(chunks, [(i / 10, (i + 1) / 10) for i in range(10)])
        self.assertEqual(chunk_whole_audio(1.025, 0.1), chunks + [(1.0, 1.025)])

    def test_complete_segments_can_end_exactly_at_the_fractional_limit(self):
        segments = [
            {"start_time": 0.3, "end_time": 0.35},
            {"start_time": 0.35, "end_time": 0.4},
            {"start_time": 0.4, "end_time": 0.45},
        ]
        self.assertEqual(group_segments_into_chunks(segments, 0.1), [segments[:2], segments[2:]])

    def test_move_overlapping_speech_to_the_next_chunk(self):
        segments = [
            {"start_time": 0, "end_time": 4},
            {"start_time": 4, "end_time": 9},
            {"start_time": 5, "end_time": 6},
            {"start_time": 8, "end_time": 14},
        ]
        self.assertEqual(group_segments_into_chunks(segments, 10), [segments[:1], segments[1:]])

    def test_overlap_longer_than_limit_keeps_complete_segments(self):
        segments = [
            {"start_time": 0, "end_time": 1},
            {"start_time": 2, "end_time": 9},
            {"start_time": 8, "end_time": 13},
        ]
        self.assertEqual(group_segments_into_chunks(segments, 10), [segments[:2], segments[2:]])

    def test_cli_fails_when_all_slices_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = {"audio_path": "missing.wav", "duration": 2}
            (root / "in.jsonl").write_text(json.dumps(source))
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--input-jsonl", "in.jsonl",
                 "--output-jsonl", "out.jsonl", "--cache-dir", "cache",
                 "--max-duration", "1"],
                cwd=root, capture_output=True, text=True,
            )
            self.assertEqual(result.stderr.count("ffmpeg failed"), 2)
            self.assertEqual((root / "out.jsonl").read_text(), "")
            self.assertEqual(result.returncode, 1)

    def test_empty_ffmpeg_output_is_not_published(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with wave.open(str(root / "short.wav"), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(b"\0\0" * 16000)
            # The manifest extends one second past the end of the file.
            source = {"audio_path": "short.wav", "duration": 2}
            (root / "in.jsonl").write_text(json.dumps(source))
            command = [
                sys.executable, str(SCRIPT), "--input-jsonl", "in.jsonl",
                "--output-jsonl", "out.jsonl", "--cache-dir", "cache",
                "--max-duration", "1",
            ]
            subprocess.run(command, cwd=root, check=True, capture_output=True)
            rows = (root / "out.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), 1)
            self.assertEqual(len(list((root / "cache").iterdir())), 1)

            # Simulate a header-only cache entry produced by an earlier run.
            cached = next((root / "cache").glob("*.wav"))
            with wave.open(str(cached), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            subprocess.run(command, cwd=root, check=True, capture_output=True)
            with wave.open(str(cached), "rb") as audio:
                self.assertEqual(audio.getnframes(), 16000)
            self.assertEqual((root / "out.jsonl").read_text().splitlines(), rows)

    def test_same_filename_in_different_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = {"a/001.wav": b"\x01\x00" * 16000, "b/001.wav": b"\x02\x00" * 16000}
            with (root / "in.jsonl").open("w") as manifest:
                for name, samples in sources.items():
                    (root / name).parent.mkdir()
                    with wave.open(str(root / name), "wb") as audio:
                        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                        audio.writeframes(samples)
                    print(json.dumps({"audio_path": name, "duration": 1}), file=manifest)

            command = [
                sys.executable, str(SCRIPT), "--input-jsonl", "in.jsonl",
                "--output-jsonl", "out.jsonl", "--cache-dir", "cache",
            ]
            for run in range(2):
                result = subprocess.run(
                    command, cwd=root, check=True, text=True, stdout=subprocess.PIPE
                )
                lines = (root / "out.jsonl").read_text().splitlines()
                rows = [json.loads(line) for line in lines]
                self.assertEqual([row["source_audio"] for row in rows], list(sources))
                for row in rows:
                    path = row["messages"][0]["content"][0]["input_audio"]["data"]
                    with wave.open(str(root / path), "rb") as audio:
                        samples = audio.readframes(audio.getnframes())
                    self.assertEqual(samples, sources[row["source_audio"]])
                self.assertNotEqual(rows[0]["id"], rows[1]["id"])
                if run:
                    self.assertIn("New slices: 0, Cached slices: 2", result.stdout)

    def test_relative_sources_are_stable_across_working_directories(self):
        outputs = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = {"audio_path": "audios/001.wav", "duration": 1}
                (root / "in.jsonl").write_text(json.dumps(source))
                subprocess.run(
                    [
                        sys.executable, str(SCRIPT), "--input-jsonl", "in.jsonl",
                        "--output-jsonl", "out.jsonl", "--cache-dir", "cache",
                        "--skip-audio",
                    ],
                    cwd=root, check=True, stdout=subprocess.PIPE,
                )
                row = json.loads((root / "out.jsonl").read_text())
                path = row["messages"][0]["content"][0]["input_audio"]["data"]
                outputs.append((row["id"], path))
        self.assertEqual(outputs[0], outputs[1])
