import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "tools/sdr_eval_demo/split_chunks_by_dur_sdr.py"


class TestSdrChunking(unittest.TestCase):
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
