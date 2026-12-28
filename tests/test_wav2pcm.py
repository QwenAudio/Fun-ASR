import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "runtime/llama.cpp/tests/wav2pcm.py"


class WavToPcmTests(unittest.TestCase):
    def convert(self, pcm, *args, missing=0):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "input.wav"
            with wave.open(str(path), "wb") as writer:
                writer.setparams((1, 2, 16000, 0, "NONE", ""))
                writer.writeframes(pcm)
            if missing:
                path.write_bytes(path.read_bytes()[:-missing])
            return subprocess.run([sys.executable, str(SCRIPT), str(path), *args], capture_output=True)

    def test_empty_wav_produces_empty_output(self):
        result = self.convert(b"")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, b"")

    def test_truncated_wav_does_not_feed_partial_pcm_to_the_cli(self):
        for missing in (1, 2):
            result = self.convert(bytes(1024), "--chunk-ms", "10", missing=missing)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(b"truncated", result.stderr)
            self.assertEqual(result.stdout, b"")

    def test_chunking_keeps_the_short_final_block(self):
        pcm = bytes(range(256)) * 5
        result = self.convert(pcm, "--chunk-ms", "30")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, pcm)
