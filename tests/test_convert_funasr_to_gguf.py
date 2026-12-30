import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "runtime/llama.cpp/convert-funasr-to-gguf.py"


class ConvertToGgufTests(unittest.TestCase):
    def test_missing_exporter_stops_before_download(self):
        with tempfile.TemporaryDirectory() as folder:
            script = shutil.copy(SCRIPT, folder)
            result = subprocess.run(
                [sys.executable, "-I", "-S", script, "paraformer", "--wtype", "f16"],
                capture_output=True,
                text=True,
            )

        self.assertEqual(result.returncode, 1)
        self.assertNotIn("downloading", result.stdout)
        self.assertIn("modelscope/FunASR/tree/main/runtime/llama.cpp", result.stderr)
        self.assertIn("cannot find export_paraformer_gguf.py", result.stderr)
