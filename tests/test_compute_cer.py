import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "runtime/llama.cpp/benchmarks/compute_cer.py"


class ComputeCerTest(unittest.TestCase):
    def test_reference_identifiers_match_hypothesis_files(self):
        cases = [
            ({"id": "0072"}, "0072"),
            ({"key": "utt"}, "utt"),
            ({"id": 7}, "007"),
            ({"key": 7}, "007"),
            ({"id": "source", "key": "utt"}, "utt"),
        ]
        for fields, stem in cases:
            with self.subTest(fields=fields), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                refs = root / "refs.json"
                refs.write_text(json.dumps([{**fields, "ref": "가나"}]), encoding="utf-8")
                (root / f"{stem}.txt").write_text("나", encoding="utf-8")
                output = subprocess.check_output(
                    [sys.executable, SCRIPT, "--refs", refs, "--hyp_dir", root],
                    text=True,
                )
                self.assertEqual(output.strip(), "files=1  micro-CER=50.00%")
