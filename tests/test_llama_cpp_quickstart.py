import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

RUNTIME = Path(__file__).resolve().parents[1] / "runtime/llama.cpp"


class LlamaCppQuickstartTests(unittest.TestCase):
    def test_manual_build_uses_standalone_llama_revision(self):
        cmake = (RUNTIME / "CMakeLists.txt").read_text(encoding="utf-8")
        revision, = re.findall(r"GIT_TAG\s+([0-9a-f]{40})", cmake)
        guide = (RUNTIME / "README.md").read_text(encoding="utf-8")
        build = guide.split("## Quickstart", 1)[1].split("```bash", 1)[1].split("```", 1)[0]
        before_copy = build.split("cp -r", 1)[0]
        self.assertIn(f"git checkout {revision}", before_copy.splitlines())

    def test_manual_conversion_prepares_decoder_weights(self):
        guide = (RUNTIME / "README.md").read_text(encoding="utf-8")
        step = guide.split("**2. Convert weights", 1)[1].split("**3.", 1)[0]
        prepare, convert = step.split("convert_hf_to_gguf.py", 1)
        self.assertIn("model.pt", prepare)
        script = prepare.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "model"
            config = model / "Qwen3-0.6B"
            config.mkdir(parents=True)
            (config / "config.json").write_text("{}", encoding="utf-8")
            weight = torch.tensor([1.0])
            torch.save({"llm.model.norm.weight": weight, "encoder.bias": weight},
                       model / "model.pt")
            subprocess.run([sys.executable, "-", str(model)], cwd=folder,
                           input=script, text=True, check=True)
            decoder = Path(folder) / convert.split()[0]
            self.assertTrue((decoder / "config.json").is_file())
            state = torch.load(decoder / "pytorch_model.bin", weights_only=True)
            self.assertEqual(state, {"model.norm.weight": weight})
