import re
import unittest
from pathlib import Path

RUNTIME = Path(__file__).resolve().parents[1] / "runtime/llama.cpp"


class LlamaCppQuickstartTests(unittest.TestCase):
    def test_manual_build_uses_standalone_llama_revision(self):
        cmake = (RUNTIME / "CMakeLists.txt").read_text(encoding="utf-8")
        revision, = re.findall(r"GIT_TAG\s+([0-9a-f]{40})", cmake)
        guide = (RUNTIME / "README.md").read_text(encoding="utf-8")
        build = guide.split("## Quickstart", 1)[1].split("```bash", 1)[1].split("```", 1)[0]
        before_copy = build.split("cp -r", 1)[0]
        self.assertIn(f"git checkout {revision}", before_copy.splitlines())
