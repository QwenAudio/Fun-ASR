"""Exercise the Windows subtitle command pasted from the five READMEs."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
READMES = ("README.md", "README_zh.md", "README_ja.md", "README_ko.md", "README_vi.md")


def command(text):
    section = text.split('<a id="windows-subtitles"></a>', 1)[1].split('</details>', 1)[0]
    return section.split('```bat\n', 1)[1].split('```', 1)[0]


class WindowsSubtitles(unittest.TestCase):
    def test_desktop_and_nano_are_distinct_in_each_language(self):
        reference = command((ROOT / "README.md").read_text(encoding="utf-8"))
        for filename in READMES:
            with self.subTest(filename):
                text = (ROOT / filename).read_text(encoding="utf-8")
                intro = text.split('<a id="windows-subtitles">', 1)[0]
                locale = "" if filename == "README_zh.md" else "en/"
                self.assertIn(f"https://www.funasr.com/{locale}deploy/llama-cpp.html#windows-subtitles", intro)
                for value in ("FunASR.exe", "SenseVoiceSmall Q8", "SHA-256", "](#windows-subtitles)"):
                    self.assertIn(value, intro)
                self.assertEqual(command(text), reference)
        self.assertIn(r'.\llama-funasr-cli.exe', reference)
        self.assertIn("funasr-encoder-f16.gguf", reference)
        self.assertNotIn('> "meeting.srt"', reference)

    @unittest.skipUnless(os.name == "nt", "Requires cmd.exe")
    def test_failure_retry_and_existing_output(self):
        snippet = command((ROOT / "README.md").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(prefix="字幕 ") as directory:
            work = Path(directory)
            # Keep the real shell, arguments, redirection and file operations.
            (work / "engine.py").write_text(
                """import sys
from pathlib import Path
assert sys.argv[sys.argv.index('-a') + 1] == 'my recording.mp3'
assert '--srt' in sys.argv
Path('called').touch()
mode = sys.argv[1]
if mode == 'race':
    Path('meeting.srt').write_bytes(b'original')
if mode != 'empty':
    sys.stdout.buffer.write(Path('sample.srt').read_bytes())
sys.exit(1 if mode == 'fail' else 0)
""", encoding="utf-8")
            sample = "1\r\n00:00:01,000 --> 00:00:02,000\r\n你好\r\n".encode()
            (work / "sample.srt").write_bytes(sample)
            out = work / "meeting.srt"
            called = work / "called"
            script = snippet.replace(r'.\llama-funasr-cli.exe', '"%PYTHON_EXE%" engine.py %1')
            (work / "demo.cmd").write_text(script, encoding="ascii")

            def run(mode):
                called.unlink(missing_ok=True)
                subprocess.run(
                    ["cmd.exe", "/d", "/c", "demo.cmd", mode], cwd=work, timeout=30,
                    env=dict(os.environ, PYTHON_EXE=sys.executable),
                )
                self.assertEqual(list(work.glob("meeting-*.tmp")), [])

            for mode in ("fail", "empty"):
                run(mode)
                self.assertTrue(called.exists())
                self.assertFalse(out.exists())
            run("success")
            self.assertEqual(out.read_bytes(), sample)
            run("success")
            self.assertFalse(called.exists())
            self.assertEqual(out.read_bytes(), sample)
            out.unlink()
            run("race")
            self.assertEqual(out.read_bytes(), b"original")


if __name__ == "__main__":
    unittest.main()

