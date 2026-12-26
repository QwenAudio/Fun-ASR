import tempfile
import unittest
from pathlib import Path

from tools import whisper_mix_normalize


class KoreanNormalizerTest(unittest.TestCase):
    def test_grouped_numbers_before_hangul(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.txt"
            output = Path(temp_dir) / "output.txt"
            source.write_text(
                "utt-1 330,000명 6,000명\n"
                "utt-2 1,000,000명 test\n"
                "utt-3 6,0000명\n",
                encoding="utf-8",
            )

            whisper_mix_normalize.normalize_text(source, output)

            self.assertEqual(
                "utt-1\t3 3 0 0 0 0 명 6 0 0 0 명\n"
                "utt-2\t1 0 0 0 0 0 0 명 test\n"
                "utt-3\t6 0 0 0 0 명\n",
                output.read_text(encoding="utf-8"),
            )
