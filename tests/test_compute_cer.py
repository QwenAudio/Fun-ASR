import json
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "runtime/llama.cpp/benchmarks/compute_cer.py"


class ComputeCerTest(unittest.TestCase):
    def test_benchmark_examples_write_text_directly(self):
        readme = SCRIPT.with_name("README.md").read_text(encoding="utf-8")
        for tool, decoder in (
            ("sensevoice", "detok.py"),
            ("paraformer", "detok_paraformer.py"),
        ):
            with self.subTest(tool=tool):
                command = next(
                    line for line in readme.splitlines() if f"llama-funasr-{tool} " in line
                )
                args = shlex.split(command)
                self.assertNotIn("--ids", args)
                self.assertEqual(args[-2:], [">", "$k.txt"])
                self.assertNotIn(decoder, readme)

    def test_edits_between_common_prefixes_and_suffixes(self):
        import runpy

        distance = runpy.run_path(str(SCRIPT))["edist"]
        for left, right, expected in [
            ("前中后", "前后", 1),
            ("前甲乙后", "前乙甲后", 2),
            ("abcabc", "abc", 3),
            ("aaaa", "aaaa", 0),
            ("", "你好", 2),
        ]:
            with self.subTest(left=left, right=right):
                self.assertEqual(distance(left, right), expected)
                self.assertEqual(distance(right, left), expected)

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


class ScoringCoverageTest(unittest.TestCase):
    def score(self, refs, transcripts, *, timing=None, isolated=False, folder="hyps"):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ref_path = root / "refs.json"
            ref_path.write_text(json.dumps(refs), encoding="utf-8")
            hyps = root / folder
            hyps.mkdir()
            for name, text in transcripts.items():
                (hyps / f"{name}.txt").write_text(text, encoding="utf-8")
            cmd = [sys.executable]
            if isolated:
                cmd.append("-S")
            cmd.extend([SCRIPT, "--refs", ref_path, "--hyp_dir", hyps])
            if timing is not None:
                times = root / "times.txt"
                times.write_text(timing, encoding="utf-8")
                cmd.extend(["--time_file", times])
            return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")

    def test_no_match_has_no_score(self):
        result = self.score([{"id": "0072", "ref": "你好"}], {"072": "你好"})
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("micro-CER", result.stdout)
        self.assertIn("No matching", result.stderr)
        self.assertIn("0072.txt", result.stderr)

    def test_empty_normalized_reference_has_no_score(self):
        result = self.score([{"key": "a", "ref": "<|zh|>。"}], {"a": ""})
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("micro-CER", result.stdout)
        self.assertIn("no reference characters", result.stderr)

    def test_invalid_references_are_rejected_before_matching(self):
        for record in (None, {"id": "b"}, {"id": "b", "ref": None}, {"id": "b", "ref": 123}):
            for include_b in (False, True):
                with self.subTest(record=record, include_b=include_b):
                    transcripts = {"a": "ok"}
                    if include_b:
                        transcripts["b"] = "123"
                    result = self.score([{"id": "a", "ref": "ok"}, record], transcripts, isolated=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("Reference 2", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertEqual(result.stdout, "")

    def test_reference_input_must_be_an_array(self):
        result = self.score({"id": "a", "ref": "ok"}, {"a": "ok"})
        self.assertEqual(result.returncode, 2)
        self.assertIn("JSON array", result.stderr)

    def test_integer_key_overrides_string_source_id(self):
        result = self.score([{"id": "recording", "key": 7, "ref": "ok"}], {"007": "ok"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "files=1  micro-CER=0.00%")

    def test_partial_result_warns_about_missing_files(self):
        refs = [{"id": "a", "ref": "abcd"}, {"id": "b", "ref": "abc"}]
        result = self.score(refs, {"a": "abc", "unrelated": "xyz"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "files=1  micro-CER=25.00%")
        self.assertIn("1 of 2", result.stderr)
        self.assertIn("b.txt", result.stderr)

    def test_colliding_stems_do_not_overwrite_references(self):
        refs = [{"id": 7, "ref": "a"}, {"key": "007", "ref": "b"}]
        result = self.score(refs, {"007": "b"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Duplicate", result.stderr)
        self.assertNotIn("micro-CER", result.stdout)

    def test_no_identifier(self):
        result = self.score([{"ref": "a"}], {"None": "a"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("id", result.stderr)
        self.assertIn("key", result.stderr)

    def test_micro_average_and_timing_without_site_packages(self):
        refs = [
            {"id": "说话人.甲", "ref": "你好！", "duration": 3},
            {"key": 7, "ref": "ABCD", "duration": 1},
        ]
        result = self.score(
            refs,
            {"说话人.甲": "<|zh|>好", "007": "abcd", "extra": "ignored"},
            timing="说话人.甲 0.75\n007 0.25\n",
            isolated=True,
            folder="clips [1]",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertEqual(result.stdout.strip(), "files=2  micro-CER=16.67%  RTF=0.2500 (4.0x real-time)")

    def test_timing_preserves_spaces_in_transcript_stems(self):
        refs = [
            {"id": "회의", "ref": "가", "duration": 4},
            {"id": "회의 2", "ref": "나", "duration": 8},
        ]
        for timing in ("회의 0.5\n회의 2 2.5\n", "회의 2 2.5\n회의 0.5\n"):
            with self.subTest(timing=timing):
                result = self.score(refs, {"회의": "가", "회의 2": "나"}, timing=timing)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), "files=2  micro-CER=0.00%  RTF=0.2500 (4.0x real-time)")

    def test_rtf_uses_only_matched_timing_and_duration(self):
        refs = [
            {"id": "timed", "ref": "甲乙", "duration": 4},
            {"id": "no duration", "ref": "丙"},
            {"id": "no timing", "ref": "丁", "duration": 8},
        ]
        transcripts = {"timed": "甲乙", "no duration": "", "no timing": "丁"}
        result = self.score(refs, transcripts, timing="timed 1\nno duration 3\n", isolated=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "files=3  micro-CER=25.00%  RTF=0.2500 (4.0x real-time)")

        result = self.score(refs, transcripts, timing="no duration 3\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "files=3  micro-CER=25.00%")

    def test_exact_and_empty_files_both_count(self):
        refs = [{"key": "u", "ref": "你好"}]
        for text, expected in (("你好", "0.00%"), ("", "100.00%")):
            with self.subTest(text=text):
                result = self.score(refs, {"u": text})
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), f"files=1  micro-CER={expected}")

    def test_invalid_optional_timing_does_not_change_other_scores(self):
        for duration, runtime in (
            (True, "1"), (False, "1"),
            (None, "1"), ("unknown", "1"), (0, "1"), ("NaN", "1"), ("inf", "1"),
            (4, "nan"), (4, "inf"), (4, "-0.1"),
        ):
            with self.subTest(duration=duration, runtime=runtime):
                refs = [
                    {"id": "a", "ref": "甲", "duration": "2"},
                    {"id": "b", "ref": "乙", "duration": duration},
                ]
                result = self.score(refs, {"a": "甲", "b": ""}, timing=f"a 0.5\nb {runtime}\n", isolated=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), "files=2  micro-CER=50.00%  RTF=0.2500 (4.0x real-time)")
                self.assertIn("RTF excludes 1", result.stderr)

    def test_empty_list_has_no_score(self):
        result = self.score([], {})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("reference list is empty", result.stderr)
        self.assertNotIn("micro-CER", result.stdout)
