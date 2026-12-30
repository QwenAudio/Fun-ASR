import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.sdr_eval_demo import score_sdr
from tools.sdr_eval_demo.score_sdr import levenshtein, main, score_all, segments_to_frames, tc_levenshtein, tokenize


class TestSdrScoring(unittest.TestCase):
    def test_der_keeps_false_alarm_time_from_silent_chunks(self):
        speech = {"speaker_id": "A", "start_time": 0, "end_time": 2}
        noise = {"speaker_id": "X", "start_time": 0, "end_time": 0.5}
        matched = {"segments_ref": [speech], "segments_hyp": [speech]}
        false_alarm = {"segments_ref": [], "segments_hyp": [noise]}
        silent = {"segments_ref": [], "segments_hyp": []}

        result = score_all([matched, false_alarm, silent], collar=0, frame_rate=100)
        self.assertEqual(result["metrics"]["DER"], 25.0)
        self.assertEqual(result["metrics"]["DER_fa"], 25.0)
        self.assertEqual([d["DER"] for d in result["eval_details"]], [0.0, 100.0, 0.0])

        for chunk, expected in ((silent, 0.0), (false_alarm, 100.0)):
            metrics = score_all([chunk], collar=0, frame_rate=100)["metrics"]
            self.assertEqual(metrics["DER"], expected)
            self.assertEqual(metrics["DER_fa"], expected)

    def test_katakana_middle_dot_is_a_separator(self):
        self.assertEqual(tokenize("ダルル・バディア"), list("ダルルバディア"))
        self.assertEqual(tokenize("ABC・DEF"), ["abc", "def"])
        self.assertEqual(tokenize("コーヒー・ティー", "char"), list("コーヒーティー"))

    def test_alignment_keeps_the_edit_breakdown_on_ties(self):
        # Two substitutions and delete + match + insert cost the same.
        self.assertEqual(
            levenshtein(list("ab"), list("ba")),
            {"errors": 2, "length": 2, "ins": 0, "del": 0, "sub": 2, "cor": 0},
        )
        self.assertEqual(
            levenshtein(list("aba"), list("bab")),
            {"errors": 2, "length": 3, "ins": 1, "del": 1, "sub": 0, "cor": 2},
        )

    def test_alignment_with_empty_speaker_and_touching_intervals(self):
        self.assertEqual(levenshtein([], ["a", "b"])["ins"], 2)
        self.assertEqual(tc_levenshtein(["a"], [], [(0, 1)], [])["del"], 1)
        self.assertEqual(
            tc_levenshtein(["a"], ["a"], [(0, 1)], [(1, 2)]),
            {"errors": 2, "length": 1, "ins": 1, "del": 1, "sub": 0, "cor": 0},
        )

    def test_jer_matches_dense_frames_for_overlapping_and_clipped_turns(self):
        def turn(speaker, start, end):
            return {"speaker_id": speaker, "start_time": start, "end_time": end}

        ref = [turn("b", 0.12, 0.46), turn("a", -0.1, 0.29),
               turn("a", 0.23, 0.58), turn("c", 0.584, 0.589)]
        hyp = [turn("x", 0.05, 0.25), turn("y", 0.18, 0.477),
               turn("x", 0.25, 0.57)]
        for rate in (1, 10, 100, 1000):
            with self.subTest(rate=rate):
                dense_ref, _ = segments_to_frames(ref, 0.589, rate)
                dense_hyp, _ = segments_to_frames(hyp, 0.589, rate)
                expected = score_sdr.compute_jer(dense_ref, dense_hyp)
                scores = score_sdr.score_sample(
                    {"segments_ref": ref, "segments_hyp": hyp}, frame_rate=rate)
                self.assertEqual(scores["jer"], expected)
                self.assertEqual(scores["n_ref_spk"], 3)

    def test_jer_uses_activity_changes_for_long_turns(self):
        ref = {"speaker_id": "a", "start_time": 0, "end_time": 600}
        hyp = {"speaker_id": "x", "start_time": 150, "end_time": 600}
        sample = {"segments_ref": [ref], "segments_hyp": [hyp]}
        with patch.object(score_sdr, "compute_jer", wraps=score_sdr.compute_jer) as score:
            result = score_sdr.score_sample(sample, frame_rate=1000)
        self.assertEqual(result["jer"]["per_spk_jer"], [25.0])
        for matrix in score.call_args.args[:2]:
            self.assertEqual(matrix.shape, (2, 1))

    def test_jer_keeps_a_single_frame_on_decimal_boundaries(self):
        for start, end, ms in ((0.57, 0.58, 10), (0.33, 0.36, 30)):
            with self.subTest(ms=ms):
                speech = {"speaker_id": "A", "start_time": start, "end_time": end}
                sample = {"segments_ref": [speech], "segments_hyp": [speech]}
                result = score_all([sample], collar=0, frame_rate=1000 / ms)
                self.assertEqual(result["metrics"]["JER"], 0.0)

    def test_frames_exclude_partial_tail_and_use_half_open_intervals(self):
        speech = {"speaker_id": "A", "start_time": 0.001, "end_time": 0.02}
        frames, _ = segments_to_frames([speech], duration=0.039, frame_rate=100)
        self.assertEqual(frames[:, 0].tolist(), [0, 1, 0])

    def test_cli_uses_requested_jer_resolution(self):
        sample = {
            "id": "half",
            "segments_ref": [{"speaker_id": "A", "start_time": 0, "end_time": 3}],
            "model_infer_result": "[X|0-1.5] hello",
        }
        with tempfile.TemporaryDirectory() as folder:
            for ms in (10, 30, 1500):
                source = Path(folder) / f"pred_{ms}.jsonl"
                source.write_text(json.dumps(sample) + "\n", encoding="utf-8")
                argv = ["score_sdr.py", "--input", str(source), "--resolution", str(ms)]
                with self.subTest(ms=ms), patch.object(sys, "argv", argv):
                    main()
                    output = source.with_name(f"pred_{ms}_resolved.json")
                    results = json.loads(output.read_text(encoding="utf-8"))["results"]
                    self.assertEqual(results["eval_params"]["frame_resolution_ms"], ms)
                    self.assertEqual(results["metrics"]["JER"], 50.0)

    def test_jer_details_use_the_assignment_and_keep_missed_speakers(self):
        sample = {
            "id": "split",
            "segments_ref": [
                {"speaker_id": "B", "start_time": 2, "end_time": 4},
                {"speaker_id": "A", "start_time": 0, "end_time": 2},
                {"speaker_id": "C", "start_time": 4, "end_time": 5},
            ],
            "model_infer_result": "[X|2-3] second\n[Y|0-2] first",
        }
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "test.jsonl"
            output = Path(folder) / "test_resolved.json"
            source.write_text(json.dumps(sample) + "\n", encoding="utf-8")
            args = ["score_sdr.py", "--input", str(source), "--collar", "0", "0.25"]
            with patch.object(sys, "argv", args):
                main()
            plain = json.loads(output.read_text(encoding="utf-8"))["results"]
            with patch.object(sys, "argv", [*args, "--jer-details"]):
                main()
            rich = json.loads(output.read_text(encoding="utf-8"))["results"]
            speakers = rich["eval_details"][0].pop("JER_speakers")
            self.assertEqual(rich, plain)
            self.assertEqual(speakers, [
                {"reference": "A", "hypothesis": "Y", "JER": 0.0,
                 "reference_frames": 200, "hypothesis_frames": 200, "intersection_frames": 200},
                {"reference": "B", "hypothesis": "X", "JER": 50.0,
                 "reference_frames": 200, "hypothesis_frames": 100, "intersection_frames": 100},
                {"reference": "C", "hypothesis": None, "JER": 100.0,
                 "reference_frames": 100, "hypothesis_frames": 0, "intersection_frames": 0},
            ])

    def test_jer_details_for_silence_and_nonoverlapping_speakers(self):
        speech = {"speaker_id": "A", "start_time": 0, "end_time": 1}
        later = {"speaker_id": "X", "start_time": 1, "end_time": 2}
        cases = [{"segments_ref": [speech]}, {"segments_ref": [speech], "segments_hyp": [later]},
                 {"segments_hyp": [later]}, {}]
        details = score_all(cases, 0, 10, jer_details=True)["eval_details"]
        for row in details[:2]:
            self.assertEqual(row["JER_speakers"][0]["reference_frames"], 10)
            self.assertIsNone(row["JER_speakers"][0]["hypothesis"])
            self.assertEqual(row["JER_speakers"][0]["JER"], 100.0)
        for row in details[2:]:
            self.assertEqual(row["JER_speakers"], [])

    def test_invalid_resolution_fails_before_writing_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "pred.jsonl"
            source.write_text("{}\n", encoding="utf-8")
            for ms in ("0", "-10", "inf", "nan", "1e-310"):
                argv = ["score_sdr.py", "--input", str(source), "--resolution", ms]
                with self.subTest(ms=ms), patch.object(sys, "argv", argv):
                    with self.assertRaises(SystemExit) as error:
                        main()
                    self.assertEqual(error.exception.code, 2)
                    self.assertEqual(list(Path(folder).iterdir()), [source])

    def test_invalid_scoring_bounds_do_not_write_results(self):
        cases = (
            ["--collar", "0", "nan"],
            ["--collar", "-0.25"],
            ["--tcp-collar", "inf"],
            ["--tcp-collar", "-1"],
            ["--hallu-ratio", "inf"],
            ["--trunc-ratio", "nan"],
            ["--trunc-ratio", "-0.5"],
            ["--trunc-ratio", "2", "--hallu-ratio", "1"],
        )
        for flags in cases:
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as folder:
                source = Path(folder) / "pred.jsonl"
                source.write_text("{}\n", encoding="utf-8")
                argv = ["score_sdr.py", "--input", str(source), *flags]
                with patch.object(sys, "argv", argv), self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)
                self.assertEqual(list(Path(folder).iterdir()), [source])

    def test_der_matches_speakers_only_on_scored_time(self):
        sample = {
            "segments_ref": [{"speaker_id": "A", "start_time": 0, "end_time": 1}],
            "segments_hyp": [
                {"speaker_id": "X", "start_time": 0, "end_time": 0.3},
                {"speaker_id": "Y", "start_time": 0.3, "end_time": 0.7},
                {"speaker_id": "X", "start_time": 0.7, "end_time": 1},
            ],
        }
        full = score_all([sample], collar=0.0, frame_rate=100)
        cropped = score_all([sample], collar=0.3, frame_rate=100)

        # X wins on the full second, but only Y occurs outside the collars.
        self.assertEqual(full["metrics"]["DER"], 40.0)
        self.assertEqual(cropped["metrics"]["DER"], 0.0)
        self.assertEqual(cropped["eval_details"][0]["DER_spk_err"], 0.0)
        self.assertEqual(cropped["metrics"]["JER"], full["metrics"]["JER"])

    def test_cli_keeps_word_scores_in_input_order_for_repeated_ids(self):
        reference = [{"speaker_id": "A", "start_time": 0, "end_time": 1,
                      "raw_transcript": "hello"}]
        rows = [
            {"id": "same", "segments_ref": reference, "model_infer_result": "[X|0-1] hello"},
            {"id": "same", "segments_ref": reference, "model_infer_result": "[X|0-1] bye"},
            {"segments_ref": reference, "model_infer_result": ""},
            {"segments_ref": reference, "model_infer_result": "[X|0-1] hello"},
        ]
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "pred.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            with patch.object(sys, "argv", ["score_sdr.py", "--input", str(source)]):
                main()
            result = json.loads(source.with_name("pred_resolved.json").read_text(encoding="utf-8"))
        details = result["results"]["eval_details"]
        self.assertEqual([d["id"] for d in details], ["same", "same", "", ""])
        for key in ("WER", "cpWER", "tcpWER"):
            self.assertEqual([d[key] for d in details], [0, 100, 100, 0])
        self.assertEqual([d["status"] for d in details], ["clean", "clean", "trunc", "clean"])

    def test_global_jer_counts_each_speaker_in_empty_hypothesis(self):
        first = {"speaker_id": "A", "start_time": 0, "end_time": 1}
        second = {"speaker_id": "B", "start_time": 1, "end_time": 2}
        missed = {"segments_ref": [first, second], "segments_hyp": []}
        matched = {"segments_ref": [first], "segments_hyp": [first]}

        result = score_all([missed, matched], collar=0.0, frame_rate=100)

        self.assertEqual([row["JER"] for row in result["eval_details"]], [100.0, 0.0])
        self.assertEqual(result["metrics"]["JER_sample_avg"], 50.0)
        self.assertEqual(result["metrics"]["JER"], 66.67)
