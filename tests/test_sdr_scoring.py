import unittest

from tools.sdr_eval_demo.score_sdr import score_all


class TestSdrScoring(unittest.TestCase):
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

    def test_global_jer_counts_each_speaker_in_empty_hypothesis(self):
        first = {"speaker_id": "A", "start_time": 0, "end_time": 1}
        second = {"speaker_id": "B", "start_time": 1, "end_time": 2}
        missed = {"segments_ref": [first, second], "segments_hyp": []}
        matched = {"segments_ref": [first], "segments_hyp": [first]}

        result = score_all([missed, matched], collar=0.0, frame_rate=100)

        self.assertEqual([row["JER"] for row in result["eval_details"]], [100.0, 0.0])
        self.assertEqual(result["metrics"]["JER_sample_avg"], 50.0)
        self.assertEqual(result["metrics"]["JER"], 66.67)
