import unittest

from tools.sdr_eval_demo.score_sdr import score_all


class TestSdrScoring(unittest.TestCase):
    def test_global_jer_counts_each_speaker_in_empty_hypothesis(self):
        first = {"speaker_id": "A", "start_time": 0, "end_time": 1}
        second = {"speaker_id": "B", "start_time": 1, "end_time": 2}
        missed = {"segments_ref": [first, second], "segments_hyp": []}
        matched = {"segments_ref": [first], "segments_hyp": [first]}

        result = score_all([missed, matched], collar=0.0, frame_rate=100)

        self.assertEqual([row["JER"] for row in result["eval_details"]], [100.0, 0.0])
        self.assertEqual(result["metrics"]["JER_sample_avg"], 50.0)
        self.assertEqual(result["metrics"]["JER"], 66.67)
