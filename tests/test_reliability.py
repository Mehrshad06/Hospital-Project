import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sleeplab import dataset, features, inference


class ReliabilityTests(unittest.TestCase):
    def test_review_file_required_for_training(self):
        with patch.object(pd, "read_csv", return_value=pd.DataFrame({"rec_id": ["a"]})), \
                patch.object(Path, "exists", return_value=False):
            with self.assertRaises(FileNotFoundError):
                dataset.recordings(reviewed_only=True)
            self.assertFalse(dataset.recordings().labels_reviewed.any())

    def test_only_explicit_review_is_accepted(self):
        rec = pd.DataFrame({"rec_id": ["a", "b", "c", "d"]})
        audit = pd.DataFrame({"rec_id": ["a", "b", "c"], "labels_reviewed": [True, False, None],
                              "review_evidence": ["manual"] * 3})
        with patch.object(pd, "read_csv", side_effect=[rec, audit]), patch.object(Path, "exists", return_value=True):
            self.assertEqual(dataset.recordings(reviewed_only=True).rec_id.tolist(), ["a"])

    def test_duplicate_audit_rejected(self):
        rec = pd.DataFrame({"rec_id": ["a"]})
        audit = pd.DataFrame({"rec_id": ["a", "a"], "labels_reviewed": [True, False], "review_evidence": ["x", "x"]})
        with patch.object(pd, "read_csv", side_effect=[rec, audit]), patch.object(Path, "exists", return_value=True):
            with self.assertRaises(pd.errors.MergeError):
                dataset.recordings(reviewed_only=True)

    def test_missing_measurements_are_unknown_not_negative(self):
        for missing in [None, float("nan"), float("inf")]:
            s = {"estimated_AHI": missing, "sleep_efficiency_pct": missing, "T90_pct_of_sleep": missing}
            out = inference.NightPredictor._diagnoses(s, 6)
            for v in out.values():
                self.assertIsNone(v["present"])
        s = {"estimated_AHI": 15, "sleep_efficiency_pct": 85, "T90_pct_of_sleep": 0}
        out = inference.NightPredictor._diagnoses(s, 6)
        self.assertTrue(out["moderate_to_severe_OSA (AHI >= 15/h)"]["present"])
        self.assertFalse(out["sleep_related_hypoxemia (T90 >= 10 %)"]["present"])

    def test_unknown_position_never_enters_subindices(self):
        # 20 min lateral, 20 min unknown with many events: unknown time must not dilute/inflate lateral AHI.
        n = 80
        ep = pd.DataFrame({"stage": ["N2"] * n, "expected_events": [1.] * 40 + [10.] * 40})
        f = pd.DataFrame({"pos_supine": np.zeros(n), "pos_lateral": [1.] * 40 + [0.] * 40,
                          "pos_prone_upright": np.zeros(n)})
        out = inference.NightPredictor._sub_indices(ep, f, ep.stage.eq("N2"), lambda x: x)
        self.assertEqual(out["AHI_nonsupine"], 120.)
        self.assertIsNone(out["AHI_supine"])
        self.assertIsNone(out["positional_OSA_suggested"])
        self.assertFalse(any(m.any() for m in features.position_masks(pd.DataFrame(index=range(n)))))

    def test_oximetry_requires_valid_sleep_samples(self):
        ep = pd.DataFrame({"stage": ["W", "N2"]})
        for s in [np.full(60, np.nan), np.r_[np.full(30, 97.), np.full(30, np.nan)]]:
            self.assertTrue(all(v is None for v in inference.NightPredictor._oximetry(s, ep).values()))

    def test_json_has_no_nonstandard_numbers(self):
        out = inference.json_safe({"a": np.nan, "b": [np.inf, np.float32(1)], "c": np.bool_(True)})
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), {"a": None, "b": [None, 1.], "c": True})


if __name__ == "__main__":
    unittest.main()
