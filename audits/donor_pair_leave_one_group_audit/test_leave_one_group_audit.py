import unittest
from pathlib import Path
from audits.donor_pair_leave_one_group_audit.leave_one_group_audit import analyze

ROOT = Path(__file__).parents[2]


class LeaveOneGroupAuditTests(unittest.TestCase):
    def test_frozen_source_and_counts(self):
        result = analyze(ROOT / "experiments/09_donor_compiler/results.csv")
        self.assertEqual(result["rows"], 1408)
        self.assertEqual(result["source_csv_blob_sha"], "fe6b45bf3b56f819ba167a3fce6d0dc04f94157d")
        self.assertEqual(len(result["conditions"]["32"]["loo"]), 12)
        self.assertEqual(len(result["conditions"]["64"]["loo"]), 12)

    def test_32_label_sign_is_not_stable(self):
        result = analyze(ROOT / "experiments/09_donor_compiler/results.csv")
        c = result["conditions"]["32"]
        self.assertGreater(c["full_mean_group_delta"], 0)
        self.assertLess(c["loo_min"], 0)
        self.assertGreater(c["loo_max"], 0)
        self.assertFalse(c["all_loo_same_sign"])

    def test_64_label_sign_survives_each_group_omission(self):
        result = analyze(ROOT / "experiments/09_donor_compiler/results.csv")
        c = result["conditions"]["64"]
        self.assertAlmostEqual(c["full_mean_group_delta"], -0.0002243118297140784, places=14)
        self.assertLess(c["loo_min"], 0)
        self.assertLess(c["loo_max"], 0)
        self.assertTrue(c["all_loo_same_sign"])


if __name__ == "__main__":
    unittest.main()
