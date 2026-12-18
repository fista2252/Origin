import unittest
from pathlib import Path

from audit import find_common_mode_offset


class CommonModeOffsetAuditTests(unittest.TestCase):
    def test_experiment_09_uses_scalar_offset(self):
        path = Path("experiments/09_donor_compiler/benchmark.py")
        if not path.exists():
            self.skipTest("Run from repository root.")
        self.assertTrue(find_common_mode_offset(path))

    def test_vector_noise_is_not_misclassified(self):
        path = Path("audits/target_common_mode_offset_audit/_vector_noise_fixture.py")
        self.assertFalse(find_common_mode_offset(path))


if __name__ == "__main__":
    unittest.main()
