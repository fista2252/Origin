import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from audit import exact_sign_flip, exact_sign_test, holm_two


class ExactInferenceTests(unittest.TestCase):
    def test_sign_flip_all_equal(self):
        result = exact_sign_flip([-1.0] * 4)
        self.assertEqual(result["extreme"], 2)
        self.assertEqual(result["total"], 16)
        self.assertEqual(result["p_two_sided"], 0.125)

    def test_sign_flip_symmetric_mixed(self):
        result = exact_sign_flip([-1.0, 1.0])
        self.assertEqual(result["p_two_sided"], 1.0)

    def test_sign_test_eleven_of_twelve(self):
        result = exact_sign_test([-1.0] * 11 + [1.0])
        self.assertEqual(result["negative_deltas"], 11)
        self.assertAlmostEqual(result["p_two_sided"], 26 / 4096)

    def test_holm(self):
        self.assertEqual(holm_two([0.0078125, 0.93408203125]),
                         [0.015625, 0.93408203125])


if __name__ == "__main__":
    unittest.main()
