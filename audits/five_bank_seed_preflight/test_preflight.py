import unittest
import numpy as np
from preflight import run, truths

class PreflightTests(unittest.TestCase):
    def test_five_distinct_truth_and_input_streams(self):
        result = run()
        self.assertEqual(len(set(result["truth_sha256"])), 5)
        self.assertEqual(len(set(result["input_sha256"])), 5)
        self.assertEqual(result["distinct_reserved_seed_count"], 20)

    def test_truth_shape_and_finiteness(self):
        x = np.zeros((7, 8), dtype=np.float32)
        y = truths(x, 123)
        self.assertEqual(y.shape, (7, 12))
        self.assertTrue(np.isfinite(y).all())

if __name__ == "__main__":
    unittest.main()
