import unittest
import numpy as np
from scipy import ndimage
from sklearn.datasets import load_digits
from run import (
    PRIMITIVES, ADDITION_GRAPH, ROTATION_GRAPH,
    execute_addition, execute_rotation, validate_graph,
)


class SFS001Tests(unittest.TestCase):
    def test_addition_all_pairs(self):
        for a in range(10):
            for b in range(10):
                self.assertEqual(execute_addition(a, b), a + b)

    def test_rotation_matches_scipy_reference(self):
        image = load_digits().images[0].astype(float) / 16.0
        for angle in (15.0, 30.0, 45.0):
            actual = execute_rotation(image, angle)
            expected = ndimage.rotate(
                image, angle, reshape=False, order=1,
                mode="constant", cval=0.0, prefilter=False
            )
            self.assertLess(float(np.sqrt(np.mean((actual - expected) ** 2))), 1e-12)

    def test_addition_ablation_fails_closed(self):
        with self.assertRaises(ValueError):
            validate_graph(ADDITION_GRAPH, set(PRIMITIVES) - {"ADD"})

    def test_rotation_ablation_fails_closed(self):
        with self.assertRaises(ValueError):
            validate_graph(ROTATION_GRAPH, set(PRIMITIVES) - {"BILINEAR_SAMPLE"})


if __name__ == "__main__":
    unittest.main()
