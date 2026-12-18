import unittest
import seed_plan

class SeedPlanTests(unittest.TestCase):
    def test_valid_plan(self):
        self.assertTrue(seed_plan.validate())

    def test_truth_arms_are_distinct(self):
        for a, b in zip(seed_plan.TRUTH_RELEVANT, seed_plan.TRUTH_UNRELATED):
            self.assertNotEqual(a, b)

    def test_all_confirmatory_seeds_are_unique(self):
        flat = [s for ns in seed_plan.NAMESPACES for s in ns]
        self.assertEqual(len(flat), 40)
        self.assertEqual(len(flat), len(set(flat)))

    def test_diagnostic_is_disjoint(self):
        self.assertNotIn(seed_plan.DIAGNOSTIC,
                         {s for ns in seed_plan.NAMESPACES for s in ns})

if __name__ == "__main__":
    unittest.main()
