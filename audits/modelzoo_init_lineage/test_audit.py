import unittest

from audit import initialized_state_hash, run


class InitializationLineageTests(unittest.TestCase):
    def test_same_seed_reconstructs_identically(self):
        first, count1 = initialized_state_hash(42)
        second, count2 = initialized_state_hash(42)
        self.assertEqual(first, second)
        self.assertEqual(count1, count2)
        self.assertEqual(count1, 2464)

    def test_different_seeds_change_initial_state(self):
        hashes = {initialized_state_hash(seed)[0] for seed in (1, 2, 3, 42, 999, 1000)}
        self.assertEqual(len(hashes), 6)

    def test_frozen_six_seed_gate(self):
        result = run([1, 2, 3, 42, 999, 1000])
        self.assertTrue(result["same_seed_pairs_equal"])
        self.assertTrue(result["distinct_seeds_distinct_hashes"])
        self.assertTrue(all(row["parameter_count"] == 2464 for row in result["records"]))


if __name__ == "__main__":
    unittest.main()
