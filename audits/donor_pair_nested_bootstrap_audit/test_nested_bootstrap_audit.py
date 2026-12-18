import unittest
from pathlib import Path
from audits.donor_pair_nested_bootstrap_audit.nested_bootstrap_audit import load,summary
ROOT=Path(__file__).parents[2]
class AuditTests(unittest.TestCase):
 def test_structure_and_points(self):
  count,m=load(ROOT/"experiments/09_donor_compiler/results.csv")
  self.assertEqual(count,1408)
  self.assertEqual(len(m[32]),12)
  self.assertTrue(all(len(x)==2 for x in m[32]))
  a=summary(m[32],32); b=summary(m[64],64)
  self.assertAlmostEqual(a["mean_group_delta"],0.00011282315149736164,places=14)
  self.assertAlmostEqual(a["median_group_delta"],-0.00010363487821026971,places=14)
  self.assertAlmostEqual(b["mean_group_delta"],-0.0002243118297140784,places=14)
  self.assertAlmostEqual(b["median_group_delta"],-0.00024553263340871406,places=14)
  self.assertEqual(a["compiler_wins_out_of_24"],16)
  self.assertEqual(b["compiler_wins_out_of_24"],18)
 def test_nested_interval_sensitivity(self):
  _,m=load(ROOT/"experiments/09_donor_compiler/results.csv")
  a=summary(m[32],32)
  self.assertLess(a["nested_seed_sensitivity_95"][0],a["group_bootstrap_95"][0])
  self.assertGreater(a["nested_seed_sensitivity_95"][1],a["group_bootstrap_95"][1])
if __name__=="__main__":unittest.main()
