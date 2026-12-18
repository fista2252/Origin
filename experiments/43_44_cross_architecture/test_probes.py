import unittest,torch
from probe import coverage
class Tests(unittest.TestCase):
 def test_order_invariant(self):
  g=torch.Generator().manual_seed(4);z=torch.randn(30,7,generator=g);self.assertAlmostEqual(float(coverage(z)),float(coverage(z.flip(0))),places=5)
 def test_diverse_beats_constant(self):
  self.assertGreater(float(coverage(torch.eye(10))),float(coverage(torch.ones(10,10))))
if __name__=='__main__':unittest.main()
