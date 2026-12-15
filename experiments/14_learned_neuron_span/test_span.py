import unittest
import numpy as np
from span import canonical, logits, pick, fit_map
class Tests(unittest.TestCase):
 def test_canonical(self):
  rng=np.random.default_rng(3); x=rng.normal(size=(20,4)); a=rng.normal(size=(6,5)); v=rng.normal(size=6); c=.2
  z=canonical(a,v,c); np.testing.assert_allclose(logits(x,z),np.maximum(np.c_[x,np.ones(len(x))]@a.T,0)@v+c,atol=1e-12)
 def test_coverage(self):
  a=np.array([[[1.,0.]],[[1.,0.]],[[0.,1.]]]); q=np.eye(2)
  self.assertEqual(set(pick(a,q,2,'coverage',np.random.default_rng(1))),{0,2})
 def test_linear_recovery(self):
  r=np.random.default_rng(8); a=r.normal(size=(40,4)); t=r.normal(size=(4,4)); q=r.normal(size=(8,4)); np.testing.assert_allclose(fit_map(a,a@t,q,1e-10),q@t,atol=1e-8)
if __name__=='__main__':unittest.main()
