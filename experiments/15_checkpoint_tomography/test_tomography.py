import unittest
import numpy as np
from tomography import recover, compile_head
class Tests(unittest.TestCase):
 def test_exact_recovery(self):
  r=np.random.default_rng(4);x=r.normal(size=(100,6));g=x.T@x/len(x);b=r.normal(size=(6,3));ds=np.exp(r.normal(size=(12,6)));w=np.stack([np.linalg.solve(g+np.diag(d),b) for d in ds]);h,k,rank,_=recover(w,ds,1e-12)
  self.assertEqual(rank,6);np.testing.assert_allclose(h,g,atol=1e-10);np.testing.assert_allclose(k,b,atol=1e-10)
 def test_prune(self):
  g=np.array([[2.,1.],[1.,3.]]);b=np.array([[1.],[2.]]);w=compile_head(g,b,[1],.2);np.testing.assert_allclose(w,[[.625]])
 def test_rank_limit(self):
  g=np.eye(5);b=np.ones((5,1));ds=np.array([[.1]*5,[.2]*5]);w=np.stack([np.linalg.solve(g+np.diag(d),b) for d in ds]);_,_,rank,_=recover(w,ds,1e-12);self.assertEqual(rank,1)
if __name__=='__main__':unittest.main()
