import unittest
import numpy as np
from local import local_transport,geom_head
from run import warp
class Tests(unittest.TestCase):
 def test_compile_geometry(self):
  r=np.random.default_rng(8);x=r.normal(size=(12,64));w=r.normal(size=65);a=30
  np.testing.assert_allclose(np.column_stack([np.ones(len(x)),warp(x,-a)])@w,np.column_stack([np.ones(len(x)),x])@geom_head(w,a),atol=1e-12)
 def test_zero_residual(self):
  r=np.random.default_rng(2);a=r.normal(size=(10,65));q=r.normal(size=(4,65));np.testing.assert_allclose(local_transport(a,np.zeros_like(a),q),0)
 def test_shared_diagonal(self):
  r=np.random.default_rng(1);a=r.normal(size=(40,65));q=r.normal(size=(4,65));p=local_transport(a,.3*a,q,1e-8);np.testing.assert_allclose(p[:,1:],.3*q[:,1:],atol=1e-5)
  # Bias uses a separate unrestricted map. It cannot recover arbitrary out-of-span queries.
  self.assertGreater(np.max(abs(p[:,0]-.3*q[:,0])),.01)
  qspan=r.normal(size=(4,len(a)))@a;np.testing.assert_allclose(local_transport(a,.3*a,qspan,1e-8),.3*qspan,atol=1e-5)
if __name__=='__main__':unittest.main()
