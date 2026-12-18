import unittest
import numpy as np
from transport import transport, interpolation, fit_head, features
class Tests(unittest.TestCase):
 def test_exact_linear_transport(self):
  rng=np.random.default_rng(1);a=rng.normal(size=(40,8));T=rng.normal(size=(8,8));q=rng.normal(size=(5,8));np.testing.assert_allclose(transport(a,a@T,q,1e-10),q@T,atol=1e-8)
 def test_zero_residual(self):
  a=np.eye(4);np.testing.assert_allclose(transport(a,np.zeros_like(a),a,.1),0)
 def test_interpolation(self):
  np.testing.assert_allclose(interpolation(np.array([1.,2.]),np.array([3.,6.]),.25),[1.5,3.])
 def test_complete_model(self):
  x=np.array([[1.,2.],[3.,4.],[2.,1.]]);W=np.array([[1.,-1.],[2.,1.]]);b=np.array([0.,.5]);z=features(x,W,b);y=np.array([1.,-1.,.5]);w=fit_head(z,y,.1);self.assertEqual(w.shape,(5,));self.assertTrue(np.isfinite(z@w).all())
if __name__=='__main__':unittest.main()
