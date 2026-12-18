import unittest
import numpy as np
from solver import ranks,predict
from fast import fast_ranks,fit_grid,adaptive_fast
class Tests(unittest.TestCase):
 def test_equivalent_rank(self):
  r=np.random.default_rng(17);z=r.normal(size=(32,12));y=z[:,1]*z[:,3]+z[:,4]
  a,b=ranks(z,y),fast_ranks(z,y)
  self.assertEqual([x[1] for x in a],[x[1] for x in b]);np.testing.assert_allclose([x[0] for x in a],[x[0] for x in b],rtol=1e-11)
 def test_link(self):
  r=np.random.default_rng(18);z=r.normal(size=(128,4));y=np.tanh(1.5*z[:,1])+.2*z[:,1]
  s=fit_grid(z[:64],y[:64],'tanh',[(1,)])
  self.assertLess(np.mean((predict(z[64:],s)-y[64:])**2),.005)
 def test_poly(self):
  r=np.random.default_rng(12);z=r.normal(size=(128,4));y=z[:,0]+.8*z[:,2]*z[:,0]
  s=adaptive_fast(z[:64],y[:64]);self.assertEqual(s['kind'],'poly');self.assertLess(np.mean((predict(z[64:],s)-y[64:])**2),.001)
 def test_constant(self):
  z=np.ones((32,4));y=np.ones(32)*3;s=adaptive_fast(z,y);np.testing.assert_allclose(predict(z,s),y)
if __name__=='__main__':unittest.main()
