import unittest
import numpy as np
from solver import select_poly, nonlinear, adaptive, predict, ranks
class TestSolver(unittest.TestCase):
 def test_polynomial(self):
  r=np.random.default_rng(5);z=r.normal(size=(100,5));y=.7*z[:,1]-.4*z[:,3]+z[:,1]*z[:,3];s=select_poly(z,y);self.assertEqual(s['ids'],(1,3));self.assertLess(np.mean((predict(z,s)-y)**2),1e-4)
 def test_saturation(self):
  r=np.random.default_rng(7);z=r.normal(size=(100,5));t=z[:,1]-.7*z[:,3];y=np.tanh(2*t+.2)+.15*t;s=nonlinear(z,y,'tanh');self.assertLess(np.mean((predict(z,s)-y)**2),.001)
 def test_adaptive_linear(self):
  r=np.random.default_rng(9);z=r.normal(size=(64,5));y=z[:,1]+z[:,2];s=adaptive(z,y);self.assertEqual(s['kind'],'poly');self.assertLess(np.mean((predict(z,s)-y)**2),1e-4)
 def test_rank_invariance(self):
  r=np.random.default_rng(1);z=r.normal(size=(40,5));y=z[:,2]+z[:,3];self.assertEqual(ranks(z,y,False)[0][1],ranks(z*2+7,y,False)[0][1])
if __name__=='__main__': unittest.main()
