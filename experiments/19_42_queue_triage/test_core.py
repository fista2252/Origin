import unittest
import numpy as np
from core import recover, canon, forward, expand, circular_interp
class Tests(unittest.TestCase):
 def test_recover(self):
  r=np.random.default_rng(1); a=r.normal(size=(20,7));g=a.T@a; q=np.eye(7);np.testing.assert_allclose(recover(q,g@q),g,atol=1e-9)
 def test_canon(self):
  r=np.random.default_rng(2);w=r.normal(size=(5,4));b=r.normal(size=4);v=r.normal(size=(4,2));c=r.normal(size=2);x=r.normal(size=(40,5));s=r.uniform(.3,3,4);p=[2,0,3,1];m=(w,b,v,c);n=((w*s)[:,p],(b*s)[p],(v/s[:,None])[p],c);np.testing.assert_allclose(forward(x,m),forward(x,canon(n)),atol=1e-12);[np.testing.assert_allclose(a,b,atol=1e-12) for a,b in zip(canon(m),canon(n))]
 def test_expand(self):
  r=np.random.default_rng(3);m=(r.normal(size=(5,4)),r.normal(size=4),r.normal(size=(4,2)),r.normal(size=2));x=r.normal(size=(10,5));np.testing.assert_allclose(forward(x,m),forward(x,expand(m,9)),atol=1e-12)
 def test_interp(self):
  np.testing.assert_allclose(circular_interp(np.array([0.,np.pi]),np.array([[0.],[2.]]),1.5*np.pi),[1.])
if __name__=='__main__':unittest.main()
