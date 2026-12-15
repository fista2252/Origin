import unittest
import numpy as np
from bridge import ridge, transport, augmented, predict
class Tests(unittest.TestCase):
 def test_folded_bridge_equals_distillation(self):
  r=np.random.default_rng(1);x=r.normal(size=(40,7));z=r.normal(size=(40,9));w=r.normal(size=(10,5));q=r.normal(size=(20,7))
  np.testing.assert_allclose(predict(q,transport(x,z,w,.02)),predict(q,ridge(x,predict(z,w),.02)),atol=1e-11)
 def test_exact_affine(self):
  r=np.random.default_rng(2);x=r.normal(size=(50,4));w=r.normal(size=(5,3));np.testing.assert_allclose(predict(x,ridge(x,predict(x,w),0)),predict(x,w),atol=1e-10)
 def test_augmented_affine(self):
  r=np.random.default_rng(3);x=r.normal(size=(30,6));xp=x+r.normal(size=x.shape)*.2;w=r.normal(size=(7,3));np.testing.assert_allclose(augmented(x,xp,predict(x,w),predict(xp,w),0),w,atol=1e-10)
if __name__=='__main__':unittest.main()
