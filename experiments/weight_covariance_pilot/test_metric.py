import unittest
import numpy as np
from metric import gram, prior

class TestMetric(unittest.TestCase):
    def test_isotropic(self):
        w=np.array([[1.,0.],[0.,1.],[-1.,0.]])
        np.testing.assert_allclose(gram(w,np.eye(2)),[[.5,1/(2*np.pi),0],[1/(2*np.pi),.5,1/(2*np.pi)],[0,1/(2*np.pi),.5]],atol=1e-12)
    def test_diagonal(self):
        w=np.array([[2.,0.],[0.,1.]])
        np.testing.assert_allclose(np.diag(gram(w,np.diag([3.,4.]))),[6,2])
    def test_prior(self):
        r=np.random.default_rng(10); w=r.normal(size=(12,8)); v=r.normal(size=(12,3))
        for mode in ('diag','full'):
            a=prior(w,v,mode)
            self.assertAlmostEqual(np.trace(a),8)
            self.assertGreater(np.linalg.eigvalsh(a).min(),.49)
            np.testing.assert_allclose(a,prior(w*2,v/2,mode),atol=1e-12)
if __name__=='__main__':unittest.main()
