import unittest
import numpy as np
from trajectory import checkpoints, recover, forecast, predictor, donor_coefficients

class TrajectoryTests(unittest.TestCase):
    def test_quadratic_full_rank(self):
        rng=np.random.default_rng(41); Z=rng.normal(size=(80,6)); Y=rng.normal(size=(80,2)); G=Z.T@Z/len(Z); B=Z.T@Y/len(Z)
        paths=checkpoints(Z,Y,.15,.1,48,4,0,rng)
        for method in ('nystrom','symmetric'):
            g,b,rank=recover(paths,.15,.1,method,1e-11)
            self.assertEqual(rank,6)
            np.testing.assert_allclose(g,G,atol=1e-8)
            np.testing.assert_allclose(b,B,atol=1e-8)
    def test_nystrom_preserves_psd(self):
        r=np.random.default_rng(9); Z=r.normal(size=(30,9)); Y=r.normal(size=(30,1)); paths=checkpoints(Z,Y,.1,.2,4,1,0,r)
        g,b,rank=recover(paths,.1,.2,'nystrom',1e-10)
        self.assertGreaterEqual(np.linalg.eigvalsh(g).min(),-1e-10)
        self.assertLess(rank,9)
    def test_predictor_shape(self):
        w=np.zeros(3169); x=np.ones((3,64)); np.testing.assert_array_equal(predictor(w,x),np.zeros(3))
    def test_donor_coefficients_known(self):
        rng=np.random.default_rng(13); b=np.array([.5,-.3,1.2,.1]); D=rng.normal(size=(4,100)); f=D.T@b
        np.testing.assert_allclose(donor_coefficients([(D,f)],0),b,atol=1e-12)
    def test_forecast_constant(self):
        history=np.ones((81,10)); np.testing.assert_allclose(forecast(history,40,80,'damped'),history[0])
if __name__=='__main__': unittest.main()
