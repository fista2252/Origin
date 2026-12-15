import unittest
import numpy as np
from composer import Net, inner, combine, fit_mixer

class Tests(unittest.TestCase):
    def test_exact_integral(self):
        # ReLU(x), squared integral on [-1,1] = 1/3
        n=Net(np.array([1.]),np.array([0.]),np.array([1.]),0.)
        self.assertAlmostEqual(inner(n,n),1/3,places=10)
    def test_permutation_and_positive_scaling(self):
        n=Net(np.array([1.,-2.]),np.array([.2,.3]),np.array([3.,4.]),.1)
        p=Net(n.w[::-1]*2,n.b[::-1]*2,n.a[::-1]/2,n.c)
        self.assertAlmostEqual(inner(n,n),inner(n,p),places=10)
    def test_assembled_net_equals_linear_combination(self):
        n=Net(np.array([1.]),np.array([.2]),np.array([2.]),.1)
        m=Net(np.array([-1.]),np.array([.4]),np.array([3.]),-.2)
        x=np.linspace(-1,1,50)
        np.testing.assert_allclose(combine([n,m],[2,-.5])(x),2*n(x)-.5*m(x),atol=1e-12)
    def test_mixer_recovers_held_out_combination(self):
        n=Net(np.array([1.]),np.array([0.]),np.array([1.]),0.)
        m=Net(np.array([-1.]),np.array([0.]),np.array([1.]),0.)
        d=np.array([[1.,1.],[1.,-1.]])
        mix=fit_mixer([n,m],[combine([n,m],c) for c in d],d)
        x=np.linspace(-1,1,51)
        np.testing.assert_allclose(combine([n,m],np.array([2.,3.])@mix)(x),2*n(x)+3*m(x),atol=1e-5)
if __name__=='__main__': unittest.main()
