import unittest
import numpy as np
from lab import Spline, extract, forward, compose, product_approx, compile_net, active_identify

class TestLab(unittest.TestCase):
    def test_equivalent_permutation_scaling_splitting(self):
        a=[(np.array([[1.],[-2.]]),np.array([-.2,.4])),(np.array([[3.,-1.]]),np.array([.1]))]
        b=[(np.array([[-8.],[2.],[4.]]),np.array([1.6,-.4,-.8])),(np.array([[-.25,.75,.375]]),np.array([.1]))]
        x=np.linspace(-1,1,101)
        np.testing.assert_allclose(forward(a,x),forward(b,x),atol=1e-12)
        np.testing.assert_allclose(extract(a).x,extract(b).x,atol=1e-12)
        np.testing.assert_allclose(extract(a).y,extract(b).y,atol=1e-12)
    def test_deep_exact(self):
        rng=np.random.default_rng(2)
        layers=[(rng.normal(size=(5,1)),rng.normal(size=5)),(rng.normal(size=(7,5)),rng.normal(size=7)),(rng.normal(size=(1,7)),rng.normal(size=1))]
        x=np.linspace(-1,1,1001)
        np.testing.assert_allclose(extract(layers)(x),forward(layers,x),atol=1e-10)
    def test_composition_preimages_and_compile(self):
        f=Spline([-1,0,1],[1,-1,1]);g=Spline([-1,.2,1],[0,2,0]);h=compose(g,f)
        x=np.linspace(-1,1,1001)
        np.testing.assert_allclose(h(x),g(f(x)),atol=1e-10)
        np.testing.assert_allclose(forward(compile_net(h),x),h(x),atol=1e-10)
    def test_product(self):
        f=Spline([-1,1],[-1,1]);g=product_approx(f,f,15)
        x=np.linspace(-1,1,1001)
        self.assertLess(np.max(abs(g(x)-x*x)),.004)
    def test_active(self):
        preds=np.array([[0,0,1],[0,1,0],[0,0,0]],float)
        i,queries=active_identify(preds,preds[1],3)
        self.assertEqual(i,1);self.assertEqual(len(set(queries)),len(queries))
if __name__=='__main__':unittest.main()
