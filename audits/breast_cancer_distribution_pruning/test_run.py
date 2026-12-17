import unittest
import numpy as np
from run import relu_gram, choose, fit_subset

class TestPruningMath(unittest.TestCase):
    def test_relu_gram_known_values(self):
        w=np.array([[1.,0.],[0.,1.],[-1.,0.],[2.,0.]])
        g=relu_gram(w)
        self.assertAlmostEqual(g[0,0],.5)
        self.assertAlmostEqual(g[0,1],1/(2*np.pi))
        self.assertAlmostEqual(g[0,2],0.)
        self.assertAlmostEqual(g[0,3],1.)
    def test_subset_fit_shapes_and_finiteness(self):
        w=np.array([[1.,0.],[0.,1.],[-1.,0.]])
        g=relu_gram(w); v=np.array([[1.,0.],[0.,1.],[.5,.5]])
        s=choose(g,v,2); c=fit_subset(g,v,s)
        self.assertEqual(c.shape,(2,2))
        self.assertTrue(np.isfinite(c).all())
if __name__=="__main__": unittest.main()
