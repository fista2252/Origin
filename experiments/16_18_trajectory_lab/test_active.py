import unittest
import numpy as np
from active import probe, identify
class Tests(unittest.TestCase):
    def test_exact(self):
        r=np.random.default_rng(19);z=r.normal(size=(50,7));y=r.normal(size=(50,2));p=probe(z,y,.1,.2,5,'orthogonal',0,r);g,b,rank=identify(p,.1,.2,1e-11);self.assertEqual(rank,7);np.testing.assert_allclose(g,z.T@z/len(z),atol=1e-9);np.testing.assert_allclose(b,z.T@y/len(z),atol=1e-9)
    def test_rank_deficient(self):
        r=np.random.default_rng(20);z=r.normal(size=(50,7));y=r.normal(size=(50,1));p=probe(z,y,.1,.2,3,'orthogonal',0,r);g,b,rank=identify(p,.1,.2,1e-11);self.assertEqual(rank,2);self.assertGreaterEqual(np.linalg.eigvalsh(g).min(),-1e-10)
if __name__=='__main__':unittest.main()
