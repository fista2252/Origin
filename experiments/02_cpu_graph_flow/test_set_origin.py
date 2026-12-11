import unittest
import torch
import origin as o
import set_origin as s

class SetTests(unittest.TestCase):
    def test_equivariance(self):
        torch.manual_seed(42)
        m=s.GraphFlow(); w=torch.randn(1,o.P); c=o.cond(torch.tensor([0]),torch.tensor([.3])); t=torch.tensor([[.4]])
        p,q=torch.randperm(32),torch.randperm(32)
        torch.testing.assert_close(m(o.permute(w[0],p,q)[None],c,t)[0],o.permute(m(w,c,t)[0],p,q),atol=2e-6,rtol=2e-5)
    def test_dictionary_row_permutation(self):
        d=s.Dictionary(); x=torch.randn(2,32,17); p=torch.randperm(32)
        torch.testing.assert_close(d(x[:,p]),d(x)[:,p])
    def test_generated_finite_and_shape(self):
        m=s.GraphFlow(); w=o.generate(m,.3,2,torch.device('cpu'),2)
        self.assertEqual(tuple(w.shape),(2,o.P)); self.assertTrue(torch.isfinite(w).all())
if __name__=='__main__': unittest.main()
