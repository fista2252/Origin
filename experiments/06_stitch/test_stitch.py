import unittest, torch
from stitch import Net, fit_adapter, apply_adapter, Hyper, pair_split
class Tests(unittest.TestCase):
 def test_exact_affine_recovery(self):
  torch.manual_seed(1); x=torch.randn(9,4,4,4); a=torch.randn(5,5); y=apply_adapter(x,a)
  self.assertTrue(torch.allclose(fit_adapter(x,y,1e-7),a,atol=1e-5))
 def test_permutation_equivariance(self):
  torch.manual_seed(2); g=Hyper(); s=torch.randn(2,12,10); t=torch.randn(2,12,10); p=torch.randperm(12); q=torch.randperm(12)
  a=g(s,t); b=g(s[:,p],t[:,q]); self.assertTrue(torch.allclose(b[:,:,:12],a[:,q][:,:,p],atol=1e-6)); self.assertTrue(torch.allclose(b[:,:,12],a[:,q,12],atol=1e-6))
 def test_disjoint_lineages(self):
  a,b=pair_split(18,6); self.assertFalse(set(sum(([i,j] for i,j in a),[]))&set(sum(([i,j] for i,j in b),[])))
 def test_stitched_identity(self):
  n=Net(10); x=torch.randn(3,1,8,8); a=torch.cat([torch.eye(12),torch.zeros(12,1)],1); self.assertTrue(torch.allclose(n(x),n.head(apply_adapter(n.features(x),a).flatten(1))))
if __name__=='__main__': unittest.main()
