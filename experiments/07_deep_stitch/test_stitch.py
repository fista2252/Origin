import unittest, torch
from run import fit, apply, Net
class Tests(unittest.TestCase):
 def test_affine_recovery(self):
  torch.manual_seed(1); x=torch.randn(8,3,4,4); w=torch.randn(3,5); b=torch.randn(5); y=(x.permute(0,2,3,1)@w+b).permute(0,3,1,2); a=fit(x,y,1e-8); self.assertTrue(torch.allclose(apply(x,a),y,atol=1e-5))
 def test_split(self):
  x=torch.rand(4,1,8,8)
  for arch in range(3):
   n=Net(arch,10).eval()
   for cut in (0,1): self.assertTrue(torch.equal(n(x),n.tail(n.features(x,cut),cut)))
 def test_different_width(self):
  a,b=Net(0,2),Net(2,10); x=torch.rand(5,1,8,8); z=a.features(x,1); w=fit(z,b.features(x,1)); self.assertEqual(b.tail(apply(z,w),1).shape,(5,10))
if __name__=='__main__': unittest.main()
