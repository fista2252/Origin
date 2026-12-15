import unittest
import torch
from vision import Net, align, union, masks_to_boxes, iou
class Tests(unittest.TestCase):
 def test_alignment_preserves_predictions(self):
  a,b=Net('cls'),Net('box'); x=torch.rand(3,1,16,16)
  self.assertTrue(torch.allclose(b(x),align(a,b)(x),atol=1e-6))
 def test_union_preserves_specialists(self):
  a,b=Net('cls'),Net('box'); x=torch.rand(3,1,16,16)
  c,d=union(a,b)(x)
  self.assertTrue(torch.allclose(c,a(x),atol=1e-6)); self.assertTrue(torch.allclose(d,b(x),atol=1e-6))
 def test_mask_box(self):
  m=torch.zeros(1,16,16); m[0,2:6,3:8]=1
  self.assertTrue(torch.equal(masks_to_boxes(m),torch.tensor([[3,2,8,6]])/16))
 def test_iou(self):
  b=torch.tensor([[0.,0.,1.,1.]])
  self.assertEqual(iou(b,b).item(),1.)
if __name__=='__main__': unittest.main()
