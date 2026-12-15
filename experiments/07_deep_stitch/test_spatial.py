import unittest,torch
from spatial import patch
class Spatial(unittest.TestCase):
 def test_center_matches(self):
  x=torch.randn(2,3,8,8); z=patch(x).reshape(2,3,9,8,8); self.assertTrue(torch.equal(z[:,:,4],x))
