import unittest,torch
from vision import Net
from extension import assemble
class Tests(unittest.TestCase):
 def test_shared_heads_preserve_both_functions(self):
  a=Net('cls');b=Net('box');b.load_state_dict({k:v for k,v in a.state_dict().items() if not k.startswith('head')},strict=False);x=torch.randn(4,1,16,16);c,d=assemble(a,b)(x)
  self.assertTrue(torch.allclose(c,a(x),atol=1e-6));self.assertTrue(torch.allclose(d,b(x),atol=1e-6))
 def test_reject_different_trunks(self):
  with self.assertRaises(ValueError):assemble(Net('cls'),Net('box'))
