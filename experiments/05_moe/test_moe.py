import unittest, torch
from run import Generator, descriptor, labels
class Tests(unittest.TestCase):
 def test_semantic_route(self):
  g=Generator('semantic'); d=descriptor(1,2)[None]; a=g.route(d); self.assertEqual(a.nonzero()[:,1].tolist(),[1,6]); self.assertAlmostEqual(float(a.sum()),1.)
 def test_top2(self):
  g=Generator('learned'); d=torch.stack([descriptor(0,1),descriptor(1,2)]); a=g.route(d); self.assertTrue(((a>0).sum(1)==2).all()); self.assertTrue(torch.allclose(a.sum(1),torch.ones(2)))
 def test_unselected_unchanged(self):
  g=Generator('semantic'); d=descriptor(1,2)[None]; y=g(d).detach().clone();
  with torch.no_grad(): g.w1[0].add_(100); g.w2[0].add_(100)
  self.assertTrue(torch.equal(y,g(d)))
 def test_labels(self):
  t=torch.tensor([[0,1],[0,2],[1,1]]); self.assertEqual(labels(t,0,1).tolist(),[True,False,False]); self.assertEqual(labels(t,0,-1).tolist(),[True,True,False])
if __name__=='__main__': unittest.main()
