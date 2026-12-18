import unittest
import numpy as np
import torch
from circuit import relu_gram, compile_cnn, choose, fit_subset
class Tests(unittest.TestCase):
    def test_gram(self):
        w=np.array([[1.,0.],[0.,1.],[-1.,0.],[2.,0.]])
        g=relu_gram(w)
        self.assertAlmostEqual(g[0,0],.5); self.assertAlmostEqual(g[0,1],1/(2*np.pi)); self.assertAlmostEqual(g[0,2],0.); self.assertAlmostEqual(g[0,3],1.)
    def test_compile(self):
        torch.manual_seed(3); c=torch.nn.Conv2d(1,2,3,padding=1,bias=False).double(); h=torch.nn.Linear(32,3).double(); x=torch.randn(5,1,8,8,dtype=torch.float64)
        y=h(torch.nn.functional.avg_pool2d(c(x).relu(),2).flatten(1)).detach().numpy();w,v,b=compile_cnn(c,h)
        np.testing.assert_allclose(np.maximum(x.numpy().reshape(-1,64)@w.T,0)@v+b,y,atol=1e-12)
    def test_redundancy(self):
        w=np.array([[1.,0.],[2.,0.],[0.,1.]])
        v=np.array([[1.],[3.],[2.]])
        g=relu_gram(w); s=choose(g,v,2); c=fit_subset(g,v,s)
        self.assertLess(float((v.T@g@v-2*c.T@g[s]@v+c.T@g[np.ix_(s,s)]@c).item()),1e-8)
if __name__=='__main__':unittest.main()
