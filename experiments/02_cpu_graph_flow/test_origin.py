import unittest
import torch
import origin as o

class Tests(unittest.TestCase):
    def test_codec_matches_torch_module(self):
        torch.manual_seed(1)
        m=o.Target(); w=o.pack(m); x=torch.randn(13,16)
        self.assertEqual(w.numel(),1633)
        torch.testing.assert_close(o.predict(w[None],x)[0],m(x).flatten())
        n=o.Target(); o.load(n,w); torch.testing.assert_close(n(x),m(x))
    def test_permutation_preserves_function(self):
        w=o.pack(o.Target()); x=torch.randn(25,16)
        p=torch.randperm(32); q=torch.randperm(32)
        torch.testing.assert_close(o.predict(w[None],x),o.predict(o.permute(w,p,q)[None],x),atol=1e-6,rtol=1e-5)
    def test_alignment_recovers_permuted_reference(self):
        w=o.pack(o.Target()); v=o.permute(w,torch.randperm(32),torch.randperm(32))
        torch.testing.assert_close(o.align(v,w),w)
    def test_eval_no_updates(self):
        w=o.pack(o.Target())[None]; before=w.clone(); x=torch.randn(10,16)
        o.nmse(w,x,torch.randn(10)); self.assertTrue(torch.equal(w,before))
    def test_splits(self):
        self.assertFalse(set(o.TRAIN)&set(o.TEST)); self.assertFalse(set(o.VAL)&set(o.TEST)); self.assertFalse(set(o.TRAIN)&set(o.VAL))
    def test_generator_shape(self):
        m=o.Flow(); w=m(torch.randn(2,1633),o.cond(torch.tensor([0,1]),torch.tensor([.2,.5])),torch.rand(2,1)); self.assertEqual(tuple(w.shape),(2,1633))
    def test_shuffle_preserves_marginals(self):
        w=o.pack(o.Target()); v=o.shuffle(w,torch.Generator().manual_seed(2))
        for a,b in zip(o.unpack(w),o.unpack(v)):
            torch.testing.assert_close(a.flatten().sort().values,b.flatten().sort().values)
        self.assertFalse(torch.equal(w,v))
if __name__=='__main__': unittest.main()
