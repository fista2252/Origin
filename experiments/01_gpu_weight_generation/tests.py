"""Pre-experiment gates. Run: python -m unittest tests -v"""
import hashlib, unittest
import torch
from origin.core import (NPARAM, init_params, unflatten, flatten, forward, permute, match,
                         make_x, train_nets, nmse, task_fn)
from origin.gen import Generator, cond_vec, train_generator

dev = "cuda" if torch.cuda.is_available() else "cpu"
x = make_x(512, 5, dev)

class T(unittest.TestCase):
    def test_param_count(self):
        self.assertEqual(NPARAM, 1633)

    def test_codec_roundtrip_exact(self):
        w = init_params(4, 0, dev)
        self.assertTrue(torch.equal(flatten(unflatten(w)), w))

    def test_forward_matches_nn(self):
        w = init_params(1, 1, dev)
        p = {k: v[0] for k, v in unflatten(w).items()}
        ref = torch.relu(torch.relu(x @ p["W1"].T + p["b1"]) @ p["W2"].T + p["b2"]) @ p["W3"].T + p["b3"]
        torch.testing.assert_close(forward(w, x)[0], ref[:, 0])

    def test_permutation_preserves_function(self):
        w = init_params(1, 2, dev)[0]
        q = permute(w, torch.randperm(32, device=dev), torch.randperm(32, device=dev))
        self.assertFalse(torch.equal(q, w))
        torch.testing.assert_close(forward(q[None], x), forward(w[None], x), atol=1e-5, rtol=1e-5)

    def test_matching_recovers_permutation(self):
        w = init_params(1, 3, dev)[0]
        q = permute(w, torch.randperm(32, device=dev), torch.randperm(32, device=dev))
        torch.testing.assert_close(match(w, q), w)

    def test_no_target_updates_during_eval(self):
        w = init_params(3, 4, dev)
        h = hashlib.sha256(w.cpu().numpy().tobytes()).hexdigest()
        nmse(w, "target", 0.3, x)
        self.assertEqual(h, hashlib.sha256(w.cpu().numpy().tobytes()).hexdigest())

    def test_descriptor_has_no_samples(self):
        c = cond_vec([0, 1], [0.3, 0.5], dev)
        self.assertEqual(c.shape, (2, 14))  # one-hot(5) + p + 8 Fourier: nothing task-data-derived

    def test_tiny_training_learns(self):
        w = train_nets(["target"], [0.5], 0, dev, n_train=512, epochs=30)
        self.assertLess(nmse(w, "target", 0.5, x).item(), 0.5)

    def test_generator_smoke(self):
        z = torch.randn(8, NPARAM, device=dev); c = cond_vec([0] * 8, [0.1] * 8, dev)
        for kind in ["reg", "diff"]:
            G = train_generator(kind, z, c, z, c, 1.0, 5, 0, dev)
            out = G.sample(c[:2])
            self.assertEqual(out.shape, (2, NPARAM)); self.assertTrue(torch.isfinite(out).all())

if __name__ == "__main__":
    unittest.main()
