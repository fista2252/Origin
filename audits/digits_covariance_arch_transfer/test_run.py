import numpy as np
from run import gaussian_relu_gram, greedy_select

def test_gaussian_gram_symmetric_psd():
    rng = np.random.default_rng(7)
    W = rng.normal(size=(12, 8))
    G = gaussian_relu_gram(W)
    assert np.allclose(G, G.T, atol=1e-10)
    assert np.linalg.eigvalsh(G).min() > -1e-8

def test_greedy_select_unique_and_bounded():
    rng = np.random.default_rng(9)
    A = rng.normal(size=(20, 6))
    G = A @ A.T
    V = rng.normal(size=(20, 3))
    selected = greedy_select(G, V, 7)
    assert len(selected) == 7
    assert len(set(selected.tolist())) == 7
    assert selected.min() >= 0 and selected.max() < 20
