import numpy as np


def compile_head(codes, positive, T=2.0, flip=0.15, prior=0.5, n=6000,
                 lam=1e-3, iters=400, seed=0):
    """Compile a 1-hidden-layer ReLU membership head from an ECOC codebook, data-free.

    Inputs x (shape (q,)) are the donor's binary group logits; logit_j > 0 means
    "digit is in group j" (codes[d, j] == 1). The head returns one scalar score
    s = relu(x @ W0 + b0) @ W1 + b1, and s >= 0 means "digit in `positive`".

    Design:
      * Hidden layer has two kinds of units:
          - Saturated logits: relu(x+T) - relu(x-T) = clip(x,-T,T) + T, from
            2q units. One confident but wrong group can only shift the score
            by a bounded amount, so the vote is robust to outliers.
          - Digit detectors: relu(mean_j s_dj * x_j - T/2), one per digit. These
            are soft codeword-agreement units that add nonlinearity beyond a
            linear vote.
      * The readout (W1, b1) comes from L2-regularized squared hinge on synthetic
        logits generated only from the codebook. Each sample takes a codeword,
        applies lognormal magnitudes, and flips each bit independently with a
        per-sample rate drawn from U(0, flip). Clean codewords get extra weight.
        Class mass is set by `prior`, which is the share of loss weight given
        to positives. Raise it to trade false negatives for false positives.
      * W0 and b0 are analytic. Only the readout is fitted, with a deterministic
        RNG (seed).

    Limitations:
      * There is no calibration. The scale T, the magnitude model (median about
        3) and the symmetric independent bit-flip noise are assumptions. A donor
        with biased thresholds, correlated group errors, or a very different
        logit scale will degrade accuracy.
      * The readout is linear in hidden units. It cannot exactly reproduce
        argmax/nearest-codeword decoding followed by a set lookup, and some
        partitions of the codebook may be only approximately separable.
      * Digits with identical codewords cannot be told apart. If such digits
        have conflicting labels, the result is a loss-weighted compromise.
      * A low-distance codebook limits robustness however the head is built.
        Out-of-distribution inputs (not one of the 10 digits) get arbitrary
        scores.
      * If positive is empty or contains all digits, a constant head is
        returned (score -1 or +1).
    """
    C = (np.asarray(codes, dtype=float) > 0.5).astype(float)
    if C.ndim != 2 or C.shape[0] != 10:
        raise ValueError("codes must have shape (10, q)")
    q = C.shape[1]
    S = 2.0 * C - 1.0
    y10 = -np.ones(10)
    pos = np.asarray(positive, dtype=int).ravel()
    if pos.size and (pos.min() < 0 or pos.max() > 9):
        raise ValueError("positive digit IDs must be in 0..9")
    y10[pos] = 1.0

    W0 = np.hstack([np.eye(q), np.eye(q), S.T / q]).astype(float)
    b0 = np.concatenate([np.full(q, T), np.full(q, -T), np.full(10, -0.5 * T)])
    hd = W0.shape[1]
    if np.all(y10 == y10[0]):
        return W0, b0, np.zeros((hd, 1)), np.array([y10[0]])

    rng = np.random.default_rng(seed)
    d = rng.integers(0, 10, n)
    mag = np.exp(rng.normal(np.log(3.0), 0.8, (n, q)))
    p = rng.uniform(0.0, flip, (n, 1))
    sgn = np.where(rng.random((n, q)) < p, -1.0, 1.0)
    X = np.vstack([S[d] * mag * sgn, 3.0 * S])
    y = np.concatenate([y10[d], y10])

    H = np.maximum(X @ W0 + b0, 0.0)
    H = np.hstack([H, np.ones((H.shape[0], 1))])
    w = np.where(y > 0, prior / np.mean(y > 0), (1 - prior) / np.mean(y < 0))
    w[-10:] *= 20.0
    w /= w.sum()
    Hw = H * w[:, None]

    R = lam * np.eye(hd + 1)
    R[-1, -1] = 0.0  # bias not regularized
    A = H.T @ Hw + R
    th = np.linalg.solve(A, Hw.T @ y)  # weighted ridge init
    L = 2.0 * np.linalg.eigvalsh(A).max()
    for _ in range(iters):  # squared-hinge refinement
        m = 1.0 - y * (H @ th)
        a = m > 0
        g = -2.0 * (Hw[a].T @ (y[a] * m[a])) + 2.0 * (R @ th)
        th -= g / L

    W1 = th[:-1].reshape(hd, 1)
    b1 = th[-1:].copy()
    return W0, b0, W1, b1
