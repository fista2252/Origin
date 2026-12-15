"""ORIGIN fast non-iterative tabular MLP generator (numpy/scipy only).

Builds a one-hidden-layer ReLU MLP in closed form:
1. Standardise inputs; scaling is folded into W0,b0.
2. Hidden units are task-supervised adaptive hinges relu(w.x - t), grown in
   3 residual stages:
   - Supervised basis Q: orthonormalised X'T and ridge directions for the
     current target T (Y first, then residuals).
   - Linear hinge pairs on Q and top principal axes, thresholded outside the
     data support, so they act as exact linear features on the support.
   - Donor hinges: residual-weighted donor rows i paired with the most
     target-dissimilar candidate j. Direction is x_i-x_j and the knee sits
     at the jittered donor midpoint, so each unit is a reusable local split.
   - Mixed hinges: random nonlinear mixtures of Q plus donor differences,
     with knees at random data quantiles.
   Each stage refits a quick ridge on all units so far; its residual
   supervises the next stage.
3. The readout is ridge on standardised hidden units. The penalty is chosen
   by exact SVD leave-one-out (PRESS) on the training support only:
   error rate (plus MSE tiebreak) for classification, MSE for regression.
   Hidden scaling and intercept are folded into W1,b1.
predict(weights,X) runs x@W+b with ReLU on all layers but the last.
"""
import numpy as np
from scipy import linalg


def _clean(A):
    A = np.nan_to_num(np.asarray(A, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return A.reshape(-1, 1) if A.ndim == 1 else A


def _solve(A, B, rel):
    lam = rel * np.trace(A) / max(A.shape[0], 1) + 1e-8
    Ar = A + lam * np.eye(A.shape[0])
    try:
        return linalg.solve(Ar, B, assume_a='pos', check_finite=False)
    except (linalg.LinAlgError, ValueError):
        return np.linalg.lstsq(Ar, B, rcond=None)[0]


def _unit(D, rng):
    nr = np.linalg.norm(D, axis=0)
    bad = ~(nr > 1e-9)
    if bad.any():
        D[:, bad] = rng.standard_normal((D.shape[0], int(bad.sum())))
        nr = np.linalg.norm(D, axis=0)
    return D / nr


def _qthr(P, q):
    n = P.shape[0]
    idx = np.clip((q * (n - 1)).astype(int), 0, n - 1)
    return np.sort(P, axis=0)[idx, np.arange(P.shape[1])]


def _units(Xs, T, m, rng, lin):
    """Generate m hinge units (W: d x m, t: m) supervised by target T."""
    n, d = Xs.shape
    G = Xs.T @ T
    B = _solve(Xs.T @ Xs, G, 0.1)
    Q = np.linalg.qr(_unit(np.hstack([G, B]), rng))[0]
    Ws, ts = [], []
    if lin:
        r = min(d, 24)
        Vt = np.linalg.svd(Xs, full_matrices=False)[2]
        L = np.hstack([Q, Vt[:r].T])[:, :max(1, m // 4)]
        P = Xs @ L
        Ws += [L, -L]
        ts += [P.min(0) - 1.0, -(P.max(0) + 1.0)]
        m -= 2 * L.shape[1]
    m = max(m, 4)
    md = m // 2
    mm = m - md
    w = (T ** 2).sum(1) + 1e-12
    i = rng.choice(n, md, p=w / w.sum())
    cand = rng.integers(0, n, (md, 6))
    dis = ((T[i][:, None, :] - T[cand]) ** 2).sum(2)
    j = cand[np.arange(md), np.argmax(dis, 1)]
    Dp = Xs[i] - Xs[j]
    same = np.linalg.norm(Dp, axis=1) < 1e-9
    j[same] = (j[same] + 1 + rng.integers(0, n - 1, int(same.sum()))) % n
    Dp = _unit((Xs[i] - Xs[j]).T, rng)
    mid = 0.5 * (Xs[i] + Xs[j])
    gap = np.abs(((Xs[i] - Xs[j]) * Dp.T).sum(1))
    Ws.append(Dp)
    ts.append((mid * Dp.T).sum(1) + 0.25 * gap * rng.standard_normal(md))
    q = Q.shape[1]
    R = rng.standard_normal((q, mm)) * (rng.random((q, mm)) < max(0.3, 2.0 / q))
    k2 = rng.integers(0, n, (2, mm))
    Dm = _unit(Q @ R + 0.3 * _unit((Xs[k2[0]] - Xs[k2[1]]).T, rng), rng)
    Ws.append(Dm)
    ts.append(_qthr(Xs @ Dm, rng.beta(2.0, 2.0, mm)))
    W = np.hstack(Ws)
    t = np.concatenate(ts)
    lin_n = W.shape[1] - md - mm
    sg = np.concatenate([np.ones(lin_n), rng.choice([-1.0, 1.0], md + mm)])
    return W * sg, t * sg


def _std(H):
    mu = H.mean(0)
    s = H.std(0)
    s[~(s > 1e-10)] = 1.0
    return mu, s, (H - mu) / s


def _quick(H, T):
    _, _, Z = _std(H)
    beta = _solve(Z.T @ Z, Z.T @ T, 1e-2)
    return T - Z @ beta


def _loo_ridge(H, Y, cls):
    n = H.shape[0]
    mu, s, Z = _std(H)
    ym = Y.mean(0)
    Yc = Y - ym
    try:
        U, S, Vt = linalg.svd(Z, full_matrices=False, check_finite=False)
    except (linalg.LinAlgError, ValueError):
        U, S, Vt = linalg.svd(Z, full_matrices=False, lapack_driver='gesvd', check_finite=False)
    s2 = S ** 2
    UtY = U.T @ Yc
    U2 = U ** 2
    lab = np.argmax(Y, 1)
    best = (np.inf, None)
    base = s2.mean() + 1e-12
    for r in np.logspace(-6, 1.5, 16):
        lam = r * base
        f = s2 / (s2 + lam)
        fit = U @ (f[:, None] * UtY)
        h = np.clip(U2 @ f + 1.0 / n, 0.0, 0.999)
        e = (Yc - fit) / (1.0 - h)[:, None]
        mse = float(np.mean(e ** 2))
        sc = mse
        if cls:
            sc = float(np.mean(np.argmax(Y - e, 1) != lab)) + 1e-3 * mse
        if np.isfinite(sc) and sc < best[0]:
            best = (sc, lam)
    lam = best[1] if best[1] is not None else base
    beta = Vt.T @ ((S / (s2 + lam))[:, None] * UtY)
    W1 = beta / s[:, None]
    b1 = ym - mu @ W1
    return W1, b1, lam, best[0]


def fit(X, Y, kind='regression', seed=42):
    """Return (weights, info); weights holds W0,b0,W1,b1 of a ReLU MLP."""
    rng = np.random.default_rng(seed)
    X = _clean(X)
    Y = _clean(Y)
    n, d = X.shape
    k = Y.shape[1]
    cls = kind != 'regression'
    mx = X.mean(0)
    sx = X.std(0)
    sx[~(sx > 1e-8)] = 1.0
    Xs = (X - mx) / sx
    ys = Y.std(0)
    ys[~(ys > 1e-12)] = 1.0
    Tn = (Y - Y.mean(0)) / ys
    M = int(np.clip(0.6 * n + 4 * k, 32, 800))
    W = np.zeros((d, 0))
    t = np.zeros(0)
    H = np.zeros((n, 0))
    T = Tn
    fr = (0.5, 0.3, 0.2)
    for st, f in enumerate(fr):
        Wn, tn = _units(Xs, T, max(8, int(f * M)), rng, st == 0)
        Hn = np.maximum(Xs @ Wn - tn, 0.0)
        keep = Hn.std(0) > 1e-10
        W = np.hstack([W, Wn[:, keep]])
        t = np.concatenate([t, tn[keep]])
        H = np.hstack([H, Hn[:, keep]])
        if st < len(fr) - 1 and H.shape[1]:
            T = _quick(H, Tn)
    if H.shape[1] == 0:
        W = np.zeros((d, 1))
        t = -np.ones(1)
        H = np.ones((n, 1))
    W1, b1, lam, score = _loo_ridge(H, Y, cls)
    W0 = W / sx[:, None]
    b0 = -t - (mx / sx) @ W
    weights = {'W0': W0, 'b0': b0, 'W1': W1, 'b1': b1}
    for key in weights:
        weights[key] = np.nan_to_num(weights[key], nan=0.0, posinf=0.0, neginf=0.0)
    info = {'kind': kind, 'hidden': int(W0.shape[1]), 'lambda': float(lam),
            'loo_score': float(score), 'seed': seed}
    return weights, info


def predict(weights, X):
    """Run the standalone MLP: x@W+b, ReLU on every layer except the last."""
    h = _clean(X)
    L = sum(1 for key in weights if key.startswith('W'))
    for i in range(L):
        h = h @ weights['W%d' % i] + weights['b%d' % i]
        if i < L - 1:
            h = np.maximum(h, 0.0)
    return h