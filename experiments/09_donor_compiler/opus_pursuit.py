"""ORIGIN donor compiler: stability-selected residual matching pursuit.

fit(Z, y) -> (b, w, Q). Prediction is b + Z@w + ((Z@Q)*Z).sum(1), in ORIGINAL units.

Design
------
1. Validate inputs, then standardize donors. Constant or degenerate donors are dropped.
2. Build a dictionary of atoms: linear x_j, squares x_j^2 and pairwise products x_j*x_k.
   Each atom is standardized. No subsets of donors are enumerated; p <= m(m+3)/2.
3. Run orthogonal matching pursuit on the residual. It stops on leave-one-out PRESS
   (closed-form ridge hat matrix), and each new atom must cut PRESS by at least 3%.
4. Repeat step 3 on B deterministic subsamples (stability selection). The kept atoms are
   the top-k by selection frequency, where k is the median subsample model size and each
   atom needs frequency >= 0.3.
5. Compare the stable set, the full-data pursuit set and the intercept-only model by
   PRESS over a small ridge grid. Refit the winner and map it exactly back to raw units.
The fixed seed makes it deterministic. It uses only small solves (<= 8 atoms), so latency
is a few ms for n <= 64, m <= 24.
"""
import numpy as np

_SEED, _B, _FMIN = 20261215, 40, 0.3
_LAMS = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1)


def _check(Z, y):
    Z = np.asarray(Z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if Z.ndim != 2 or Z.shape[0] < 4 or Z.shape[1] < 1:
        raise ValueError("Z must be 2-D with n >= 4 rows and m >= 1 columns")
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1 or y.shape[0] != Z.shape[0]:
        raise ValueError("y must have shape (n,) or (n,1) matching Z")
    if not (np.isfinite(Z).all() and np.isfinite(y).all()):
        raise ValueError("Z and y must be finite")
    return Z, y


def _press(A, y, lam):
    """Ridge with free intercept on columns A; return (coef, LOO sum of squares)."""
    n = A.shape[0]
    yc = y - y.mean()
    if A.shape[1] == 0:
        e = yc / (1.0 - 1.0 / n)
        return np.zeros(0), float(e @ e)
    Ac = A - A.mean(0)
    G = Ac.T @ Ac + lam * np.eye(A.shape[1])
    S = np.linalg.solve(G, np.column_stack([Ac.T, Ac.T @ yc]))
    beta = S[:, -1]
    h = 1.0 / n + np.einsum("ij,ji->i", Ac, S[:, :-1])
    e = (yc - Ac @ beta) / np.maximum(1.0 - h, 1e-6)
    return beta, float(e @ e)


def _omp(F, y, kmax, lam):
    """Residual matching pursuit with PRESS stopping; returns selected atom ids."""
    Fc = F - F.mean(0)
    nrm = np.sqrt((Fc * Fc).sum(0))
    dead = nrm < 1e-8 * (nrm.max() + 1e-300)
    yc = y - y.mean()
    r, sel = yc, []
    best = _press(F[:, :0], y, lam)[1]
    for _ in range(kmax):
        c = np.abs(Fc.T @ r) / np.maximum(nrm, 1e-300)
        c[dead] = -1.0
        c[sel] = -1.0
        j = int(np.argmax(c))
        if c[j] <= 0:
            break
        beta, p = _press(F[:, sel + [j]], y, lam)
        if p >= 0.97 * best:
            break
        sel.append(j)
        best = p
        r = yc - Fc[:, sel] @ beta
    return sel


def fit(Z, y):
    """Fit sparse quadratic donor combination. Returns (b: float, w: (m,), Q: (m,m) sym)."""
    Z, y = _check(Z, y)
    n, m = Z.shape
    w, Q = np.zeros(m), np.zeros((m, m))
    mu, sd = Z.mean(0), Z.std(0)
    act = np.flatnonzero(sd > 1e-10 * (1.0 + np.abs(mu)))
    if act.size == 0 or np.ptp(y) == 0:
        return float(y.mean()), w, Q
    X = (Z[:, act] - mu[act]) / sd[act]
    a = act.size
    atoms = [(j, -1) for j in range(a)] + [(j, k) for j in range(a) for k in range(j, a)]
    F = np.column_stack([X[:, j] if k < 0 else X[:, j] * X[:, k] for j, k in atoms])
    Fm, Fs = F.mean(0), F.std(0)
    ok = Fs > 1e-10 * (1.0 + np.abs(Fm))
    atoms = [t for t, o in zip(atoms, ok) if o]
    Fm, Fs = Fm[ok], Fs[ok]
    F = (F[:, ok] - Fm) / Fs
    lam0 = 1e-6 * n
    kmax = int(min(8, max(1, (n - 4) // 2)))
    s = int(min(n - 1, max(8, round(0.7 * n))))
    ks_max = int(min(kmax, max(1, (s - 4) // 2)))
    rng = np.random.default_rng(_SEED)
    freq, ks = np.zeros(len(atoms)), []
    for _ in range(_B):
        idx = rng.choice(n, s, replace=False)
        sel = _omp(F[idx], y[idx], ks_max, lam0)
        freq[sel] += 1.0
        ks.append(len(sel))
    freq /= _B
    k = int(round(float(np.median(ks))))
    order = np.argsort(-freq, kind="stable")
    stable = [int(i) for i in order[:k] if freq[i] >= _FMIN]
    best_p = _press(F[:, :0], y, lam0)[1]
    best_sel, best_beta = [], np.zeros(0)
    for cand in (stable, _omp(F, y, kmax, lam0)):
        if not cand:
            continue
        for lm in _LAMS:
            beta, p = _press(F[:, cand], y, lm * n)
            if p < best_p - 1e-12 * abs(best_p):
                best_p, best_sel, best_beta = p, list(cand), beta
    b = float(y.mean())
    for i, beta in zip(best_sel, best_beta):
        g = beta / Fs[i]
        b -= g * Fm[i]
        j, k = atoms[i]
        J = act[j]
        if k < 0:
            c = g / sd[J]
            w[J] += c
            b -= c * mu[J]
            continue
        K = act[k]
        c = g / (sd[J] * sd[K])
        Q[J, K] += 0.5 * c
        Q[K, J] += 0.5 * c
        w[J] -= c * mu[K]
        w[K] -= c * mu[J]
        b += c * mu[J] * mu[K]
    Q = 0.5 * (Q + Q.T)
    if not (np.isfinite(b) and np.isfinite(w).all() and np.isfinite(Q).all()):
        return float(y.mean()), np.zeros(m), np.zeros((m, m))
    return float(b), w, Q
