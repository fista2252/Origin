"""ORIGIN donor compiler: sparse Bayesian model averaging over donor supports.

fit(Z, y) -> (b, w, Q), with prediction b + Z@w + ((Z@Q)*Z).sum(1) in the
original units of Z and y.

Method (deterministic, NumPy only):
 1. Validate the inputs. Standardize donors and the target. Constant or
    degenerate donors get zero scale, so they can never be selected.
 2. Screen donors. Each donor is scored by its largest absolute correlation
    with y over its linear term and all of its pairwise products (squares
    included). This catches pure interactions that have no marginal signal.
    The top k = min(10, live) donors are kept.
 3. Enumerate supports S with |S| <= 3 over the screened donors. Each support
    has three feature sets: linear; linear + cross products; full quadratic.
 4. Score every submodel with the closed-form Zellner g-prior log marginal
    likelihood (g = n). A support-size prior of -log C(k,|S|) corrects for
    multiplicity. This is an MDL-equivalent Occam penalty.
 5. Average the g-shrunk coefficients over the Occam window (posterior odds
    >= 1/20), weighting by normalized evidence.
 6. Prune terms whose contribution std < 1e-3 * std(y) to exact zeros, then
    refit the intercept. Donors outside the support keep exact zero rows and
    columns. The result is mapped back to original units.
"""
import itertools
from math import comb, log
import numpy as np

_EPS = 1e-12


def _feats(X, S, mode):
    cols, idx = [X[:, j] for j in S], [(j,) for j in S]
    if mode:
        pairs = (itertools.combinations_with_replacement(S, 2) if mode == 2
                 else itertools.combinations(S, 2))
        for a, c in pairs:
            cols.append(X[:, a] * X[:, c]); idx.append((a, c))
    return np.column_stack(cols), idx


def _abscorr(F, yc):
    Fc = F - F.mean(0)
    s = np.sqrt((Fc ** 2).sum(0)) * np.sqrt(yc @ yc)
    return np.abs(np.tensordot(yc, Fc, axes=(0, 0))) / np.where(s > _EPS, s, np.inf)


def fit(Z, y):
    Z = np.asarray(Z, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    if Z.ndim != 2 or Z.shape[0] < 3 or Z.shape[1] < 1:
        raise ValueError("Z must be 2-D (n>=3, m>=1)")
    n, m = Z.shape
    if not (y.ndim == 1 or (y.ndim == 2 and y.shape[1] == 1)) or y.size != n:
        raise ValueError("y must have shape (n,) or (n,1)")
    y = y.reshape(-1)
    if not (np.all(np.isfinite(Z)) and np.all(np.isfinite(y))):
        raise ValueError("Z and y must be finite")
    ym, ysd = y.mean(), y.std()
    b0, w0, Q0 = float(ym), np.zeros(m), np.zeros((m, m))
    if ysd <= _EPS * max(1.0, abs(ym)):
        return b0, w0, Q0
    mu, sd = Z.mean(0), Z.std(0)
    live = sd > _EPS * np.maximum(1.0, np.abs(mu))
    D = np.where(live, 1.0 / np.where(live, sd, 1.0), 0.0)
    X = (Z - mu) * D
    yc = (y - ym) / ysd
    if not live.any():
        return b0, w0, Q0
    # --- screening: linear and pairwise-product correlations
    P = X[:, :, None] * X[:, None, :]
    score = np.maximum(_abscorr(X, yc), _abscorr(P, yc).max(1))
    score[~live] = -1.0
    k = int(min(10, live.sum()))
    top = np.sort(np.argsort(-score, kind="stable")[:k])
    # --- enumerate submodels, g-prior evidence
    g, tss, models = float(n), float(yc @ yc), []
    for s in range(1, min(3, k) + 1):
        lp = -log(comb(k, s))
        for S in itertools.combinations(top.tolist(), s):
            for mode in ((0,) if s == 1 else (0, 1)) + (2,):
                F, idx = _feats(X, S, mode)
                p = F.shape[1]
                if p > n - 3:
                    continue
                Fm = F.mean(0); Fc = F - Fm
                coef = np.linalg.lstsq(Fc, yc, rcond=1e-10)[0]
                r = yc - Fc @ coef
                R2 = min(max(1.0 - (r @ r) / tss, 0.0), 1.0 - 1e-12)
                lml = 0.5 * (n - 1 - p) * np.log1p(g) - 0.5 * (n - 1) * np.log1p(g * (1 - R2))
                coef = coef * (g / (1.0 + g))
                models.append((lml + lp, coef, idx, float(Fm @ coef)))
    if not models:
        return b0, w0, Q0
    lpost = np.array([t[0] for t in models])
    keep = lpost >= lpost.max() - log(20.0)
    wt = np.exp(lpost[keep] - lpost.max()); wt /= wt.sum()
    a, ws, Qs = 0.0, np.zeros(m), np.zeros((m, m))
    for wi, (_, coef, idx, off) in zip(wt, [t for t, kp in zip(models, keep) if kp]):
        a -= wi * off
        for c, ij in zip(coef, idx):
            if len(ij) == 1:
                ws[ij[0]] += wi * c
            elif ij[0] == ij[1]:
                Qs[ij[0], ij[0]] += wi * c
            else:
                Qs[ij[0], ij[1]] += 0.5 * wi * c; Qs[ij[1], ij[0]] += 0.5 * wi * c
    # --- exact-zero pruning by contribution scale (y standardized => tol absolute)
    tol = 1e-3
    ws[np.abs(ws) < tol] = 0.0
    Pstd = P.std(0) * np.where(np.eye(m, dtype=bool), 1.0, 2.0)
    Qs[np.abs(Qs) * Pstd < tol] = 0.0
    Qs = 0.5 * (Qs + Qs.T)
    a = float(np.mean(yc - X @ ws - ((X @ Qs) * X).sum(1)))
    # --- map to original units
    Q = (D[:, None] * Qs * D[None, :]) * ysd
    wsc = D * ws * ysd
    b = ym + ysd * a - wsc @ mu + mu @ Q @ mu
    w = wsc - 2.0 * Q @ mu
    w[(ws == 0) & ~Q.any(1)] = 0.0
    return float(b), w, 0.5 * (Q + Q.T)
