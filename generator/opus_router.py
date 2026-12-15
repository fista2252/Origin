"""ORIGIN transfer compiler: reuse hidden ReLU units of donor MLPs to build a new small MLP with
zero target gradient updates (unit pooling + support-conditioned sparse routing + analytic ridge head).

Donor / output form: dict(W0=(d,h), b0=(h,), W1=(h,k), b1=(k,)); f(X) = relu(X@W0+b0)@W1+b1.
Selection among candidates (each donor, matched-budget scratch, donor union, weighted union,
selected union) and the ridge strength use exact closed-form leave-one-out CV on the support only.

Example:
    >>> W, info = fit_transfer(X_sup, np.eye(5)[y_sup - 5], [donor_a, donor_b], 'classification', seed=0)
    >>> y_hat = predict(W, X_test).argmax(1) + 5
    >>> info['chosen'], info['candidates']
"""
import numpy as np


def predict(weights, X):
    """Standalone inference: only needs the returned weight dict."""
    H = np.maximum(np.asarray(X, np.float64) @ weights['W0'] + weights['b0'], 0.0)
    return H @ weights['W1'] + weights['b1']


def _acts(X, W, b):
    return np.maximum(X @ W + b, 0.0)


def _relevance(A, Yc):
    """Sum over outputs of squared correlation between each unit and each target column."""
    Ac = A - A.mean(0)
    sa = np.sqrt((Ac ** 2).sum(0)) + 1e-12
    sy = np.sqrt((Yc ** 2).sum(0)) + 1e-12
    return (((Ac.T @ Yc) / sa[:, None] / sy[None, :]) ** 2).sum(1)


def _clean(X, Yc, W, b, cap):
    """Drop dead/constant units, rescale to unit RMS on support (ReLU is positively homogeneous),
    keep the top-`cap` units by support relevance."""
    A = _acts(X, W, b)
    rms, sd = np.sqrt((A ** 2).mean(0)), A.std(0)
    ok = np.flatnonzero(np.isfinite(rms) & (rms > 1e-8) & (sd > 1e-3 * rms))
    if ok.size == 0:
        return np.zeros((X.shape[1], 0)), np.zeros(0), np.zeros(0)
    rel = _relevance(A[:, ok], Yc)
    order = np.argsort(-rel)[:cap]
    keep, r = ok[order], rms[ok[order]]
    return W[:, keep] / r, b[keep] / r, rel[order]


def _scratch(X, Yc, cap, rng):
    """Matched-budget scratch units: support-prototype + random directions, thresholds at
    data quantiles of the projections (no gradient steps)."""
    n, d = X.shape
    mu = X.mean(0)
    Xc = X - mu
    P = Xc[rng.permutation(n)[:cap // 2]]
    D = np.vstack([P, rng.standard_normal((cap - len(P), d))])
    D = (D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-12)).T
    Zs = np.sort(Xc @ D, 0)
    q = np.r_[np.full(len(P), 0.7), rng.uniform(0.2, 0.8, D.shape[1] - len(P))]
    t = Zs[np.round(q * (n - 1)).astype(int), np.arange(D.shape[1])]
    return _clean(X, Yc, D, -(mu @ D) - t, cap)


def _ridge_cv(F, Y, kind):
    """Ridge head with unpenalized intercept; lambda chosen by exact LOO via thin SVD."""
    n = F.shape[0]
    m, ym = F.mean(0), Y.mean(0)
    Fc, Yc = F - m, Y - ym
    U, S, Vt = np.linalg.svd(Fc, full_matrices=False)
    s2, UtY = S ** 2, U.T @ Yc
    base = s2.sum() / max(n, 1) + 1e-12
    best = (0.0, base, float('nan'), float('nan'))
    for i, lam in enumerate(base * np.logspace(-4, 2, 13) if n >= 3 else []):
        f = s2 / (s2 + lam)
        fit = U @ (f[:, None] * UtY) + ym
        h = (U ** 2) @ f + 1.0 / n
        loo = Y - (Y - fit) / np.maximum(1.0 - h, 1e-6)[:, None]
        err = float(((Y - loo) ** 2).sum(1).mean())
        acc = float((loo.argmax(1) == Y.argmax(1)).mean()) if kind == 'classification' else float('nan')
        sc = acc - 0.02 * err if kind == 'classification' else -err
        if i == 0 or sc > best[0]:
            best = (sc, lam, err, acc)
    sc, lam, err, acc = best
    W1 = Vt.T @ ((S / (s2 + lam))[:, None] * UtY)
    return dict(W1=W1, b1=ym - m @ W1, score=float(sc), lam=float(lam), loo_err=err, loo_acc=acc)


def _merge(parts, cap):
    """Sparse routing: top units across groups by relevance*alpha; columns scaled by alpha
    (alpha<1 => stronger effective ridge shrinkage on that group)."""
    parts = [p for p in parts if p[4] > 0 and p[1].shape[1] > 0]
    if not parts:
        return None
    W = np.hstack([p[1] * p[4] for p in parts])
    b = np.concatenate([p[2] * p[4] for p in parts])
    idx = np.argsort(-np.concatenate([p[3] * p[4] for p in parts]))[:cap]
    return W[:, idx], b[idx]


def fit_transfer(X, Y, donors, kind='classification', seed=42, max_hidden=256):
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64)
    Y = Y[:, None] if Y.ndim == 1 else Y
    n, d = X.shape
    rng = np.random.default_rng(seed)
    Yc = Y - Y.mean(0)
    cap = int(max(8, min(max_hidden, 4096)))
    groups, skipped = [], []
    for i, D in enumerate(donors or []):
        try:
            W = np.asarray(D['W0'], np.float64)
            b = np.asarray(D['b0'], np.float64).ravel()
            ok = W.ndim == 2 and W.shape[0] == d and b.shape[0] == W.shape[1]
            ok = ok and bool(np.all(np.isfinite(W)) and np.all(np.isfinite(b)))
        except Exception:
            ok = False
        g = _clean(X, Yc, W, b, cap) if ok else None
        if g is not None and g[0].shape[1] > 0:
            groups.append(('donor%d' % i,) + g)
        else:
            skipped.append(i)
    groups.append(('scratch',) + _scratch(X, Yc, cap, rng))
    groups = [g for g in groups if g[1].shape[1] > 0]
    cands = []

    def run(name, Wb):
        if Wb is not None and Wb[0].shape[1] > 0:
            cands.append(dict(name=name, W0=Wb[0], b0=Wb[1], **_ridge_cv(_acts(X, *Wb), Y, kind)))

    for g in groups:
        run(g[0], (g[1], g[2]))
    if not cands:
        raise ValueError('no usable hidden units')
    scores = np.array([c['score'] for c in cands])
    tau = 0.05 if kind == 'classification' else 0.1 * abs(scores.max()) + 1e-12
    alpha = np.exp((scores - scores.max()) / tau)
    alpha = np.where(alpha < 0.05, 0.0, alpha)
    don = [g + (1.0,) for g in groups if g[0] != 'scratch']
    if len(don) > 1:
        run('donor_union', _merge(don, cap))
    if len(groups) > 1:
        run('weighted_union', _merge([g + (float(a),) for g, a in zip(groups, alpha)], cap))
        sel = [g + (1.0,) for g, a in zip(groups, alpha) if a >= 0.5]
        if len(sel) > 1:
            run('selected_union', _merge(sel, cap))
    best = max(cands, key=lambda c: (c['score'], -c['W0'].shape[1]))
    weights = {k: np.ascontiguousarray(best[k]) for k in ('W0', 'b0', 'W1', 'b1')}
    nan2none = lambda v: None if v != v else float(v)
    info = dict(
        chosen=best['name'], hidden=int(best['W0'].shape[1]), n=int(n), d=int(d), k=int(Y.shape[1]),
        kind=kind, seed=int(seed), max_hidden=cap, skipped_donors=skipped, gradient_updates=0,
        group_alpha={g[0]: float(a) for g, a in zip(groups, alpha)},
        cv='exact closed-form LOO on support only (ridge lambda + candidate selection)',
        candidates=[dict(name=c['name'], units=int(c['W0'].shape[1]), lam=c['lam'], cv_score=c['score'],
                         loo_acc=nan2none(c['loo_acc']), loo_err=nan2none(c['loo_err'])) for c in cands])
    return weights, info