"""Donor-prior shrinkage LDA for few-shot glyph features (NumPy only).

fit(X, Y, Z) -> W (d,k), b (k,); predict argmax(features @ W + b).
Idea: unlabeled bank Z (disjoint old classes) gives a covariance prior for
"how features vary"; its dominant high-variance directions (old-class / style
nuisance) get down-weighted by whitening, eigen-shrinkage keeps it stable.
With more shots, the prior is blended with the support's own within-class
scatter (trace-matched), so domain shift is corrected as data allows.
Means come ONLY from support, so a shifted bank mean cannot bias decisions.
Limitations: Z covariance includes old between-class variance (over-whitens
directions that may matter for new classes; tau softens this); assumes
roughly shared Gaussian class covariance; equal class priors; empty classes
get a degenerate column; O(d^3) eigendecomposition (fine for d<=1024).
"""
import numpy as np


def fit(X, Y, Z, tau=0.3, d0=20.0, eps=1e-8):
    X, Y, Z = (np.asarray(a, dtype=np.float64) for a in (X, Y, Z))
    n, k = Y.shape
    Zc = Z - Z.mean(0)
    S = Zc.T @ Zc / max(len(Z) - 1, 1)                  # donor covariance prior
    cnt = Y.sum(0)
    M = (Y.T @ X) / np.maximum(cnt, 1)[:, None]          # class means
    dof = max(n - int((cnt > 0).sum()), 0)
    C = S / max(np.trace(S), eps)
    if dof > 0:
        R = X - Y @ M
        Sw = R.T @ R / dof
        tw = np.trace(Sw)
        if tw > eps:
            beta = dof / (dof + d0)                     # trust support more as n grows
            C = (1 - beta) * C + beta * Sw / tw
    lam, V = np.linalg.eigh((C + C.T) / 2)
    lam = np.clip(lam, 0, None)
    lam = lam + tau * lam.mean() + eps                  # eigen-shrinkage, stable inverse
    P = (V / lam) @ V.T
    c = M[cnt > 0].mean(0) if (cnt > 0).any() else X.mean(0)
    Mc = M - c
    W = P @ Mc.T
    b = -c @ W - 0.5 * np.einsum('kd,dk->k', Mc, W)
    return W, b
