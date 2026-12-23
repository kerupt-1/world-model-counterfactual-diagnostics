# -*- coding: utf-8 -*-
"""Read-out probes used for CD.

The probe family matters because CD is defined *conditional on it* (Proposition 1).
Three families are provided so that the capacity sweep in the protocol is runnable:

    lda   - difference-of-means direction, then project (linear, most stable)
    logit - L2-regularised logistic regression by IRLS (linear, fitted)
    rff   - random Fourier features followed by lda (approximates an MLP)
    knn   - distance-weighted k-NN vote in delta space (non-parametric)
"""
from __future__ import annotations

import numpy as np


def _safe_unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def fit_direction(pos: np.ndarray, neg: np.ndarray, mode: str = "lda",
                  l2: float = 1e-2, iters: int = 60) -> np.ndarray:
    """Fit a single direction w such that w . delta is the action-response score."""
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    if mode == "lda":
        return _safe_unit(pos.mean(0) - neg.mean(0))
    if mode == "logit":
        return _safe_unit(_logit_irls(pos, neg, l2, iters))
    raise ValueError("unknown direction mode: %r" % (mode,))


def _logit_irls(pos, neg, l2, iters):
    X = np.vstack([pos, neg])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    d = X.shape[1]
    w = np.zeros(d)
    b = 0.0
    for _ in range(iters):
        z = X @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        W = np.clip(p * (1 - p), 1e-6, None)
        g_w = X.T @ (p - y) + l2 * w
        g_b = float(np.sum(p - y))
        H = (X * W[:, None]).T @ X + l2 * np.eye(d)
        try:
            step = np.linalg.solve(H, g_w)
        except np.linalg.LinAlgError:
            break
        step_b = g_b / max(W.sum(), 1e-6)
        w -= step
        b -= step_b
        if np.linalg.norm(step) < 1e-8:
            break
    return w


class RFF:
    """Random Fourier features; a cheap stand-in for an MLP probe."""

    def __init__(self, dim: int, n_features: int = 256, bandwidth: float = 1.0, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, bandwidth / np.sqrt(dim), size=(dim, n_features))
        self.b = rng.uniform(0.0, 2 * np.pi, size=n_features)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return np.cos(np.asarray(X, dtype=float) @ self.W + self.b)


def score_linear(delta: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.asarray(delta, dtype=float) @ w


def score_rff(delta, w_feat, rff):
    return rff(np.asarray(delta, dtype=float)) @ w_feat


def score_knn(delta_train, y_train, delta_test, k: int = 25):
    """Distance-weighted k-NN posterior; returns P(label=1)."""
    xt = np.asarray(delta_test, dtype=float)
    xr = np.asarray(delta_train, dtype=float)
    y = np.asarray(y_train, dtype=float)
    k = int(min(k, len(xr)))
    out = np.empty(len(xt))
    for i, q in enumerate(xt):
        d2 = np.sum((xr - q) ** 2, axis=1)
        idx = np.argpartition(d2, k - 1)[:k]
        w = 1.0 / (np.sqrt(d2[idx]) + 1e-6)
        out[i] = np.sum(w * y[idx]) / np.sum(w)
    return out


def fit_rff_direction(pos, neg, n_features=256, bandwidth=None, seed=0):
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    if bandwidth is None:
        # median heuristic on a stratified random subsample (not a class-biased prefix)
        rng = np.random.default_rng(seed)
        n_pos = min(len(pos), 200)
        n_neg = min(len(neg), 200)
        sub = np.vstack([
            pos[rng.choice(len(pos), n_pos, replace=False)],
            neg[rng.choice(len(neg), n_neg, replace=False)],
        ])
        d2 = np.sum((sub[:, None, :] - sub[None, :, :]) ** 2, axis=-1)
        med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
        bandwidth = 1.0 / np.sqrt(med + 1e-12)
    rff = RFF(pos.shape[1], n_features, bandwidth, seed)
    w_feat = _safe_unit(rff(pos).mean(0) - rff(neg).mean(0))
    return w_feat, rff
