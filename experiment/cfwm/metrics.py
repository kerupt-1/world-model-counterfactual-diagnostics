# -*- coding: utf-8 -*-
"""Rank statistics and effect sizes used by the diagnostic.

All functions are pure numpy so that they can be unit-tested without a model.
"""
from __future__ import annotations

import numpy as np


def average_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks with ties replaced by their average rank (1-based)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=float)
    sx = x[order]
    i = 0
    while i < sx.size:
        j = i
        while j + 1 < sx.size and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def auc(pos, neg) -> float:
    """Mann-Whitney AUC = P(score_pos > score_neg) + 0.5 P(tie).

    Defined for arbitrary ties, including the degenerate case where every
    negative score is identical (deterministic models produce delta == 0).
    """
    pos = np.asarray(pos, dtype=float).ravel()
    neg = np.asarray(neg, dtype=float).ravel()
    n1, n2 = pos.size, neg.size
    if n1 == 0 or n2 == 0:
        return float("nan")
    r = average_ranks(np.concatenate([pos, neg]))
    rp = r[:n1].sum()
    return float((rp - n1 * (n1 + 1) / 2.0) / (n1 * n2))


def auc_hanley_se(a: float, n1: int, n2: int) -> float:
    """Hanley-McNeil standard error of a single AUC."""
    if n1 < 1 or n2 < 1:
        return float("nan")
    q1 = a / (2.0 - a) if a < 2.0 else np.nan
    q2 = 2.0 * a * a / (1.0 + a) if a > -1.0 else np.nan
    var = (a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n2 - 1) * (q2 - a * a)) / (n1 * n2)
    return float(np.sqrt(max(var, 0.0)))


def mde_two_sided(se: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """Minimum detectable effect for a z-test with the given SE."""
    from math import sqrt

    z_a = _z(1 - alpha / 2)
    z_b = _z(power)
    return float((z_a + z_b) * se)


def _z(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation)."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = np.sqrt(-2 * np.log(p))
        return float(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > phigh:
        q = np.sqrt(-2 * np.log(1 - p))
        return -float(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return float(((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def kendall_tau_b(x, y) -> float:
    """Kendall tau-b over all pairs; O(m^2), intended for m <= 32 candidates."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = x.size
    if n < 2:
        return float("nan")
    conc = disc = tie_x = tie_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tie_x += 1
            elif dy == 0:
                tie_y += 1
            elif (dx > 0) == (dy > 0):
                conc += 1
            else:
                disc += 1
    denom = np.sqrt((conc + disc + tie_x) * (conc + disc + tie_y))
    return float("nan") if denom == 0 else float((conc - disc) / denom)


def pairwise_accuracy(x, y):
    """(accuracy, tie_rate) over pairs that are not tied in both rankings."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    n = x.size
    conc = disc = tied = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                tied += 1
            elif dx == 0 or dy == 0:
                tied += 1
            elif (dx > 0) == (dy > 0):
                conc += 1
            else:
                disc += 1
    total = conc + disc
    acc = float("nan") if total == 0 else conc / total
    rate = float("nan") if n < 2 else tied / (n * (n - 1) / 2)
    return acc, rate


def cluster_bootstrap(values_by_cluster, n_boot=2000, seed=0):
    """Bootstrap a mean over clusters; returns (mean, lo, hi) at 95%."""
    clusters = [np.asarray(v, dtype=float) for v in values_by_cluster]
    clusters = [c for c in clusters if c.size]
    if not clusters:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    k = len(clusters)
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, k, k)
        means[b] = np.mean([clusters[i].mean() for i in idx])
    return float(np.mean([c.mean() for c in clusters])), \
           float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bh_fdr(pvals, alpha=0.05):
    """Benjamini-Hochberg adjusted p-values (NaN-safe)."""
    p = np.asarray(pvals, dtype=float)
    mask = ~np.isnan(p)
    out = np.full(p.shape, np.nan)
    idx = np.where(mask)[0]
    if idx.size == 0:
        return out
    order = idx[np.argsort(p[idx])]
    m = order.size
    adj = np.empty(m)
    prev = 1.0
    for k in range(m - 1, -1, -1):
        val = p[order[k]] * m / (k + 1)
        prev = min(prev, val)
        adj[k] = prev
    out[order] = np.minimum(adj, 1.0)
    return out
