# -*- coding: utf-8 -*-
"""Counterfactual pair construction and the two CD specifications.

Implements, for an arbitrary ModelPort:

  causal pairs    shared prefix state, action a -> a'
  nuisance pairs  same action, observation-level nuisance applied
  null pairs      same (latent, action) drawn twice; absorbs model stochasticity
                  and calibrates "difference with no cause"

and two CD estimators:

  cd_indep   the specification the paper requires (Remark 1): one direction w
             fitted on causal pairs, TWO AUCs each against its own null
             baseline.  CD = AUC_c - AUC_n.
  cd_pooled  the degenerate specification: positives = causal-changed,
             negatives = nuisance-changed, one classifier on the merged set.
             The two family AUCs are then complements (Proposition 2) and
             CD collapses to 2*AUC - 1.

Running both on one checkpoint is the point: it separates "the model has no
action selectivity" from "the estimator cannot see it".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import auc
from .ports import ModelPort, final
from .probes import (fit_direction, fit_rff_direction, score_knn,
                     score_linear, score_rff)


@dataclass
class Pool:
    latents: np.ndarray
    obs: np.ndarray
    states: list


def build_pool(env, port: ModelPort, n_states: int, seed: int = 0,
               max_steps: int = 500_000) -> Pool:
    """Roll a random behaviour policy, snapshotting (state, obs, latent)."""
    rng = np.random.default_rng(seed)
    obs = env.reset(seed=seed)
    lat, ob, st = [], [], []
    steps = 0
    while len(lat) < n_states and steps < max_steps:
        lat.append(port.encode(obs[None])[0])
        ob.append(obs)
        st.append(env.save_state())
        obs, _, done, _ = env.step(int(rng.choice(port.action_ids)))
        steps += 1
        if done:
            obs = env.reset(seed=int(rng.integers(0, 10 ** 6)))
    return Pool(np.asarray(lat, dtype=float), np.asarray(ob), st)


def nuisance_obs(obs: np.ndarray, rng, level: float = 1.0) -> np.ndarray:
    """Observation-level nuisance: gain, additive texture, small shift.

    Never touches the environment state, so any model response to it is
    spurious by construction.
    """
    o = np.asarray(obs, dtype=float).copy()
    o = o * (1.0 + level * rng.uniform(-0.25, 0.25))
    o = o + level * rng.uniform(-0.08, 0.08, size=o.shape)
    sh = int(rng.integers(-1, 2))
    if sh and o.shape[-1] > 2:
        o = np.roll(o, sh, axis=-1)
    return np.clip(o, 0.0, 1.0)


@dataclass
class Pairs:
    d_pos_c: np.ndarray
    d_neg_c: np.ndarray
    d_pos_n: np.ndarray
    d_neg_n: np.ndarray
    cluster: np.ndarray


def build_pairs(port: ModelPort, pool: Pool, n_pairs: int, k: int = 1,
                seed: int = 0, nuisance_level: float = 1.0) -> Pairs:
    rng = np.random.default_rng(seed)
    acts = list(port.action_ids)
    idx = rng.integers(0, len(pool.latents), n_pairs)
    dpc, dnc, dpn, dnn = [], [], [], []
    for i in idx:
        h = pool.latents[i:i + 1]
        a = int(rng.choice(acts))
        a2 = int(rng.choice([x for x in acts if x != a]))

        base_a = final(port.rollout(h, a, k))
        alt = final(port.rollout(h, a2, k))
        null_a = final(port.rollout(h, a, k))      # second draw of the same input

        dpc.append((alt - base_a)[0])
        dnc.append((null_a - base_a)[0])

        h_n = port.encode(nuisance_obs(pool.obs[i], rng, nuisance_level)[None])
        base_n = final(port.rollout(h_n, a, k))
        null_n = final(port.rollout(h_n, a, k))
        dpn.append((base_n - base_a)[0])
        dnn.append((null_n - base_n)[0])

    return Pairs(np.asarray(dpc), np.asarray(dnc), np.asarray(dpn),
                 np.asarray(dnn), idx)


def _score_fn(mode: str, pairs: Pairs, seed: int):
    if mode == "rff":
        wf, rff = fit_rff_direction(pairs.d_pos_c, pairs.d_neg_c, seed=seed)
        return lambda d: score_rff(d, wf, rff)
    if mode == "knn":
        X = np.vstack([pairs.d_pos_c, pairs.d_neg_c])
        y = np.concatenate([np.ones(len(pairs.d_pos_c)),
                            np.zeros(len(pairs.d_neg_c))])
        return lambda d: score_knn(X, y, d, 25)
    w = fit_direction(pairs.d_pos_c, pairs.d_neg_c, mode=mode)
    return lambda d: score_linear(d, w)


def cd_indep(pairs: Pairs, probes=("lda", "logit"), seed: int = 0,
             n_boot: int = 300) -> dict:
    """CD with independent label construction; cluster bootstrap over states."""
    out = {}
    clusters = np.unique(pairs.cluster)
    idx_by_cluster = [np.where(pairs.cluster == c)[0] for c in clusters]

    for mode in probes:
        s = _score_fn(mode, pairs, seed)
        auc_c = auc(s(pairs.d_pos_c), s(pairs.d_neg_c))
        auc_n = auc(s(pairs.d_pos_n), s(pairs.d_neg_n))

        ci = [float("nan"), float("nan")]
        if n_boot and mode != "knn":
            rng = np.random.default_rng(seed + 7)
            diffs = np.empty(n_boot)
            for b in range(n_boot):
                pick = rng.integers(0, len(clusters), len(clusters))
                rows = np.concatenate([idx_by_cluster[p] for p in pick])
                if mode == "rff":
                    wb, rff_b = fit_rff_direction(
                        pairs.d_pos_c[rows], pairs.d_neg_c[rows], seed=seed + b)
                    sb = lambda d, wb=wb, rff_b=rff_b: score_rff(d, wb, rff_b)
                else:
                    wb = fit_direction(pairs.d_pos_c[rows], pairs.d_neg_c[rows], mode=mode)
                    sb = lambda d, wb=wb: score_linear(d, wb)
                diffs[b] = (auc(sb(pairs.d_pos_c[rows]), sb(pairs.d_neg_c[rows]))
                            - auc(sb(pairs.d_pos_n[rows]), sb(pairs.d_neg_n[rows])))
            ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]

        out[mode] = {"auc_c": float(auc_c), "auc_n": float(auc_n),
                     "cd": float(auc_c - auc_n), "ci": ci}
    return out


def cd_pooled(pairs: Pairs, mode: str = "lda") -> dict:
    """Degenerate specification: causal vs nuisance as one binary problem."""
    w = fit_direction(pairs.d_pos_c, pairs.d_pos_n, mode=mode)
    s = lambda d: score_linear(d, w)  # noqa: E731
    a_merge = auc(s(pairs.d_pos_c), s(pairs.d_pos_n))
    a_c = auc(s(pairs.d_pos_c), s(pairs.d_neg_c))
    a_n = auc(s(pairs.d_pos_n), s(pairs.d_neg_n))
    return {"auc_merged": float(a_merge), "cd_pooled": float(2 * a_merge - 1),
            "auc_c": float(a_c), "auc_n": float(a_n),
            "complement_sum": float(a_c + a_n)}
