# -*- coding: utf-8 -*-
"""Controlled visual testbed: image -> encoder -> latent dynamics -> readout.

REAL computation, but NOT a benchmark of IRIS/DreamerV3. Its only purpose is to
let the diagnostic be tested where the true transition is known, so that a
failure can be attributed to the statistic rather than to an unknown ground
truth. Results from here must be reported as a new synthetic testbed.

obs (16x16: blob + flickering distractor + gain nuisance)
  -> PCA encoder phi                                   -> latent h (8-d)
  -> action-conditioned MLP f_theta (2x64 tanh, Adam)  -> h'
  -> (CRA only) ridge readout V(h)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cfwm.core import build_pairs, build_pool, cd_indep, cd_pooled
from cfwm.metrics import kendall_tau_b, pairwise_accuracy
from cfwm.ports import ModelPort, final


# --------------------------------------------------------------------- the task
class VisualPointMass:
    action_ids = (0, 1, 2, 3, 4)
    MOVES = np.array([[0.15, 0.0], [-0.15, 0.0], [0.0, 0.15], [0.0, -0.15], [0.0, 0.0]])
    GOAL = np.array([0.65, 0.65])

    def __init__(self, size=16, horizon=40, seed=0):
        self.size, self.horizon = size, horizon
        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros(2)
        self.dist = np.zeros(2)
        self.gain = 1.0
        self.t = 0

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        ang = self.rng.uniform(0, 2 * np.pi)
        self.pos = 0.55 * np.array([np.cos(ang), np.sin(ang)])
        self.dist = self.rng.uniform(-0.9, 0.9, size=2)
        self.gain, self.t = 1.0, 0
        return self.obs()

    def step(self, a):
        self.pos = np.clip(self.pos + self.MOVES[int(a)], -1, 1)
        self.t += 1
        self.gain = 1.0 + 0.10 * self.rng.normal()
        d = float(np.linalg.norm(self.pos - self.GOAL))
        # dense reward so that candidate actions are not tied under k-step return
        r = 1.0 if d < 0.12 else -d
        return self.obs(), r, self.t >= self.horizon, {"d": d}

    def save_state(self):
        return (self.pos.copy(), self.dist.copy(), self.gain, self.t,
                self.rng.bit_generator.state)

    def load_state(self, s):
        self.pos, self.dist, self.gain, self.t, bg = s
        self.pos, self.dist = self.pos.copy(), self.dist.copy()
        self.rng.bit_generator.state = bg

    def obs(self):
        s = self.size
        yy, xx = np.mgrid[0:s, 0:s].astype(float)
        u = xx / (s - 1) * 2 - 1
        v = yy / (s - 1) * 2 - 1
        blob = np.exp(-((u - self.pos[0]) ** 2 + (v - self.pos[1]) ** 2) / (2 * 0.12 ** 2))
        d2 = 0.45 * np.exp(-((u - self.dist[0]) ** 2 + (v - self.dist[1]) ** 2) / (2 * 0.10 ** 2))
        return np.clip((0.9 * blob + d2) * self.gain, 0, 1).astype(np.float32)[None]


class PCAEncoder:
    def __init__(self, dim=8):
        self.dim = dim
        self.mu = np.zeros(1)
        self.W = np.zeros((1, dim))

    def fit(self, frames):
        X = frames.reshape(len(frames), -1).astype(float)
        self.mu = X.mean(0)
        _, _, Vt = np.linalg.svd(X - self.mu, full_matrices=False)
        self.W = Vt[: self.dim].T
        return self

    def __call__(self, obs):
        X = np.asarray(obs).reshape(len(obs), -1).astype(float) - self.mu
        return X @ self.W


def fwd(params, X):
    h1 = np.tanh(X @ params["W1"] + params["b1"])
    h2 = np.tanh(h1 @ params["W2"] + params["b2"])
    return h2 @ params["W3"] + params["b3"]


class TestbedPort(ModelPort):
    def __init__(self, enc, params, variant, n_act=5):
        self.enc, self.params, self.variant = enc, params, variant
        self.action_ids = tuple(range(n_act))
        self.latent_dim = enc.dim
        self.name = "testbed/%s" % variant

    def _inp(self, H, a):
        if self.variant == "agnostic":
            return H
        oh = np.zeros((len(H), 5))
        oh[np.arange(len(H)), np.asarray(a, int)] = 1.0
        return np.concatenate([H, oh], axis=1)

    def encode(self, obs):
        return self.enc(obs)

    def step(self, latent, action):
        H = np.asarray(latent, float)
        a = np.broadcast_to(np.asarray(action, int), (len(H),))
        return fwd(self.params, self._inp(H, a))

    def rollout(self, latent, action, steps=1):
        h = np.asarray(latent, float)
        acts = np.broadcast_to(np.asarray(action, int), (len(h),))
        out = []
        for _ in range(int(steps)):
            h = self.step(h, acts)
            out.append(h)
        return np.stack(out, axis=1)


# ---------------------------------------------------------------------- training
def collect(env, n, seed=0):
    rng = np.random.default_rng(seed)
    obs = env.reset(seed=seed)
    O, A, NO = [], [], []
    while len(O) < n:
        a = int(rng.choice(env.action_ids))
        nobs, _, done, _ = env.step(a)
        O.append(obs); A.append(a); NO.append(nobs)
        obs = nobs
        if done:
            obs = env.reset(seed=int(rng.integers(0, 10 ** 6)))
    return np.asarray(O), np.asarray(A), np.asarray(NO)


def train(enc, O, A, NO, variant, seed, epochs_max=100, bs=64, lr=2e-3):
    Hs, Hn = enc(O), enc(NO)
    n_act = 5
    if variant == "agnostic":
        X = Hs
    else:
        oh = np.zeros((len(Hs), n_act))
        oh[np.arange(len(Hs)), A] = 1.0
        X = np.concatenate([Hs, oh], axis=1)
    d_in, d_out = X.shape[1], Hn.shape[1]
    rng = np.random.default_rng(seed)
    p = {
        "W1": rng.normal(0, np.sqrt(2 / d_in), (d_in, 64)), "b1": np.zeros(64),
        "W2": rng.normal(0, np.sqrt(1 / 64), (64, 64)), "b2": np.zeros(64),
        "W3": rng.normal(0, np.sqrt(1 / 64), (64, d_out)), "b3": np.zeros(d_out),
    }
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    t = 0
    snaps = {}
    noise_rng = np.random.default_rng(seed + 999)

    for ep in range(1, epochs_max + 1):
        perm = rng.permutation(len(X))
        for i in range(0, len(X) - bs + 1, bs):
            idx = perm[i:i + bs]
            Xb = X[idx].copy()
            if variant == "noisy":
                Xb = Xb + 0.05 * noise_rng.normal(size=Xb.shape)
            Yb = Hn[idx]
            y = fwd(p, Xb)
            g = (y - Yb) * (2.0 / Yb.size)
            h1 = np.tanh(Xb @ p["W1"] + p["b1"])
            h2 = np.tanh(h1 @ p["W2"] + p["b2"])
            gW3, gb3 = h2.T @ g, g.sum(0)
            gh2 = (g @ p["W3"].T) * (1 - h2 ** 2)
            gW2, gb2 = h1.T @ gh2, gh2.sum(0)
            gh1 = (gh2 @ p["W2"].T) * (1 - h1 ** 2)
            gW1, gb1 = Xb.T @ gh1, gh1.sum(0)
            t += 1
            b1_, b2_, eps = 0.9, 0.999, 1e-8
            for k, gk in (("W1", gW1), ("b1", gb1), ("W2", gW2), ("b2", gb2),
                          ("W3", gW3), ("b3", gb3)):
                m[k] = b1_ * m[k] + (1 - b1_) * gk
                v[k] = b2_ * v[k] + (1 - b2_) * gk ** 2
                p[k] -= lr * (m[k] / (1 - b1_ ** t)) / (np.sqrt(v[k] / (1 - b2_ ** t)) + eps)
        if ep in (25, 50, 100):
            snaps[ep] = {k: val.copy() for k, val in p.items()}
    return snaps


def epred(params, enc, O, A, NO, variant):
    Hs, Hn = enc(O), enc(NO)
    if variant == "agnostic":
        X = Hs
    else:
        oh = np.zeros((len(Hs), 5))
        oh[np.arange(len(Hs)), A] = 1.0
        X = np.concatenate([Hs, oh], axis=1)
    return float(np.mean((fwd(params, X) - Hn) ** 2))


# -------------------------------------------------------------------------- main
def main(n_pairs=300, n_states=120, seeds=3):
    t0 = time.time()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
    os.makedirs(out, exist_ok=True)

    env = VisualPointMass(size=16, seed=0)
    O, A, NO = collect(env, 3000, seed=1)
    enc = PCAEncoder(8).fit(O)
    Ote, Ate, NOte = collect(VisualPointMass(size=16, seed=7), 800, seed=7)

    rows = []
    for variant in ("aware", "agnostic", "noisy"):
        for seed in range(seeds):
            snaps = train(enc, O, A, NO, variant, seed)
            for ep, params in snaps.items():
                port = TestbedPort(enc, params, variant)
                pool = build_pool(env, port, n_states, seed=100 + seed)
                pairs = build_pairs(port, pool, n_pairs, k=1, seed=seed)
                ind = cd_indep(pairs, probes=("lda",), seed=seed, n_boot=120)["lda"]
                pooled = cd_pooled(pairs, mode="lda")
                rows.append({
                    "variant": variant, "seed": seed, "epoch": ep,
                    "epred": epred(params, enc, Ote, Ate, NOte, variant),
                    "auc_c": ind["auc_c"], "auc_n": ind["auc_n"], "cd": ind["cd"],
                    "ci_lo": ind["ci"][0], "ci_hi": ind["ci"][1],
                    "cd_pooled": pooled["cd_pooled"],
                    "complement_sum": pooled["complement_sum"],
                })
                print("%-9s seed=%d ep=%3d  E=%.5f  AUC_c=%.3f  AUC_n=%.3f  CD=%+.3f  "
                      "pooled=%+.3f  sum=%.3f"
                      % (variant, seed, ep, rows[-1]["epred"], ind["auc_c"],
                         ind["auc_n"], ind["cd"], pooled["cd_pooled"],
                         pooled["complement_sum"]), flush=True)

    with open(os.path.join(out, "quick_check.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)

    # summary
    print("\n--- summary (mean over seeds x stages) ---")
    for variant in ("aware", "agnostic", "noisy"):
        sel = [r for r in rows if r["variant"] == variant]
        m = lambda k: float(np.mean([r[k] for r in sel]))  # noqa: E731
        print("%-9s E_pred=%.5f  CD=%+.3f [AUC_c=%.3f AUC_n=%.3f]  pooled=%+.3f"
              % (variant, m("epred"), m("cd"), m("auc_c"), m("auc_n"), m("cd_pooled")))
    print("elapsed %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
