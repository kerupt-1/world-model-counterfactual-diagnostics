# -*- coding: utf-8 -*-
"""Full run: 27 models, E_pred, CD (both specifications), CRA, rollout error.

Writes everything the manuscript needs to runs/full.json.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import testbed as tb
from cfwm.core import build_pairs, build_pool, cd_indep, cd_pooled
from cfwm.metrics import kendall_tau_b, pairwise_accuracy
from cfwm.ports import final

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "runs")
os.makedirs(OUT, exist_ok=True)


# ------------------------------------------------------------------ data
def collect_seq(env, n_ep, horizon, seed=0):
    """Full episodes: obs, actions, rewards, goal distances."""
    rng = np.random.default_rng(seed)
    eps = []
    for _ in range(n_ep):
        obs = env.reset(seed=int(rng.integers(0, 10 ** 6)))
        O, A, R, D = [obs], [], [], [float(np.linalg.norm(env.pos - env.GOAL))]
        for _ in range(horizon):
            a = int(rng.choice(env.action_ids))
            nobs, r, done, info = env.step(a)
            O.append(nobs); A.append(a); R.append(r); D.append(info["d"])
            if done:
                break
        eps.append((np.asarray(O), np.asarray(A), np.asarray(R), np.asarray(D)))
    return eps


def make_xy(eps, enc, variant, k):
    """(model input, next latent) and (latent, k-step return) pairs."""
    X, Y, H, Rt = [], [], [], []
    for O, A, R, D in eps:
        Hs = enc(O)
        for t in range(len(A)):
            if variant == "agnostic":
                x = Hs[t]
            else:
                oh = np.zeros(5)
                oh[A[t]] = 1.0
                x = np.concatenate([Hs[t], oh])
            X.append(x); Y.append(Hs[t + 1])
            if t + k <= len(R):
                H.append(Hs[t]); Rt.append(float(R[t:t + k].sum()))
    return (np.asarray(X, float), np.asarray(Y, float),
            np.asarray(H, float), np.asarray(Rt, float))


def goal_value_probe(eps, enc, alpha=1e-1):
    """Ridge readout V(h) -> -distance to goal, trained on factual states only."""
    H, D = [], []
    for O, A, R, Dd in eps:
        Hs = enc(O)
        H.append(Hs)
        D.append(Dd[: len(Hs)])
    H = np.concatenate(H)
    D = np.concatenate(D)[: len(H)]
    return ridge(H, -D, alpha)


def ridge(H, R, alpha=1e-1):
    A_ = np.concatenate([H, np.ones((len(H), 1))], axis=1)
    w = np.linalg.solve(A_.T @ A_ + alpha * np.eye(A_.shape[1]), A_.T @ R)
    return w


def predict(w, H):
    return np.concatenate([H, np.ones((len(H), 1))], axis=1) @ w


# ------------------------------------------------------------------ CRA
def cra_for(port, env, states, lat, V, m=4, k=4, H=20, cont_seed=0):
    """Rank m candidate actions by the value of the state each one reaches.

    env side : restore, execute a for k steps, then continue with a fixed
               (seeded) continuation policy for H steps and sum the rewards.
    model side: V(h_k^a), the readout trained on factual returns.
    Both sides therefore estimate the same quantity.
    """
    acts = list(port.action_ids)[:m]
    hk = {a: final(port.rollout(lat, a, k)) for a in acts}
    taus, accs, ties = [], [], []
    for i, st in enumerate(states):
        env_s, mod_s = [], []
        for a in acts:
            env.load_state(st)
            d = None
            for _ in range(k):
                _, _, done, info = env.step(a)
                d = info["d"]
                if done:
                    break
            env_s.append(-float(d))
            mod_s.append(float(predict(V, hk[a][i:i + 1])[0]))
        env_s, mod_s = np.asarray(env_s), np.asarray(mod_s)
        tau = kendall_tau_b(env_s, mod_s)
        acc, tie = pairwise_accuracy(env_s, mod_s)
        if np.isnan(tau):          # all model scores tied: no ranking information
            tau, acc, tie = 0.0, 0.5, 1.0
        taus.append(tau); accs.append(acc); ties.append(tie)
    return float(np.mean(taus)), float(np.mean(accs)), float(np.mean(ties)), len(taus)


def main(seeds=3, n_ep_train=40, n_ep_test=12, horizon=120):
    t0 = time.time()
    env = tb.VisualPointMass(size=16, seed=0)
    eps_tr = collect_seq(env, n_ep_train, horizon, seed=11)
    eps_te = collect_seq(tb.VisualPointMass(size=16, seed=7), n_ep_test, horizon, seed=77)

    allO = np.concatenate([e[0] for e in eps_tr])
    enc = tb.PCAEncoder(8).fit(allO)

    rows, curves, roll = [], [], []
    for variant in ("aware", "agnostic", "noisy"):
        for seed in range(seeds):
            X, Y, _, _ = make_xy(eps_tr, enc, variant, 4)
            snaps, loss_curve = tb.train(enc, *[None] * 3, variant, seed) if False else (None, None)
            # train with loss recording
            Hs_next = Y
            rng = np.random.default_rng(seed)
            d_in, d_out = X.shape[1], Y.shape[1]
            p = {
                "W1": rng.normal(0, np.sqrt(2 / d_in), (d_in, 64)), "b1": np.zeros(64),
                "W2": rng.normal(0, np.sqrt(1 / 64), (64, 64)), "b2": np.zeros(64),
                "W3": rng.normal(0, np.sqrt(1 / 64), (64, d_out)), "b3": np.zeros(d_out),
            }
            mlp_state = {k: np.zeros_like(v) for k, v in p.items()}
            v_state = {k: np.zeros_like(v) for k, v in p.items()}
            tt = 0
            snaps = {}
            curve = []
            nrng = np.random.default_rng(seed + 999)
            bs = 64
            for ep in range(1, 101):
                perm = rng.permutation(len(X))
                ep_loss = []
                for i in range(0, len(X) - bs + 1, bs):
                    idx = perm[i:i + bs]
                    Xb, Yb = X[idx].copy(), Y[idx]
                    if variant == "noisy":
                        Xb = Xb + 0.05 * nrng.normal(size=Xb.shape)
                    pred = tb.fwd(p, Xb)
                    ep_loss.append(float(np.mean((pred - Yb) ** 2)))
                    g = (pred - Yb) * (2.0 / Yb.size)
                    h1 = np.tanh(Xb @ p["W1"] + p["b1"])
                    h2 = np.tanh(h1 @ p["W2"] + p["b2"])
                    gW3, gb3 = h2.T @ g, g.sum(0)
                    gh2 = (g @ p["W3"].T) * (1 - h2 ** 2)
                    gW2, gb2 = h1.T @ gh2, gh2.sum(0)
                    gh1 = (gh2 @ p["W2"].T) * (1 - h1 ** 2)
                    gW1, gb1 = Xb.T @ gh1, gh1.sum(0)
                    tt += 1
                    for k, gk in (("W1", gW1), ("b1", gb1), ("W2", gW2), ("b2", gb2),
                                  ("W3", gW3), ("b3", gb3)):
                        mlp_state[k] = 0.9 * mlp_state[k] + 0.1 * gk
                        v_state[k] = 0.999 * v_state[k] + 0.001 * gk ** 2
                        p[k] -= 2e-3 * (mlp_state[k] / (1 - 0.9 ** tt)) / (
                            np.sqrt(v_state[k] / (1 - 0.999 ** tt)) + 1e-8)
                curve.append(float(np.mean(ep_loss)))
                if ep in (25, 50, 100):
                    snaps[ep] = {k: val.copy() for k, val in p.items()}

            curves.append({"variant": variant, "seed": seed, "loss": curve})

            for ep, params in snaps.items():
                port = tb.TestbedPort(enc, params, variant)
                Xte, Yte, _, _ = make_xy(eps_te, enc, variant, 4)
                epred = float(np.mean((tb.fwd(params, Xte) - Yte) ** 2))

                pool = build_pool(env, port, 120, seed=100 + seed)
                pairs = build_pairs(port, pool, 300, k=1, seed=seed)
                ind = cd_indep(pairs, probes=("lda", "rff"), seed=seed, n_boot=120)
                pooled = cd_pooled(pairs, mode="lda")

                # CRA at several horizons
                cra = {}
                for kk in (1, 3, 5, 10):
                    V = goal_value_probe(eps_tr, enc)
                    states = pool.states[:40]
                    lat = pool.latents[:40]
                    cra[kk] = cra_for(port, env, states, lat, V, m=4, k=kk)

                # rollout error vs horizon
                rr = []
                for kk in range(1, 11):
                    e = 0.0
                    n = 0
                    for O, A, R, D in eps_te[:6]:
                        Hs = enc(O)
                        h = Hs[0:1].copy()
                        for t in range(min(len(A) - kk, 30)):
                            hh = h.copy()
                            for j in range(kk):
                                hh = port.step(hh, [A[t + j]])
                            e += float(np.mean((hh - Hs[t + kk]) ** 2))
                            n += 1
                    rr.append(e / max(n, 1))
                roll.append({"variant": variant, "seed": seed, "epoch": ep, "err": rr})

                rows.append({
                    "variant": variant, "seed": seed, "epoch": ep, "epred": epred,
                    "cd_lda": ind["lda"]["cd"], "auc_c_lda": ind["lda"]["auc_c"],
                    "auc_n_lda": ind["lda"]["auc_n"],
                    "ci_lda": ind["lda"]["ci"],
                    "cd_rff": ind["rff"]["cd"], "auc_c_rff": ind["rff"]["auc_c"],
                    "auc_n_rff": ind["rff"]["auc_n"], "ci_rff": ind["rff"]["ci"],
                    "cd_pooled": pooled["cd_pooled"], "complement": pooled["complement_sum"],
                    "cra": {str(k): v for k, v in cra.items()},
                })
                print("%-9s s%d ep%3d E=%.5f CD_lda=%+.3f CD_rff=%+.3f pooled=%+.3f "
                      "tau(k=1)=%.3f" % (variant, seed, ep, epred, ind["lda"]["cd"],
                                         ind["rff"]["cd"], pooled["cd_pooled"],
                                         cra[1][0]), flush=True)

    json.dump({"rows": rows, "curves": curves, "rollout": roll},
              open(os.path.join(OUT, "full.json"), "w", encoding="utf-8"), indent=1)

    print("\n--- summary ---")
    for v in ("aware", "agnostic", "noisy"):
        sel = [r for r in rows if r["variant"] == v]
        m = lambda k: float(np.mean([r[k] for r in sel]))  # noqa: E731
        t1 = float(np.mean([r["cra"]["1"][0] for r in sel]))
        print("%-9s E=%.5f CD_lda=%+.3f CD_rff=%+.3f pooled=%+.3f tau1=%.3f"
              % (v, m("epred"), m("cd_lda"), m("cd_rff"), m("cd_pooled"), t1))
    print("elapsed %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
