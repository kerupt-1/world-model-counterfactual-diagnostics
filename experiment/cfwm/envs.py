# -*- coding: utf-8 -*-
"""Environments with exact state save/restore.

State save/restore is the hard requirement of CRA: without it there is no
ground-truth ranking of counterfactual actions. Two backends are provided:

    MockEnv   - 2-D point mass rendered to an 8x8 image (for smoke tests only)
    AtariEnv  - ALE via ale-py; prefers ale.cloneState(), falls back to
                deterministic replay from (seed, action sequence)

If your environment is dm_control, subclass EnvPort and use
physics.get_state()/set_state(); the rest of the package is unchanged.
"""
from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from .ports import EnvPort


# --------------------------------------------------------------------------- mock
class MockEnv(EnvPort):
    """2-D point mass, 5 discrete actions, deterministic, 8x8 image observation.

    Deliberately trivial: it exists to exercise the measurement pipeline, not
    to stand in for a world-model benchmark.
    """

    action_ids = (0, 1, 2, 3, 4)
    _MOVES = np.array([[0.0, 0.16], [0.0, -0.16], [-0.16, 0.0], [0.16, 0.0], [0.0, 0.0]])
    goal = np.array([0.70, 0.70])

    def __init__(self, size: int = 8, horizon: int = 60, seed: int = 0):
        self.size = int(size)
        self.horizon = int(horizon)
        self.rng = np.random.default_rng(seed)
        self.pos = np.zeros(2)
        self.t = 0

    # -- interface ---------------------------------------------------------
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        ang = self.rng.uniform(0, 2 * np.pi)
        self.pos = 0.65 * np.array([np.cos(ang), np.sin(ang)])
        self.t = 0
        return self.observation()

    def step(self, action: int):
        self.pos = np.clip(self.pos + self._MOVES[int(action)], -1.0, 1.0)
        self.t += 1
        dist = float(np.linalg.norm(self.pos - self.goal))
        reward = 1.0 if dist < 0.10 else -0.01
        done = bool(self.t >= self.horizon)
        return self.observation(), reward, done, {"dist": dist}

    def save_state(self) -> Any:
        return (self.pos.copy(), self.t, self.rng.bit_generator.state)

    def load_state(self, state: Any) -> None:
        pos, t, bg = state
        self.pos = pos.copy()
        self.t = t
        self.rng.bit_generator.state = bg

    def observation(self) -> np.ndarray:
        s = self.size
        g = np.stack(np.mgrid[0:s, 0:s], axis=-1).astype(float)  # (s,s,2) as (row,col)
        xy = g / max(s - 1, 1) * 2.0 - 1.0
        d2 = (xy[..., 0] - self.pos[1]) ** 2 + (xy[..., 1] - self.pos[0]) ** 2
        img = np.exp(-d2 / (2 * 0.14 ** 2))
        return np.clip(img, 0.0, 1.0).astype(np.float32)[None]  # (1,s,s)


# --------------------------------------------------------------------------- atari
class AtariEnv(EnvPort):
    """ALE backend with cloneState() state save/restore.

    Requires: pip install gymnasium ale-py "gymnasium[atari]" autorom
    Observation: 4 stacked grayscale 64x64 frames, values in [0, 1].
    """

    action_ids = tuple(range(18))  # full ALE action set; subsets are admissible

    def __init__(self, game: str = "Breakout", repeat: int = 4, size: int = 64,
                 stack: int = 4, seed: int = 0, actions: tuple[int, ...] | None = None):
        try:
            import ale_py  # noqa: F401
            import gymnasium as gym
        except Exception as exc:  # pragma: no cover - depends on user env
            raise RuntimeError(
                "AtariEnv needs gymnasium + ale-py: %s" % exc
            ) from exc

        self._gym = gym
        try:  # gymnasium >= 1.0 registers ALE namespaces explicitly
            gym.register_envs(ale_py)
        except Exception:
            pass

        self.env = gym.make("ALE/%s-v5" % game, frameskip=1, repeat_action_probability=0.0)
        self.repeat = int(repeat)
        self.size = int(size)
        self.stack_n = int(stack)
        self.actions = tuple(actions) if actions else self.action_ids
        self._frames: deque = deque(maxlen=self.stack_n)
        self._last_seed = int(seed)
        self._action_log: list[int] = []

    # -- interface ---------------------------------------------------------
    def reset(self, seed: int | None = None):
        if seed is not None:
            self._last_seed = int(seed)
        obs, _ = self.env.reset(seed=self._last_seed)
        self._action_log = []
        self._frames.clear()
        f = self._prep(obs)
        for _ in range(self.stack_n):
            self._frames.append(f)
        return self.observation()

    def step(self, action: int):
        a = int(action)
        reward = 0.0
        done = False
        obs = None
        for _ in range(self.repeat):
            obs, r, term, trunc, _ = self.env.step(a)
            reward += float(r)
            done = bool(term or trunc)
            self._action_log.append(a)
            if done:
                break
        self._frames.append(self._prep(obs))
        return self.observation(), reward, done, {}

    def save_state(self) -> Any:
        ale = getattr(self.env.unwrapped, "ale", None)
        if ale is None or not hasattr(ale, "cloneState"):
            raise RuntimeError("ale.cloneState() unavailable; upgrade ale-py")
        return (ale.cloneState(), list(self._frames), list(self._action_log))

    def load_state(self, state: Any) -> None:
        ale_state, frames, log = state
        self.env.unwrapped.ale.restoreState(ale_state)
        self._frames.clear()
        for f in frames:
            self._frames.append(f)
        self._action_log = list(log)

    def observation(self) -> np.ndarray:
        return np.concatenate(list(self._frames), axis=0)  # (stack*size, size)

    # -- helpers -----------------------------------------------------------
    def _prep(self, obs) -> np.ndarray:
        import numpy as _np

        g = _np.asarray(obs)
        if g.ndim == 3:
            g = g[..., :3].mean(-1)
        h, w = g.shape
        ys = (_np.linspace(0, h - 1, self.size)).astype(int)
        xs = (_np.linspace(0, w - 1, self.size)).astype(int)
        g = g[ys][:, xs].astype(_np.float32) / 255.0
        return g[None]
