# -*- coding: utf-8 -*-
"""Model and environment contracts.

The whole point of this package is that the *measurement* is model-agnostic.
To evaluate a real world model you implement `ModelPort`; everything else
(pair construction, CD, CRA, statistics, manifest) is reused unchanged.

`ModelPort` is deliberately tiny. If your checkpoint cannot express one of
these five calls, that is itself a finding worth reporting (see PROTOCOL.md,
"what to do when the port cannot be implemented").
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


class ModelPort:
    """Minimal interface to a frozen world model."""

    name: str = "unnamed"
    action_ids: Sequence[int] = tuple(range(18))
    latent_dim: int | None = None

    # ---------------------------------------------------------------- required
    def encode(self, obs: np.ndarray) -> np.ndarray:
        """(B, ...) observations -> (B, L) latent. Must be deterministic."""
        raise NotImplementedError

    def step(self, latent: np.ndarray, action) -> np.ndarray:
        """(B, L) latents and (B,) actions -> (B, L) next latents.

        Must be callable twice on the same input; if the model is stochastic
        the two results must differ, because the null pair relies on that.
        """
        raise NotImplementedError

    # ---------------------------------------------------------------- optional
    def rollout(self, latent: np.ndarray, action, steps: int = 1) -> np.ndarray:
        """Open-loop rollout of a single action; returns (B, steps, L)."""
        h = np.asarray(latent, dtype=float)
        out = []
        b = h.shape[0]
        act = np.broadcast_to(np.asarray(action), (b,))
        for _ in range(int(steps)):
            h = self.step(h, act)
            out.append(h)
        return np.stack(out, axis=1)

    def decode(self, latent: np.ndarray):
        """(B, L) -> reconstruction, used only for E_pred when available."""
        return None

    def value(self, latent: np.ndarray):
        """Optional built-in value head; not used if a value probe is trained."""
        return None

    def meta(self) -> dict:
        """Everything a reader needs to identify the weights."""
        return {"name": self.name}


def final(roll: np.ndarray) -> np.ndarray:
    """Last latent of a rollout."""
    return roll[:, -1] if roll.ndim == 3 else roll


class EnvPort:
    """Minimal interface to a resettable environment."""

    action_ids: Sequence[int] = ()

    def reset(self, seed: int | None = None) -> np.ndarray:
        raise NotImplementedError

    def step(self, action: int):
        """-> (obs, reward, done, info)"""
        raise NotImplementedError

    def save_state(self) -> Any:
        raise NotImplementedError

    def load_state(self, state: Any) -> None:
        raise NotImplementedError

    def observation(self) -> np.ndarray:
        """Current stacked observation, without advancing the env."""
        raise NotImplementedError
