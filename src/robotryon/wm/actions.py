"""Action normalization, smoothing and joint-order mapping for the world model.

The model works on per-embodiment actions normalized with the training quantiles
(``action_stats.json`` next to the checkpoint: ``{embodiment: {names, q01, q99}}``) to [-1, 1].
Generated actions are de-normalized, smoothed (Savitzky-Golay, always on) and written in the
joint order of the robot YAML, with joints the model does not predict (e.g. a fixed head) taken
from ``fixed_joints``.
"""

from __future__ import annotations

import numpy as np


def normalize(a: np.ndarray, st: dict) -> np.ndarray:
    lo, hi = np.asarray(st["q01"], np.float32), np.asarray(st["q99"], np.float32)
    span = hi - lo
    const = span < 1e-4                                    # e.g. RB-Y1 wheels: always 0
    x = 2 * (a - lo) / np.where(const, 1.0, span) - 1
    return np.clip(np.where(const, 0.0, x), -1.5, 1.5).astype(np.float32)


def denormalize(a: np.ndarray, st: dict) -> np.ndarray:
    lo, hi = np.asarray(st["q01"], np.float32), np.asarray(st["q99"], np.float32)
    span = hi - lo
    return np.where(span < 1e-4, lo, (a + 1) / 2 * span + lo)


def smooth(a: np.ndarray, window: int, order: int) -> np.ndarray:
    """Savitzky-Golay along time; the window shrinks (odd, > order) for short clips."""
    from scipy.signal import savgol_filter
    w = min(int(window), len(a) if len(a) % 2 else len(a) - 1)
    if w <= order:
        return a.copy()
    return savgol_filter(a, w, int(order), axis=0)


def base_name(n: str) -> str:
    """Model action names carry a ``_Pos`` suffix for some robots; YAML joints do not."""
    return n[:-4] if n.endswith("_Pos") else n


def to_robot_order(actions: np.ndarray, names: list[str], joints: list[str], fixed: dict) -> np.ndarray:
    """``(T, len(names))`` model-order actions -> ``(T, len(joints))`` robot-YAML order.

    Joints missing from ``names`` come from ``fixed`` (name -> value); anything else missing raises."""
    idx = {base_name(n): i for i, n in enumerate(names)}
    out = np.zeros((len(actions), len(joints)), np.float32)
    missing = []
    for j, n in enumerate(joints):
        if n is None:                                      # padding slot of the joint vector
            continue
        if n in idx:
            out[:, j] = actions[:, idx[n]]
        elif n in fixed:
            out[:, j] = float(fixed[n])
        else:
            missing.append(n)
    if missing:
        raise KeyError(f"joints {missing} are neither predicted nor in fixed_joints")
    return out
