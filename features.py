"""
features.py - B owns this.

Turns raw universe sensor readings into model features for Stark Protocol.
Works in both batch mode (training on CSV) and live mode (one tick at a time)
using the exact same FeatureBuilder so training and inference never drift.

Output per reading: 18 features
  - 5 z-scores        (current reading vs that universe's normal baseline)
  - 5 rolling-mean z  (average of last WINDOW ticks -> catches slow drift)
  - 5 delta z         (change from previous tick -> catches sudden spikes)
  - 3 summary scores  (mean_abs_z, max_abs_z, mean_abs_roll_z)
"""

from collections import deque
import numpy as np
from schemas import FEATURES

WINDOW = 5       # How many recent ticks the rolling average looks back over
EPSILON = 1e-6   # Prevents division-by-zero if a sensor ever stays flat


def _compute_center_scale(frame, fallback_scale=None):
    """Compute median center and MAD-based spread for a DataFrame slice."""
    n_features = len(FEATURES)
    center = np.zeros(n_features, dtype=float)
    scale = np.ones(n_features, dtype=float)

    for i, f in enumerate(FEATURES):
        med = float(frame[f].median())
        mad = float((frame[f] - med).abs().median())
        raw_scale = 1.4826 * mad  # Converts MAD to normal-distribution std

        center[i] = med
        if raw_scale > EPSILON:
            scale[i] = raw_scale
        elif fallback_scale is not None:
            scale[i] = float(fallback_scale[i])
        else:
            scale[i] = EPSILON

    return center, scale


def robust_center_scale(df):
    """Learn per-universe normal baselines (plus a global fallback) from df.

    Using per-universe baselines stops naturally high/low universes (like U-05
    vs U-09) from triggering false alarms, while median + MAD prevents
    injected anomalies from corrupting the baseline.
    """
    global_center, global_scale = _compute_center_scale(df)
    baselines = {
        "__global__": {"center": global_center, "scale": global_scale}
    }

    for uid, group in df.groupby("universe_id"):
        center, scale = _compute_center_scale(group, fallback_scale=global_scale)
        baselines[uid] = {"center": center, "scale": scale}

    return baselines


class FeatureBuilder:
    """Stateful extractor that tracks recent z-scores per universe."""

    def __init__(self, baselines, window=WINDOW):
        """Store per-universe baselines and initialize rolling history buffers."""
        self.baselines = baselines
        self.window = window
        self.history = {}  # universe_id -> deque of recent z-score vectors

    def _get_baseline(self, uid):
        """Return (center, scale) for `uid`, falling back to __global__."""
        entry = self.baselines.get(uid, self.baselines["__global__"])
        return entry["center"], entry["scale"]

    def update(self, reading):
        """Convert one universe reading dict into an 18-element feature vector."""
        uid = reading["universe_id"]
        center, scale = self._get_baseline(uid)

        # 1. Z-scores relative to this universe's baseline
        values = np.array([float(reading[f]) for f in FEATURES], dtype=float)
        z = (values - center) / scale

        # 2. One-step jump (spike signal) and rolling average (drift signal)
        hist = self.history.setdefault(uid, deque(maxlen=self.window))
        diff = z - hist[-1] if hist else np.zeros_like(z)
        hist.append(z)
        roll_z = np.mean(hist, axis=0)

        # 3. Cross-sensor magnitude summaries
        mean_abs_z = np.array([np.mean(np.abs(z))], dtype=float)
        max_abs_z = np.array([np.max(np.abs(z))], dtype=float)
        mean_abs_roll_z = np.array([np.mean(np.abs(roll_z))], dtype=float)

        return np.concatenate([z, roll_z, diff, mean_abs_z, max_abs_z, mean_abs_roll_z])

    def reset(self):
        """Clear all rolling histories (call when restarting a simulation)."""
        self.history.clear()


def build_training_matrix(df, baselines, window=WINDOW):
    """Replay a DataFrame tick by tick through FeatureBuilder for training/eval."""
    builder = FeatureBuilder(baselines, window=window)
    rows = df.sort_values(["t", "universe_id"]).to_dict("records")
    X = np.array([builder.update(r) for r in rows], dtype=float)
    labels = np.array([r.get("label", 0) for r in rows], dtype=int)
    return X, labels
