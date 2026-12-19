"""
features.py - B owns this.

Turns raw universe sensor readings into model features for Stark Protocol.
Combines:
  - Your clean single-path design (same FeatureBuilder for batch training & live ticks)
  - Your schemas.py FEATURES import and MAD-based robust spread
  - Per-universe baselines (with a global fallback for unseen universes)
  - 3 cross-sensor summary features (mean_abs_z, max_abs_z, mean_abs_roll_z)
  - Zero-division guards and a reset() helper for restarting demos

Output per reading: 18 features
  - 5 z-scores (current reading vs that universe's normal baseline)
  - 5 rolling-mean z-scores (average of last WINDOW ticks -> catches slow drift)
  - 5 delta z-scores (change from previous tick -> catches sudden spikes)
  - 3 summary magnitudes (overall mean/max deviation across all 5 sensors)
"""

from collections import deque
import numpy as np
from schemas import FEATURES

WINDOW = 5          # How many recent ticks the rolling average looks back over
EPSILON = 1e-6      # Prevents division-by-zero if a sensor ever stays flat


def robust_center_scale(df):
    """Learn each universe's normal center and spread from historical data.

    Uses median and MAD (Median Absolute Deviation) instead of mean/std so
    injected anomalies do not skew what "normal" looks like. Also computes
    a global fallback baseline in case a new universe_id appears live.

    Returns:
        baselines: dict mapping universe_id -> {"center": np.ndarray, "scale": np.ndarray},
                   plus a "__global__" fallback entry.
    """
    n_features = len(FEATURES)

    # Global fallback across all universes
    global_center = np.zeros(n_features, dtype=float)
    global_scale = np.ones(n_features, dtype=float)
    for i, f in enumerate(FEATURES):
        med = float(df[f].median())
        mad = float((df[f] - med).abs().median())
        global_center[i] = med
        global_scale[i] = max(1.4826 * mad, EPSILON)

    baselines = {"__global__": {"center": global_center, "scale": global_scale}}

    # Per-universe baselines (so U-09's normal energy doesn't clash with U-05's)
    for uid, group in df.groupby("universe_id"):
        center = np.zeros(n_features, dtype=float)
        scale = np.ones(n_features, dtype=float)
        for i, f in enumerate(FEATURES):
            med = float(group[f].median())
            mad = float((group[f] - med).abs().median())
            # Fall back to global scale if a universe has too few/flat rows
            raw_scale = 1.4826 * mad
            center[i] = med
            scale[i] = raw_scale if raw_scale > EPSILON else global_scale[i]
        baselines[uid] = {"center": center, "scale": scale}

    return baselines


class FeatureBuilder:
    """Stateful feature extractor that keeps a short rolling history per universe.

    Returns 18 features per reading:
      [5 z-scores, 5 rolling-mean z-scores, 5 delta z-scores,
       mean_abs_z, max_abs_z, mean_abs_roll_z]
    """

    def __init__(self, baselines, window=WINDOW):
        """Store per-universe baselines and initialize empty rolling histories."""
        self.baselines = baselines
        self.window = window
        self.history = {}  # universe_id -> deque of recent z-score vectors

    def _get_baseline(self, uid):
        """Return (center, scale) arrays for `uid`, or the global fallback."""
        entry = self.baselines.get(uid, self.baselines["__global__"])
        return entry["center"], entry["scale"]

    def update(self, reading):
        """Process one universe reading and return its 18-element feature vector."""
        uid = reading["universe_id"]
        center, scale = self._get_baseline(uid)

        # 1. Baseline z-scores for all 5 sensors
        values = np.array([float(reading[f]) for f in FEATURES], dtype=float)
        z = (values - center) / scale

        # 2. One-step jump (spike detector) and rolling mean (drift detector)
        hist = self.history.setdefault(uid, deque(maxlen=self.window))
        diff = z - hist[-1] if hist else np.zeros_like(z)
        hist.append(z)
        roll_z = np.mean(hist, axis=0)

        # 3. Cross-sensor summary magnitudes
        mean_abs_z = np.array([np.mean(np.abs(z))], dtype=float)
        max_abs_z = np.array([np.max(np.abs(z))], dtype=float)
        mean_abs_roll_z = np.array([np.mean(np.abs(roll_z))], dtype=float)

        return np.concatenate([z, roll_z, diff, mean_abs_z, max_abs_z, mean_abs_roll_z])

    def reset(self):
        """Clear all rolling histories (call when restarting the live simulation)."""
        self.history.clear()


def build_training_matrix(df, baselines, window=WINDOW):
    """Batch mode: replay a DataFrame tick by tick through FeatureBuilder.

    Using the exact same builder for training and live inference guarantees
    zero train/serving feature mismatch.

    Returns:
        X:      np.ndarray of shape (n_rows, 18)
        labels: np.ndarray of shape (n_rows,)
    """
    builder = FeatureBuilder(baselines, window=window)
    rows = df.sort_values(["t", "universe_id"]).to_dict("records")
    X = np.array([builder.update(r) for r in rows], dtype=float)
    labels = np.array([r.get("label", 0) for r in rows], dtype=int)
    return X, labels
