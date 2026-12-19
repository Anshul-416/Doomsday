"""
features.py - B owns this.
Turns raw telemetry into model features. Works live (one tick at a time) and in batch (training).
"""
from collections import deque
import numpy as np
from schemas import FEATURES

WINDOW = 5   # how many recent ticks the rolling features look at


def robust_center_scale(df):
    """Healthy centre and spread of each feature, learned from the data.
    Median and MAD are used so the few anomalous rows do not shift them."""
    center, scale = {}, {}
    for f in FEATURES:
        med = df[f].median()
        mad = (df[f] - med).abs().median()
        center[f] = float(med)
        scale[f] = float(1.4826 * mad)
    return center, scale


class FeatureBuilder:
    """Keeps a short history per universe and returns 15 features per reading:
    5 z-scores, 5 rolling-mean z-scores, 5 one-step differences."""

    def __init__(self, center, scale, window=WINDOW):
        self.center = np.array([center[f] for f in FEATURES])
        self.scale = np.array([scale[f] for f in FEATURES])
        self.window = window
        self.history = {}   # universe_id -> deque of recent z-score vectors

    def update(self, reading):
        uid = reading["universe_id"]
        z = (np.array([reading[f] for f in FEATURES]) - self.center) / self.scale
        hist = self.history.setdefault(uid, deque(maxlen=self.window))
        diff = z - hist[-1] if hist else np.zeros(len(FEATURES))
        hist.append(z)
        return np.concatenate([z, np.mean(hist, axis=0), diff])


def build_training_matrix(df, center, scale):
    """Batch mode: replays the CSV tick by tick through the same FeatureBuilder
    that is used live, so training and live features can never differ."""
    builder = FeatureBuilder(center, scale)
    rows = df.sort_values(["t", "universe_id"]).to_dict("records")
    X = np.array([builder.update(r) for r in rows])
    labels = np.array([r.get("label", 0) for r in rows])
    return X, labels
