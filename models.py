"""
models.py - B owns this.
Isolation Forest anomaly detector. Exposes score_tick(readings) from the contract.
The model is trained automatically from data.csv the first time this file is imported.
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from features import FeatureBuilder, build_training_matrix, robust_center_scale

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "iforest.joblib")
EMA_ALPHA = 0.5  # Smoothing factor for stability (higher = faster response, more flicker)


def train(save=True):
    """Train IsolationForest on data.csv using per-universe baselines and save the bundle."""
    if not os.path.exists(DATA_PATH):
        from simulator import generate_csv
        generate_csv(DATA_PATH)

    df = pd.read_csv(DATA_PATH)
    baselines = robust_center_scale(df)
    X, labels = build_training_matrix(df, baselines)

    forest = IsolationForest(n_estimators=200, random_state=0, n_jobs=-1)
    forest.fit(X)  # Unsupervised: labels are NOT used for fitting
    raw = -forest.score_samples(X)  # Higher = more anomalous

    # Calibrate raw -> 0..1 using labels only as a reference scale
    lo = float(np.percentile(raw[labels == 0], 90)) if (labels == 0).any() else float(np.percentile(raw, 50))
    hi = float(np.percentile(raw[labels == 1], 50)) if labels.sum() else float(np.percentile(raw, 99.5))
    if hi <= lo:
        hi = lo + 1e-6

    bundle = {
        "forest": forest,
        "baselines": baselines,
        "lo": lo,
        "hi": hi,
    }
    if save:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(bundle, MODEL_PATH)
    return bundle


_bundle = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else train()
_builder = FeatureBuilder(_bundle["baselines"])
_ema = {}  # universe_id -> EMA-smoothed stability score


def reset_scorer():
    """Reset rolling feature history and EMA state (call when restarting the simulation)."""
    _builder.reset()
    _ema.clear()


def score_tick(readings):
    """Score one tick of readings from simulator.next_tick().

    Returns:
        dict: {"U-01": {"stability": 0-100, "anomaly": 0-1}, ...}
    """
    if not readings:
        return {}

    X = np.array([_builder.update(r) for r in readings], dtype=float)
    raw = -_bundle["forest"].score_samples(X)
    denom = max(_bundle["hi"] - _bundle["lo"], 1e-6)
    anomaly = np.clip((raw - _bundle["lo"]) / denom, 0.0, 1.0)

    out = {}
    for r, a in zip(readings, anomaly):
        uid = r["universe_id"]
        stability = 100.0 * (1.0 - float(a))
        if uid not in _ema:
            _ema[uid] = stability
        else:
            _ema[uid] = EMA_ALPHA * stability + (1.0 - EMA_ALPHA) * _ema[uid]

        out[uid] = {
            "stability": round(float(_ema[uid]), 2),
            "anomaly": round(float(a), 4),
        }
    return out


if __name__ == "__main__":
    import simulator

    sim = simulator.Simulator(seed=42, random_events=False)
    s = {}
    for _ in range(10):
        s = score_tick(sim.next_tick())
    print("calm   U-05:", s.get("U-05"))

    sim.trigger_collision("U-05")
    for _ in range(4):
        s = score_tick(sim.next_tick())
    print("hit    U-05:", s.get("U-05"))
