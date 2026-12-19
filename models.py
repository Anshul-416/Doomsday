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
EMA_ALPHA = 0.5   # smoothing of the stability score (higher = reacts faster, flickers more)


def train(save=True):
    if not os.path.exists(DATA_PATH):
        from simulator import generate_csv
        generate_csv(DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    center, scale = robust_center_scale(df)
    X, labels = build_training_matrix(df, center, scale)

    forest = IsolationForest(n_estimators=200, random_state=0, n_jobs=-1)
    forest.fit(X)                      # unsupervised: labels are NOT used for fitting
    raw = -forest.score_samples(X)     # higher = more anomalous

    # Calibrate raw -> 0..1 so that 0.5 is a sensible alert line:
    # 0 = typical healthy score, 1 = typical anomalous score (labels used only here)
    lo = float(np.percentile(raw[labels == 0], 90))
    hi = float(np.percentile(raw[labels == 1], 50)) if labels.sum() else float(np.percentile(raw, 99.5))
    bundle = {"forest": forest, "center": center, "scale": scale, "lo": lo, "hi": hi}
    if save:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(bundle, MODEL_PATH)
    return bundle


_bundle = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else train()
_builder = FeatureBuilder(_bundle["center"], _bundle["scale"])
_ema = {}   # universe_id -> smoothed stability


def score_tick(readings):
    """readings: list of dicts from simulator.next_tick()
    returns {"U-01": {"stability": 0-100, "anomaly": 0-1}, ...}"""
    X = np.array([_builder.update(r) for r in readings])
    raw = -_bundle["forest"].score_samples(X)
    anomaly = np.clip((raw - _bundle["lo"]) / (_bundle["hi"] - _bundle["lo"]), 0, 1)

    out = {}
    for r, a in zip(readings, anomaly):
        uid = r["universe_id"]
        stability = 100 * (1 - float(a))
        _ema[uid] = stability if uid not in _ema else EMA_ALPHA * stability + (1 - EMA_ALPHA) * _ema[uid]
        out[uid] = {"stability": round(_ema[uid], 2), "anomaly": round(float(a), 4)}
    return out


if __name__ == "__main__":
    import simulator
    sim = simulator.Simulator(seed=42, random_events=False)
    for _ in range(10):
        s = score_tick(sim.next_tick())
    print("calm   U-05:", s["U-05"])
    sim.trigger_collision("U-05")
    for _ in range(4):
        s = score_tick(sim.next_tick())
    print("hit    U-05:", s["U-05"])
