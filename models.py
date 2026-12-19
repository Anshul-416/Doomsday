"""Isolation Forest anomaly detection with the shared live scoring contract."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import (
    FEATURE_COLUMNS,
    RollingFeatureBuilder,
    build_batch_features,
    healthy_training_mask,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data.csv"
MODEL_PATH = ROOT / "models" / "isolation_forest.joblib"
WINDOW = 5
EMA_ALPHA = 0.35
CALIBRATION_SCALE_FLOOR = 0.015


def _ensure_training_data(path: Path) -> None:
    """Require the team's labelled CSV; do not silently substitute another dataset."""
    if not path.exists():
        raise FileNotFoundError(
            f"Required training dataset not found: {path}. "
            "Download the team's data.csv and place it in the repository root."
        )


def train_model(data_path: Path = DATA_PATH, model_path: Path = MODEL_PATH) -> dict:
    """Train on healthy engineered rows and save the detector plus its calibration."""
    _ensure_training_data(data_path)
    data = pd.read_csv(data_path)

    if "label" not in data.columns:
        raise ValueError("data.csv must contain a 'label' column (0=normal, 1=anomaly).")

    feature_frame, baselines = build_batch_features(data, window=WINDOW)
    clean_mask = healthy_training_mask(data, window=WINDOW)
    healthy_features = feature_frame.loc[clean_mask, FEATURE_COLUMNS]

    if len(healthy_features) < 100:
        raise ValueError("At least 100 uncontaminated healthy rows are required.")

    detector = make_pipeline(
        StandardScaler(),
        IsolationForest(
            n_estimators=160,
            contamination=0.02,
            random_state=42,
            n_jobs=-1,
        ),
    )
    detector.fit(healthy_features)

    # The Isolation Forest learns from healthy rows only. Labels are used only
    # to calibrate its continuous score to the simulator's known synthetic events.
    all_decisions = detector.decision_function(feature_frame[FEATURE_COLUMNS])
    labels = data["label"].astype(int).to_numpy()
    precision, recall, thresholds = precision_recall_curve(labels, -all_decisions)
    f1_values = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-9
    )

    if len(thresholds):
        # Prefer a more precise threshold when its F1 is within 0.005 of the best.
        near_best = np.flatnonzero(f1_values >= float(np.max(f1_values)) - 0.005)
        best_index = int(near_best[np.argmax(precision[near_best])])
        decision_threshold = -float(thresholds[best_index])
    else:
        decision_threshold = 0.0

    # The sigmoid is centred on this threshold: anomaly > 0.5 means anomalous.
    distance = np.abs(all_decisions - decision_threshold)
    scale = max(
        float(np.percentile(distance, 50)) * 0.4,
        CALIBRATION_SCALE_FLOOR,
    )

    artifact = {
        "artifact_version": 2,
        "detector": detector,
        "baselines": baselines,
        "feature_columns": FEATURE_COLUMNS,
        "window": WINDOW,
        "decision_threshold": decision_threshold,
        "anomaly_scale": scale,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    return artifact


def _load_or_train() -> dict:
    if MODEL_PATH.exists():
        try:
            artifact = joblib.load(MODEL_PATH)
            required_keys = {
                "artifact_version",
                "detector",
                "baselines",
                "feature_columns",
                "window",
                "decision_threshold",
                "anomaly_scale",
            }
            if (
                required_keys.issubset(artifact)
                and artifact.get("feature_columns") == FEATURE_COLUMNS
            ):
                return artifact
        except (OSError, ValueError, KeyError, EOFError):
            pass

    return train_model()


# Load the trained model at import time; train automatically if no compatible model exists.
_ARTIFACT = _load_or_train()
_DETECTOR = _ARTIFACT["detector"]
_LIVE_FEATURES = RollingFeatureBuilder(
    _ARTIFACT["baselines"],
    window=_ARTIFACT["window"],
)
_ANOMALY_SCALE = float(_ARTIFACT["anomaly_scale"])
_DECISION_THRESHOLD = float(_ARTIFACT["decision_threshold"])
_PREVIOUS_STABILITY = {}


def reset_scoring_state() -> None:
    """Clear rolling history and EMA state before a fresh evaluation or demo."""
    _LIVE_FEATURES.reset()
    _PREVIOUS_STABILITY.clear()


def score_tick(readings: list[dict]) -> dict:
    """Return {uid: {stability: 0-100, anomaly: 0-1}} for one live tick."""
    if not readings:
        return {}

    feature_frame = _LIVE_FEATURES.transform_tick(readings)
    decisions = _DETECTOR.decision_function(feature_frame[FEATURE_COLUMNS])
    centred_scores = (_DECISION_THRESHOLD - decisions) / _ANOMALY_SCALE
    anomaly_values = 1.0 / (
        1.0 + np.exp(-np.clip(centred_scores, -60, 60))
    )

    scores = {}
    for reading, anomaly in zip(readings, anomaly_values):
        uid = str(reading["universe_id"])
        raw_stability = 100.0 * (1.0 - float(anomaly))
        previous = _PREVIOUS_STABILITY.get(uid, raw_stability)
        stability = EMA_ALPHA * raw_stability + (1.0 - EMA_ALPHA) * previous
        _PREVIOUS_STABILITY[uid] = stability

        scores[uid] = {
            "stability": round(float(np.clip(stability, 0, 100)), 2),
            "anomaly": round(float(anomaly), 3),
        }

    return scores
