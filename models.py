"""Baseline unsupervised anomaly detector."""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_COLUMNS


def train_anomaly_detector(baseline: pd.DataFrame):
    """Fit an Isolation Forest using only clean synthetic baseline readings."""
    missing = set(FEATURE_COLUMNS) - set(baseline.columns)
    if missing:
        raise ValueError(f"Baseline is missing columns: {sorted(missing)}")
    if len(baseline) < 100:
        raise ValueError("At least 100 baseline readings are required.")

    detector = make_pipeline(
        StandardScaler(),
        IsolationForest(
            n_estimators=120,
            contamination=0.025,
            random_state=42,
        ),
    )
    detector.fit(baseline[FEATURE_COLUMNS])
    return detector


def detect_anomalies(detector, readings: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return anomaly flags and soft scores between 0 and 1."""
    if readings.empty:
        return np.array([], dtype=bool), np.array([], dtype=float)

    features = readings[FEATURE_COLUMNS]
    predictions = detector.predict(features)
    decision_values = detector.decision_function(features)

    # The score is a display aid, not a calibrated probability.
    anomaly_scores = 1.0 / (1.0 + np.exp(np.clip(12.0 * decision_values, -60, 60)))
    return predictions == -1, np.round(anomaly_scores, 3)
