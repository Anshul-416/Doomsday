"""Incremental rolling telemetry features for each universe."""

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from schemas import FEATURES

WINDOW = 5
EPSILON = 1e-6

# Five signals x rolling mean, rolling standard deviation, z-score, and 1-step difference.
FEATURE_COLUMNS = [
    name
    for feature in FEATURES
    for name in (
        f"rolling_mean_{feature}",
        f"rolling_std_{feature}",
        f"z_{feature}",
        f"diff_{feature}",
    )
]


def healthy_training_mask(data: pd.DataFrame, window: int = WINDOW) -> pd.Series:
    """Select normal rows that are not contaminated by a recent anomaly window."""
    required = {"universe_id", "t", "label"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    ordered = data.sort_values(["universe_id", "t"], kind="stable")
    previous_anomalies = ordered.groupby("universe_id")["label"].transform(
        lambda values: values.shift(1).rolling(window - 1, min_periods=1).max().fillna(0)
    )
    clean = (ordered["label"].astype(int) == 0) & (previous_anomalies.astype(int) == 0)
    return pd.Series(clean.to_numpy(), index=ordered.index).reindex(data.index).astype(bool)


def fit_healthy_baselines(data: pd.DataFrame, window: int = WINDOW) -> dict:
    """Calculate per-universe healthy means and standard deviations."""
    missing = {"universe_id", "t", "label", *FEATURES} - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    healthy = data.loc[healthy_training_mask(data, window=window)]
    if healthy.empty:
        raise ValueError("No uncontaminated healthy rows (label=0) found in the dataset.")

    global_stats = {}
    for feature in FEATURES:
        values = healthy[feature].astype(float)
        global_stats[feature] = (
            float(values.mean()),
            max(float(values.std(ddof=0)), EPSILON),
        )

    baselines = {}
    for uid, group in healthy.groupby("universe_id"):
        baselines[str(uid)] = {}
        for feature in FEATURES:
            values = group[feature].astype(float)
            mean = float(values.mean()) if len(values) else global_stats[feature][0]
            std = float(values.std(ddof=0)) if len(values) else global_stats[feature][1]
            baselines[str(uid)][feature] = (mean, max(std, EPSILON))

    baselines["__global__"] = global_stats
    return baselines


class RollingFeatureBuilder:
    """Maintain recent readings per universe and engineer features incrementally."""

    def __init__(self, baselines: dict, window: int = WINDOW):
        if window < 2:
            raise ValueError("window must be at least 2")
        self.baselines = baselines
        self.window = window
        # The current reading is added to the previous window-1 readings.
        self.history = defaultdict(lambda: deque(maxlen=window - 1))
        self.last_values = {}

    def reset(self):
        self.history.clear()
        self.last_values.clear()

    def _baseline_for(self, uid, feature):
        per_universe = self.baselines.get(uid, {})
        if feature in per_universe:
            return per_universe[feature]
        return self.baselines["__global__"][feature]

    def add_reading(self, reading: dict) -> dict:
        """Update one universe's history and return its engineered feature row."""
        uid = str(reading["universe_id"])
        history = self.history[uid]
        result = {}

        for feature in FEATURES:
            value = float(reading[feature])
            previous_values = [float(item[feature]) for item in history]
            current_window = previous_values + [value]
            rolling_mean = float(np.mean(current_window))
            rolling_std = float(np.std(current_window, ddof=0))
            baseline_mean, baseline_std = self._baseline_for(uid, feature)
            previous_value = self.last_values.get(uid, {}).get(feature, value)

            result[f"rolling_mean_{feature}"] = rolling_mean
            result[f"rolling_std_{feature}"] = rolling_std
            result[f"z_{feature}"] = (value - baseline_mean) / max(baseline_std, EPSILON)
            result[f"diff_{feature}"] = value - previous_value

        history.append({feature: float(reading[feature]) for feature in FEATURES})
        self.last_values[uid] = {feature: float(reading[feature]) for feature in FEATURES}
        return result

    def transform_tick(self, readings: list[dict]) -> pd.DataFrame:
        """Process all universe readings for one tick, preserving input order."""
        rows = [self.add_reading(reading) for reading in readings]
        return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def build_batch_features(data: pd.DataFrame, window: int = WINDOW):
    """Build the same rolling features in chronological order for CSV training."""
    required = {"universe_id", "t", "label", *FEATURES}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    baselines = fit_healthy_baselines(data, window=window)
    builder = RollingFeatureBuilder(baselines, window=window)
    ordered = data.sort_values(["t", "universe_id"], kind="stable")
    engineered_rows = []

    for _, tick_group in ordered.groupby("t", sort=True):
        readings = tick_group.to_dict(orient="records")
        engineered_rows.extend(
            builder.transform_tick(readings).to_dict(orient="records")
        )

    engineered = pd.DataFrame(
        engineered_rows,
        index=ordered.index,
        columns=FEATURE_COLUMNS,
    )
    return engineered.reindex(data.index), baselines
