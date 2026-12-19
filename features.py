"""Interpretable stability features shared by the API and evaluation script."""

import pandas as pd


FEATURE_COLUMNS = [
    "energy",
    "flux",
    "curvature",
    "entropy",
    "boundary_thickness",
]

# Expected nominal values and tolerances are assumptions for this synthetic demo.
NOMINAL_VALUES = {
    "energy": 5.0,
    "flux": 1.0,
    "curvature": 1.0,
    "entropy": 3.0,
    "boundary_thickness": 0.8,
}

TOLERANCES = {
    "energy": 3.0,
    "flux": 3.0,
    "curvature": 1.8,
    "entropy": 3.0,
    "boundary_thickness": 0.8,
}

WEIGHTS = {
    "energy": 0.10,
    "flux": 0.25,
    "curvature": 0.20,
    "entropy": 0.25,
    "boundary_thickness": 0.20,
}


def calculate_stability_scores(readings: pd.DataFrame) -> pd.Series:
    """Return a 0–100 score; larger deviations from nominal reduce stability."""
    if readings.empty:
        return pd.Series(dtype=float, index=readings.index)

    weighted_deviation = 0.0
    for column in FEATURE_COLUMNS:
        deviation = (
            (readings[column] - NOMINAL_VALUES[column]).abs()
            / TOLERANCES[column]
        ).clip(upper=1.0)
        weighted_deviation = weighted_deviation + WEIGHTS[column] * deviation

    return ((1.0 - weighted_deviation) * 100.0).clip(0, 100).round(2)


def add_stability_scores(readings: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the readings with a stability_score column."""
    result = readings.copy()
    result["stability_score"] = calculate_stability_scores(result)
    return result
