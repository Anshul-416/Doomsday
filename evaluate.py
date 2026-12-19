"""Evaluate anomaly detection against labelled synthetic test anomalies."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from features import add_stability_scores
from models import detect_anomalies, train_anomaly_detector
from simulator import UniverseSimulator, generate_baseline_dataframe


def main() -> None:
    baseline = generate_baseline_dataframe(n_ticks=80, n_universes=50, seed=123)
    detector = train_anomaly_detector(baseline)

    test_simulator = UniverseSimulator(n_universes=50, seed=2026)
    test_rows = []
    for _ in range(40):
        test_rows.extend(
            test_simulator.tick(inject_anomalies=True, anomaly_probability=0.04)
        )

    test_data = add_stability_scores(pd.DataFrame(test_rows))
    flags, scores = detect_anomalies(detector, test_data)
    test_data["predicted_anomaly"] = flags
    test_data["anomaly_score"] = scores

    # The synthetic event label is used only for evaluation, never as a model feature.
    truth = test_data["ground_truth_anomaly"].astype(bool)
    predictions = test_data["predicted_anomaly"].astype(bool)

    print(f"Test readings: {len(test_data)}")
    print(f"Injected anomalies: {int(truth.sum())}")
    print(f"Predicted anomalies: {int(predictions.sum())}")
    print(f"Precision: {precision_score(truth, predictions, zero_division=0):.3f}")
    print(f"Recall:    {recall_score(truth, predictions, zero_division=0):.3f}")
    print(f"F1 score:  {f1_score(truth, predictions, zero_division=0):.3f}")

    output_path = Path(__file__).resolve().parent / "data" / "generated_data.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    test_data.to_csv(output_path, index=False)
    print(f"Dataset saved to: {output_path}")


if __name__ == "__main__":
    main()
