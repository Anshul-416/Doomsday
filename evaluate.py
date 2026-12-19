"""Evaluate anomaly detection and collision-warning lead time.

Run from the repository root:
    python evaluate.py

The Isolation Forest is trained from the team's data.csv. Evaluation then uses
an independent Simulator(seed=123) run with scheduled collision events.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from collision import assess_risk, rebuild_graph, reset_risk_history
from models import reset_scoring_state, score_tick
from simulator import Simulator

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "data"
N_TICKS = 600

# Each event has enough separation for the previous event to finish.
COLLISION_SCHEDULE = {
    50: "U-01",
    160: "U-07",
    270: "U-13",
    380: "U-19",
    490: "U-25",
}
THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80)


def _calculate_metrics(labels, anomaly_scores, threshold):
    predictions = anomaly_scores > threshold
    return {
        "threshold": threshold,
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
    }


def run_evaluation(n_ticks=N_TICKS):
    """Run a fresh synthetic simulation and return metrics and lead-time records."""
    if n_ticks <= max(COLLISION_SCHEDULE):
        raise ValueError("n_ticks must extend beyond the final scheduled collision.")

    simulator = Simulator(seed=123, random_events=False)
    rebuild_graph(simulator.get_positions())
    reset_risk_history()
    reset_scoring_state()

    all_labels = []
    all_anomaly_scores = []
    event_records = {}

    for tick in range(1, n_ticks + 1):
        readings = simulator.next_tick()
        scores = score_tick(readings)
        labels = simulator.get_labels()
        risk_result = assess_risk(scores)

        # Store anomaly-detection outcomes against simulator ground truth.
        for uid in simulator.ids:
            all_labels.append(int(labels[uid]))
            all_anomaly_scores.append(float(scores[uid]["anomaly"]))

        # Record the first Warning/Critical alert for every source-neighbour pair.
        for alert in risk_result["alerts"]:
            if alert["severity"] not in {"Warning", "Critical"}:
                continue
            pair = set(alert["pair"])
            for (source, neighbour), record in event_records.items():
                if source in pair and neighbour in pair:
                    if record["first_warning_tick"] is None:
                        record["first_warning_tick"] = tick

        # Trigger after this tick so neighbours become anomalous three ticks later.
        if tick in COLLISION_SCHEDULE:
            source = COLLISION_SCHEDULE[tick]
            neighbours = simulator.get_neighbors(source)
            simulator.trigger_collision(source)
            for neighbour in neighbours:
                event_records[(source, neighbour)] = {
                    "trigger_tick": tick,
                    "first_warning_tick": None,
                    "first_anomaly_tick": None,
                }

        # Measure the first ground-truth anomalous tick for each affected neighbour.
        for (source, neighbour), record in event_records.items():
            if (
                tick > record["trigger_tick"]
                and record["first_anomaly_tick"] is None
                and labels.get(neighbour, 0) == 1
            ):
                record["first_anomaly_tick"] = tick

    labels_array = pd.Series(all_labels, dtype=int)
    scores_array = pd.Series(all_anomaly_scores, dtype=float)

    threshold_rows = [
        _calculate_metrics(labels_array, scores_array, threshold)
        for threshold in THRESHOLDS
    ]
    default_metrics = next(
        row for row in threshold_rows if row["threshold"] == 0.50
    )

    lead_rows = []
    for (source, neighbour), record in event_records.items():
        warning_tick = record["first_warning_tick"]
        anomaly_tick = record["first_anomaly_tick"]
        lead_time = (
            anomaly_tick - warning_tick
            if warning_tick is not None and anomaly_tick is not None
            else None
        )
        lead_rows.append({
            "source_universe": source,
            "neighbour_universe": neighbour,
            "trigger_tick": record["trigger_tick"],
            "first_warning_tick": warning_tick,
            "first_anomaly_tick": anomaly_tick,
            "lead_time_ticks": lead_time,
        })

    measured_leads = [
        row["lead_time_ticks"]
        for row in lead_rows
        if row["lead_time_ticks"] is not None
    ]
    positive_leads = [value for value in measured_leads if value > 0]

    summary = {
        "ticks": n_ticks,
        "readings": len(labels_array),
        "anomalous_readings": int(labels_array.sum()),
        "anomaly_rate": float(labels_array.mean()),
        "precision_at_0_50": float(default_metrics["precision"]),
        "recall_at_0_50": float(default_metrics["recall"]),
        "f1_at_0_50": float(default_metrics["f1"]),
        "collision_events": len(COLLISION_SCHEDULE),
        "neighbour_events": len(lead_rows),
        "neighbours_with_warning": sum(
            row["first_warning_tick"] is not None for row in lead_rows
        ),
        "neighbours_with_measured_lead": len(measured_leads),
        "average_lead_ticks": (
            sum(measured_leads) / len(measured_leads)
            if measured_leads else None
        ),
        "average_positive_lead_ticks": (
            sum(positive_leads) / len(positive_leads)
            if positive_leads else None
        ),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(threshold_rows).to_csv(
        OUTPUT_DIR / "evaluation_thresholds.csv", index=False
    )
    pd.DataFrame(lead_rows).to_csv(
        OUTPUT_DIR / "evaluation_lead_times.csv", index=False
    )

    return summary, threshold_rows, lead_rows


def _print_table(headers, rows):
    """Print a compact table that can be pasted into the evaluation slides."""
    widths = [
        max(len(str(header)), *(len(str(row[index])) for row in rows))
        for index, header in enumerate(headers)
    ]
    border = "+-" + "-+-".join("-" * width for width in widths) + "-+"

    print(border)
    print("| " + " | ".join(
        str(header).ljust(width)
        for header, width in zip(headers, widths)
    ) + " |")
    print(border)
    for row in rows:
        print("| " + " | ".join(
            str(value).ljust(width)
            for value, width in zip(row, widths)
        ) + " |")
    print(border)


def main():
    summary, threshold_rows, _ = run_evaluation()

    print("\nSTARK PROTOCOL — ANOMALY DETECTION THRESHOLD SWEEP")
    _print_table(
        ["Threshold", "Precision", "Recall", "F1"],
        [
            [
                f"{row['threshold']:.2f}",
                f"{row['precision']:.3f}",
                f"{row['recall']:.3f}",
                f"{row['f1']:.3f}",
            ]
            for row in threshold_rows
        ],
    )

    print("\nCOLLISION WARNING LEAD-TIME SUMMARY")
    _print_table(
        ["Measure", "Result"],
        [
            ["Simulation ticks", summary["ticks"]],
            ["Telemetry readings", summary["readings"]],
            ["Anomalous readings", summary["anomalous_readings"]],
            ["Anomaly rate", f"{summary['anomaly_rate']:.2%}"],
            ["Collisions injected", summary["collision_events"]],
            ["Affected neighbour events", summary["neighbour_events"]],
            ["Neighbours receiving Warning+", summary["neighbours_with_warning"]],
            ["Events with measured lead", summary["neighbours_with_measured_lead"]],
            [
                "Average lead (measured events)",
                (
                    f"{summary['average_lead_ticks']:.2f} ticks"
                    if summary["average_lead_ticks"] is not None else "N/A"
                ),
            ],
            [
                "Average positive lead",
                (
                    f"{summary['average_positive_lead_ticks']:.2f} ticks"
                    if summary["average_positive_lead_ticks"] is not None else "N/A"
                ),
            ],
        ],
    )

    print("\nAt anomaly threshold 0.50:")
    print(
        f"Precision={summary['precision_at_0_50']:.3f}, "
        f"Recall={summary['recall_at_0_50']:.3f}, "
        f"F1={summary['f1_at_0_50']:.3f}"
    )
    print("\nDetailed results saved to:")
    print(f"  {OUTPUT_DIR / 'evaluation_thresholds.csv'}")
    print(f"  {OUTPUT_DIR / 'evaluation_lead_times.csv'}")
    print("\nNote: metrics are for this synthetic simulation, not real-world validation.")


if __name__ == "__main__":
    main()
