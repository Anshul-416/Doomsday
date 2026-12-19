"""FastAPI entry point for the Stark Protocol monitoring prototype."""

import asyncio
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from collision import assess_collision_risks
from features import add_stability_scores
from models import detect_anomalies, train_anomaly_detector
from simulator import UniverseSimulator, generate_baseline_dataframe


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

# Train once on clean synthetic telemetry at application startup.
baseline = generate_baseline_dataframe(n_ticks=80, n_universes=50, seed=123)
anomaly_detector = train_anomaly_detector(baseline)
simulator = UniverseSimulator(n_universes=50, seed=7)

tick_number = 0
alert_history = deque(maxlen=100)
latest_snapshot: dict = {}

app = FastAPI(
    title="Stark Protocol — Multiverse Stability Monitor",
    version="0.1.0",
    description="Synthetic multiverse telemetry, anomaly monitoring, and collision-risk demo.",
)


def advance_simulation() -> dict:
    """Generate one new tick and update all monitoring outputs."""
    global tick_number, latest_snapshot
    tick_number += 1

    readings = pd.DataFrame(simulator.tick())
    scored = add_stability_scores(readings)
    anomaly_flags, anomaly_scores = detect_anomalies(anomaly_detector, scored)
    scored["is_anomaly"] = anomaly_flags
    scored["anomaly_score"] = anomaly_scores

    universe_records = []
    current_alerts = []

    for record in scored.to_dict(orient="records"):
        stability = float(record["stability_score"])
        is_anomaly = bool(record["is_anomaly"])

        if stability < 30:
            status = "Critical"
        elif stability < 65 or is_anomaly:
            status = "Warning"
        elif stability < 80:
            status = "Watch"
        else:
            status = "Stable"

        public_record = {
            key: value
            for key, value in record.items()
            if key != "ground_truth_anomaly"
        }
        public_record["status"] = status
        universe_records.append(public_record)

        if is_anomaly or stability < 65:
            current_alerts.append(
                {
                    "alert_id": f"T{tick_number}-A{len(current_alerts) + 1}",
                    "timestamp": record["timestamp"],
                    "severity": "Critical" if status == "Critical" else "Warning",
                    "category": "Anomaly",
                    "message": (
                        f"{record['universe_id']} shows abnormal telemetry "
                        f"(stability {stability:.1f}/100)."
                    ),
                }
            )

    collision_risks = assess_collision_risks(universe_records)
    for risk in collision_risks:
        if risk["risk_score"] >= 35:
            current_alerts.append(
                {
                    "alert_id": f"T{tick_number}-C{len(current_alerts) + 1}",
                    "timestamp": universe_records[0]["timestamp"],
                    "severity": risk["severity"],
                    "category": "Collision",
                    "message": (
                        f"{risk['universe_a']} and {risk['universe_b']} "
                        f"have an estimated collision risk of {risk['risk_score']:.1f}%."
                    ),
                }
            )

    alert_history.extend(current_alerts)

    stability_values = [item["stability_score"] for item in universe_records]
    latest_snapshot = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tick": tick_number,
        "summary": {
            "universe_count": len(universe_records),
            "average_stability": round(sum(stability_values) / len(stability_values), 2),
            "anomaly_count": sum(1 for item in universe_records if item["is_anomaly"]),
            "unstable_count": sum(1 for item in universe_records if item["status"] != "Stable"),
            "high_risk_pairs": sum(1 for item in collision_risks if item["risk_score"] >= 65),
        },
        "universes": universe_records,
        "collision_risks": collision_risks[:25],
        "alerts": current_alerts[:30],
    }
    return latest_snapshot


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "stark-protocol", "version": app.version}


@app.get("/api/snapshot")
def get_snapshot():
    return latest_snapshot or advance_simulation()


@app.get("/api/universes")
def get_universes():
    return latest_snapshot.get("universes", [])


@app.get("/api/alerts")
def get_alerts():
    return list(alert_history)[-50:]


@app.post("/api/simulate/tick")
def simulate_tick():
    return advance_simulation()


@app.post("/api/simulate/inject/{universe_id}")
def inject_anomaly(universe_id: str):
    try:
        simulator.inject_anomaly(universe_id.upper(), ticks=5)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return {
        "status": "scheduled",
        "universe_id": universe_id.upper(),
        "duration_ticks": 5,
    }


@app.websocket("/ws")
async def live_stream(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            await websocket.send_json(advance_simulation())
            await asyncio.sleep(2)
    except WebSocketDisconnect:
        return


# Seed the dashboard with a first snapshot before the first browser connects.
advance_simulation()
