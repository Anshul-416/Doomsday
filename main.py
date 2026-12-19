"""FastAPI entry point for the Stark Protocol monitoring prototype.

Every tick runs the shared contract in order:
    simulator.next_tick() -> models.score_tick() -> collision.assess_risk()
and the combined snapshot is pushed to every connected dashboard over /ws.

Run with:  uvicorn main:app --reload
Environment (optional):
    STARK_TICK_SECONDS=1.0   seconds between ticks
    STARK_QUIET=1            switch off random background anomalies (cleaner demo)
"""

import asyncio
import os
import traceback
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

import collision
import simulator
from models import score_tick
from sensor_fusion import SensorFusion


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

TICK_SECONDS = float(os.getenv("STARK_TICK_SECONDS", "1.0"))
WARMUP_TICKS = 10            # lets the rolling features fill up before the first browser connects
ANOMALY_THRESHOLD = 0.5      # anomaly score above this counts as "anomalous"
MAX_COLLISION_ALERTS = 10    # collision alerts per tick that go into the feed
MAX_ANOMALY_ALERTS = 10      # anomaly alerts per tick that go into the feed

# The live simulator is the same object collision.py builds its graph from.
sim = simulator._sim
fusion = SensorFusion(
    auto_faults=os.getenv("STARK_AUTO_CORRUPTION", "1") == "1"
)
if os.getenv("STARK_QUIET") == "1":
    sim.random_events = False

# Positions and links never change, so build them once.
POSITIONS = sim.get_positions()
EDGES = [[a, b, data["proximity"]] for a, b, data in collision.G.edges(data=True)]

alert_history = deque(maxlen=100)
latest_snapshot: dict = {}
clients = set()              # connected dashboards


def status_from(stability: float, is_anomaly: bool) -> str:
    if stability < 30:
        return "Critical"
    if stability < 65 or is_anomaly:
        return "Warning"
    if stability < 80:
        return "Watch"
    return "Stable"


def advance_simulation() -> dict:
    """Run one tick through the whole pipeline and build the dashboard snapshot."""
    global latest_snapshot

    raw_readings = sim.next_tick()
    readings, feed_diagnostics = fusion.fuse(raw_readings)
    scores = score_tick(readings)
    risk_assessment = collision.assess_risk(scores)
    risk_alerts = risk_assessment["alerts"]
    pairwise_risks = risk_assessment.get("pairwise", [])
    tick = sim.t
    timestamp = datetime.now(timezone.utc).isoformat()

    # one record per universe (field names match what the dashboard reads)
    universe_records = []
    for reading in readings:
        uid = reading["universe_id"]
        stability = scores[uid]["stability"]
        anomaly = scores[uid]["anomaly"]
        is_anomaly = anomaly > ANOMALY_THRESHOLD
        record = dict(reading)
        record.update({
            "timestamp": timestamp,
            "stability_score": stability,
            "anomaly_score": anomaly,
            "is_anomaly": is_anomaly,
            "status": status_from(stability, is_anomaly),
            "position_x": POSITIONS[uid][0],
            "position_y": POSITIONS[uid][1],
            "data_quality": feed_diagnostics[uid]["data_quality"],
            "trusted_sources": feed_diagnostics[uid]["trusted_sources"],
            "unreliable_sources": feed_diagnostics[uid]["unreliable_sources"],
            "max_source_deviation": feed_diagnostics[uid]["max_source_deviation"],
        })
        universe_records.append(record)

    # collision risks per pair (risk_score is 0-100 for the dashboard)
    collision_risks = [
        {
            "universe_a": alert["pair"][0],
            "universe_b": alert["pair"][1],
            "risk_score": round(alert["risk"] * 100, 1),
            "severity": alert["severity"],
        }
        for alert in risk_alerts
    ]

    # alert feed: collision alerts first (most important), then single-universe anomalies
    current_alerts = []
    for number, alert in enumerate(risk_alerts[:MAX_COLLISION_ALERTS], start=1):
        current_alerts.append({
            "alert_id": f"T{tick}-C{number}",
            "timestamp": timestamp,
            "severity": alert["severity"],
            "category": "Collision",
            "message": collision.jarvis_message(alert),
        })

    anomalous = sorted(
        (r for r in universe_records if r["is_anomaly"]),
        key=lambda r: r["anomaly_score"],
        reverse=True,
    )
    for number, record in enumerate(anomalous[:MAX_ANOMALY_ALERTS], start=1):
        current_alerts.append({
            "alert_id": f"T{tick}-A{number}",
            "timestamp": timestamp,
            "severity": "Critical" if record["status"] == "Critical" else "Warning",
            "category": "Anomaly",
            "message": (
                f"{record['universe_id']} shows abnormal telemetry "
                f"(stability {record['stability_score']:.1f}/100)."
            ),
        })

    unreliable_records = [
        record for record in universe_records if record["unreliable_sources"]
    ]
    for number, record in enumerate(unreliable_records[:MAX_ANOMALY_ALERTS], start=1):
        sources = ", ".join(record["unreliable_sources"])
        current_alerts.append({
            "alert_id": f"T{tick}-Q{number}",
            "timestamp": timestamp,
            "severity": "Warning",
            "category": "Telemetry Integrity",
            "message": (
                f"{record['universe_id']}: {sources} disagrees with the other feeds. "
                f"Median fusion retained the majority reading "
                f"({record['data_quality']:.1f}% source agreement)."
            ),
        })

    unreliable_readings = [
        {
            "universe_id": record["universe_id"],
            "unreliable_sources": record["unreliable_sources"],
            "data_quality": record["data_quality"],
            "max_source_deviation": record["max_source_deviation"],
            "origin": feed_diagnostics[record["universe_id"]]["fault_origin"] or "detected",
            "end_tick": feed_diagnostics[record["universe_id"]]["fault_end_tick"],
        }
        for record in unreliable_records
    ]

    alert_history.extend(a for a in current_alerts if a["severity"] in ("Warning", "Critical"))

    # J.A.R.V.I.S. briefing: the most urgent collision alert, or a calm status line
    if risk_alerts:
        briefing = collision.jarvis_message(risk_alerts[0])
        briefing_severity = risk_alerts[0]["severity"]
    elif anomalous:
        briefing = (f"Sir, {len(anomalous)} universe(s) show abnormal fused telemetry. "
                    f"No collision risk detected at this time.")
        briefing_severity = "Watch"
    elif unreliable_records:
        briefing = (
            f"Sir, conflicting telemetry detected in {len(unreliable_records)} universe(s). "
            "Outlier feeds have been rejected using median fusion; review the integrity alerts."
        )
        briefing_severity = "Warning"
    else:
        briefing = f"Sir, all {len(universe_records)} universes are within stable parameters."
        briefing_severity = "Normal"

    stability_values = [r["stability_score"] for r in universe_records]
    latest_snapshot = {
        "timestamp": timestamp,
        "tick": tick,
        "summary": {
            "universe_count": len(universe_records),
            "average_stability": round(sum(stability_values) / len(stability_values), 2),
            "anomaly_count": len(anomalous),
            "unstable_count": sum(1 for r in universe_records if r["status"] != "Stable"),
            "high_risk_pairs": sum(1 for r in collision_risks if r["severity"] == "Critical"),
            "average_data_quality": round(
                sum(r["data_quality"] for r in universe_records) / len(universe_records), 1
            ),
            "unreliable_universes": len(unreliable_records),
        },
        "universes": universe_records,
        "edges": EDGES,
        "collision_risks": collision_risks[:25],
        "pairwise_risks": [
            {"universe_a": item["pair"][0], "universe_b": item["pair"][1],
             "risk_score": round(item["risk"] * 100, 1), "severity": item["severity"]}
            for item in pairwise_risks
        ],
        "alerts": current_alerts,
        "unreliable_readings": unreliable_readings,
        "briefing": briefing,
        "briefing_severity": briefing_severity,
    }
    return latest_snapshot


async def broadcast(snapshot: dict) -> None:
    for websocket in list(clients):
        try:
            await websocket.send_json(snapshot)
        except Exception:
            clients.discard(websocket)


async def tick_loop() -> None:
    """One background loop advances the simulation for everybody."""
    while True:
        try:
            await broadcast(advance_simulation())
        except Exception:
            traceback.print_exc()   # keep the stream alive even if one tick fails
        await asyncio.sleep(TICK_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    for _ in range(WARMUP_TICKS):
        advance_simulation()
    task = asyncio.create_task(tick_loop())
    yield
    task.cancel()


app = FastAPI(
    title="Stark Protocol — Multiverse Stability Monitor",
    version="0.2.0",
    description="Simulated multiverse telemetry, anomaly detection, collision risk and prevention demo.",
    lifespan=lifespan,
)


def _check_universe(universe_id: str) -> str:
    uid = universe_id.upper()
    if uid not in sim.pos:
        raise HTTPException(status_code=404, detail=f"Unknown universe: {universe_id}")
    return uid


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "stark-protocol", "version": app.version, "tick": sim.t}


@app.get("/api/snapshot")
def get_snapshot():
    return latest_snapshot


@app.get("/api/universes")
def get_universes():
    return latest_snapshot.get("universes", [])


@app.get("/api/alerts")
def get_alerts():
    return list(alert_history)[-50:]


# The endpoints below change the simulation, so they are `async def`: that runs them
# on the same thread as the tick loop and they can never interrupt a tick halfway.
@app.post("/api/simulate/tick")
async def simulate_tick():
    return advance_simulation()


@app.post("/api/simulate/inject/{universe_id}")
async def inject_anomaly(universe_id: str):
    uid = _check_universe(universe_id)
    sim.inject(uid, "spike", magnitude=6.0, duration=5)
    return {"status": "scheduled", "universe_id": uid, "duration_ticks": 5}


@app.post("/api/simulate/collision/{universe_id}")
async def trigger_collision(universe_id: str):
    uid = _check_universe(universe_id)
    sim.trigger_collision(uid)
    return {
        "status": "collision triggered",
        "universe_id": uid,
        "neighbours": sim.get_neighbors(uid),
        "spread_in_ticks": 3,
    }


@app.post("/api/simulate/corrupt/{universe_id}")
async def corrupt_feed(universe_id: str):
    uid = _check_universe(universe_id)
    fault = fusion.inject_conflict(uid, current_tick=sim.t, duration=None)
    return {
        "status": "conflicting feed injected",
        "universe_id": uid,
        "source": fault["source"],
        "repair_required": True,
    }


@app.post("/api/simulate/repair/{universe_id}")
async def repair_feed(universe_id: str):
    uid = _check_universe(universe_id)
    fault = fusion.clear_conflict(uid)
    if fault is None:
        return {"status": "no active feed fault", "universe_id": uid}
    return {
        "status": "feed repaired",
        "universe_id": uid,
        "source": fault["source"],
        "origin": fault["origin"],
    }


@app.post("/api/stabilize/{universe_id}")
async def stabilize(universe_id: str):
    uid = _check_universe(universe_id)
    collision.apply_stabilizer(uid)
    fusion.clear_conflict(uid)
    return {"status": "stabilizer applied", "universe_id": uid}


@app.websocket("/ws")
async def live_stream(websocket: WebSocket):
    await websocket.accept()
    clients.add(websocket)
    try:
        if latest_snapshot:
            await websocket.send_json(latest_snapshot)
        while True:
            await websocket.receive_text()   # only waits, so a disconnect is noticed
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(websocket)