"""NetworkX proximity graph, collision-risk alerts, and stabilization helpers.

This module preserves the shared team contract:
    assess_risk(scores) -> {"alerts": [{"pair", "risk", "severity"}]}
    apply_stabilizer(uid) -> None

It also exposes get_neighbors(), jarvis_message(), and what_if_stabilize().
"""

import math
import networkx as nx

from schemas import NEIGHBOR_RADIUS, N_UNIVERSES
from simulator import _sim

# Tune these constants without changing the API.
WATCH_T = 0.25
WARNING_T = 0.50
CRITICAL_T = 0.75

W_STABILITY = 0.70
W_ANOMALY = 0.30
EARLY_WARNING_BOOST = 1.50

STABILIZER_STRENGTH = 0.85
STABILIZER_DECAY = 0.97


def _build_graph(positions):
    """Create an undirected proximity graph from simulator coordinates."""
    graph = nx.Graph()
    for uid, point in positions.items():
        graph.add_node(uid, pos=tuple(point))

    ids = list(positions)
    for index, uid_a in enumerate(ids):
        for uid_b in ids[index + 1:]:
            distance = math.dist(positions[uid_a], positions[uid_b])
            if distance < NEIGHBOR_RADIUS:
                closeness = max(0.0, 1.0 - distance / NEIGHBOR_RADIUS)
                graph.add_edge(
                    uid_a,
                    uid_b,
                    distance=distance,
                    proximity=closeness,
                    weight=closeness,
                )
    return graph


# This graph uses the same positions as the live simulator.
GRAPH = _build_graph(_sim.get_positions())
_PREVIOUS_ANOMALY = {uid: 0.0 for uid in GRAPH.nodes}
_stabilized = {}


def rebuild_graph(positions=None):
    """Refresh the graph for an isolated simulator used in evaluation."""
    if positions is None:
        positions = _sim.get_positions()

    replacement = _build_graph(positions)

    # Mutate in place so modules that imported GRAPH keep the same reference.
    GRAPH.clear()
    GRAPH.add_nodes_from(replacement.nodes(data=True))
    GRAPH.add_edges_from(replacement.edges(data=True))

    _PREVIOUS_ANOMALY.clear()
    _PREVIOUS_ANOMALY.update({uid: 0.0 for uid in GRAPH.nodes})
    _stabilized.clear()
    return GRAPH


def reset_risk_history():
    """Clear rising-anomaly and stabilizer history before a new run."""
    for uid in _PREVIOUS_ANOMALY:
        _PREVIOUS_ANOMALY[uid] = 0.0
    _stabilized.clear()


def _instability(uid, scores):
    """Combine inverse stability and anomaly score into a 0–1 instability."""
    reading = scores[uid]
    stability = float(reading.get("stability", 100.0))
    anomaly = float(reading.get("anomaly", 0.0))

    base = (
        W_STABILITY * (100.0 - stability) / 100.0
        + W_ANOMALY * anomaly
    )
    base = min(max(base, 0.0), 1.0)

    boost = _stabilized.get(uid, 0.0)
    return base * (1.0 - STABILIZER_STRENGTH * boost)


def _tier(risk):
    if risk >= CRITICAL_T:
        return "Critical"
    if risk >= WARNING_T:
        return "Warning"
    if risk >= WATCH_T:
        return "Watch"
    return "Normal"


def _pair_risks(scores, update_history=False):
    """Calculate continuous risk for every connected pair, including sub-threshold risk."""
    anomaly_now = {
        uid: float(scores.get(uid, {}).get("anomaly", 0.0))
        for uid in GRAPH.nodes
    }
    instability = {
        uid: _instability(uid, scores)
        for uid in GRAPH.nodes
        if uid in scores
    }

    rows = []
    for uid_a, uid_b, edge in GRAPH.edges(data=True):
        if uid_a not in instability or uid_b not in instability:
            continue

        a = instability[uid_a]
        b = instability[uid_b]
        closeness = float(edge["proximity"])

        # Pair risk is high when both nearby universes are unstable.
        base_risk = closeness * a * b

        # A rapidly rising anomaly in either universe is an early-warning signal.
        rise_a = max(0.0, anomaly_now[uid_a] - _PREVIOUS_ANOMALY.get(uid_a, 0.0))
        rise_b = max(0.0, anomaly_now[uid_b] - _PREVIOUS_ANOMALY.get(uid_b, 0.0))
        early_warning = EARLY_WARNING_BOOST * closeness * max(
            rise_a * math.sqrt(a),
            rise_b * math.sqrt(b),
        )

        risk = min(1.0, max(0.0, base_risk + early_warning))
        rows.append({
            "pair": [uid_a, uid_b],
            "risk": risk,
            "severity": _tier(risk),
        })

    if update_history:
        _PREVIOUS_ANOMALY.update(anomaly_now)

    rows.sort(key=lambda item: item["risk"], reverse=True)
    return rows


def assess_risk(scores):
    """Return Watch, Warning, and Critical alerts sorted by descending risk."""
    rows = _pair_risks(scores, update_history=True)
    alerts = [
        {
            "pair": row["pair"],
            "risk": round(row["risk"], 3),
            "severity": row["severity"],
        }
        for row in rows
        if row["severity"] != "Normal"
    ]

    # Stabilizer influence fades over time.
    for uid in list(_stabilized):
        _stabilized[uid] *= STABILIZER_DECAY
        if _stabilized[uid] < 0.05:
            del _stabilized[uid]

    return {"alerts": alerts}


def what_if_stabilize(uid, scores):
    """Compare the maximum connected-pair risk before/after stabilizing uid."""
    if uid not in GRAPH:
        raise ValueError(f"Unknown universe: {uid}")
    if uid not in scores:
        raise ValueError(f"Scores do not contain universe: {uid}")

    before_rows = _pair_risks(scores, update_history=False)
    before = max(
        (row["risk"] for row in before_rows if uid in row["pair"]),
        default=0.0,
    )

    adjusted = {key: dict(value) for key, value in scores.items()}
    adjusted[uid]["stability"] = 100.0
    adjusted[uid]["anomaly"] = 0.0

    after_rows = _pair_risks(adjusted, update_history=False)
    after = max(
        (row["risk"] for row in after_rows if uid in row["pair"]),
        default=0.0,
    )

    return {
        "universe_id": uid,
        "risk_before": round(before, 6),
        "risk_after": round(after, 6),
    }


def apply_stabilizer(uid):
    """Cancel active simulator events and apply a short-lived stabilizer boost."""
    if uid not in GRAPH:
        raise ValueError(f"Unknown universe: {uid}")

    _sim.stabilize(uid)
    _stabilized[uid] = 1.0
    for neighbour in GRAPH.neighbors(uid):
        _stabilized[neighbour] = max(_stabilized.get(neighbour, 0.0), 0.5)


def get_neighbors():
    """Return the graph adjacency list for the dashboard."""
    return {
        uid: sorted(GRAPH.neighbors(uid))
        for uid in GRAPH.nodes
    }


def jarvis_message(alert):
    """Return a concise J.A.R.V.I.S.-style message for an alert."""
    uid_a, uid_b = alert["pair"]
    percent = int(round(float(alert["risk"]) * 100))
    severity = alert["severity"]

    if severity == "Critical":
        return (
            f"Sir, CRITICAL: universes {uid_a} and {uid_b} are on a collision "
            f"course ({percent}% estimated risk). Recommend immediate stabilisation."
        )
    if severity == "Warning":
        return (
            f"Sir, warning: instability between {uid_a} and {uid_b} is rising "
            f"({percent}% estimated risk). Preparing countermeasures."
        )
    return (
        f"Sir, watch advisory: minor drift detected between {uid_a} and {uid_b} "
        f"({percent}% estimated risk)."
    )
