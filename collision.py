"""NetworkX proximity graph and pairwise multiverse collision-risk scoring."""

import networkx as nx

from schemas import NEIGHBOR_RADIUS
from simulator import _sim

# Risk tiers from the team contract. Keep these constants easy to tune.
WATCH_THRESHOLD = 0.25
WARNING_THRESHOLD = 0.50
CRITICAL_THRESHOLD = 0.75
EARLY_WARNING_BOOST = 0.25

# Universe positions are fixed for a simulation run, so build the graph once.
def _build_proximity_graph():
    graph = nx.Graph()
    positions = _sim.get_positions()

    for uid, position in positions.items():
        graph.add_node(uid, position=tuple(position))

    universe_ids = list(positions)
    for index, uid_a in enumerate(universe_ids):
        for uid_b in universe_ids[index + 1:]:
            distance = nx.utils.misc.euclidean(
                positions[uid_a], positions[uid_b]
            )
            if distance < NEIGHBOR_RADIUS:
                closeness = max(0.0, 1.0 - distance / NEIGHBOR_RADIUS)
                graph.add_edge(
                    uid_a,
                    uid_b,
                    distance=float(distance),
                    weight=float(closeness),
                )

    return graph


GRAPH = _build_proximity_graph()
_PREVIOUS_ANOMALY = {uid: 0.0 for uid in GRAPH.nodes}


def reset_risk_history():
    """Reset anomaly-trend memory before a new evaluation or demo."""
    for uid in _PREVIOUS_ANOMALY:
        _PREVIOUS_ANOMALY[uid] = 0.0


def _severity_for(risk):
    if risk >= CRITICAL_THRESHOLD:
        return "Critical"
    if risk >= WARNING_THRESHOLD:
        return "Warning"
    if risk >= WATCH_THRESHOLD:
        return "Watch"
    return "Normal"


def _calculate_alerts(scores, update_history):
    """Calculate graph-edge risk; optionally remember this tick's anomaly scores."""
    alerts = []
    current_anomalies = {}

    for uid in GRAPH.nodes:
        current_anomalies[uid] = float(
            scores.get(uid, {}).get("anomaly", 0.0)
        )

    for uid_a, uid_b, edge in GRAPH.edges(data=True):
        if uid_a not in scores or uid_b not in scores:
            continue

        stability_a = float(scores[uid_a].get("stability", 100.0))
        stability_b = float(scores[uid_b].get("stability", 100.0))
        anomaly_a = current_anomalies[uid_a]
        anomaly_b = current_anomalies[uid_b]

        instability_a = max(0.0, min(1.0, 1.0 - stability_a / 100.0))
        instability_b = max(0.0, min(1.0, 1.0 - stability_b / 100.0))

        rise_a = max(0.0, anomaly_a - _PREVIOUS_ANOMALY.get(uid_a, 0.0))
        rise_b = max(0.0, anomaly_b - _PREVIOUS_ANOMALY.get(uid_b, 0.0))
        closeness = float(edge["weight"])

        # Base risk requires both nearby universes to be unstable.
        base_risk = closeness * instability_a * instability_b

        # Rising anomaly scores add an early-warning boost before both nodes
        # have become severely unstable.
        early_warning = (
            EARLY_WARNING_BOOST
            * closeness
            * max(
                rise_a * max(instability_a, instability_b),
                rise_b * max(instability_a, instability_b),
            )
        )

        risk = max(0.0, min(1.0, base_risk + early_warning))
        severity = _severity_for(risk)

        if severity != "Normal":
            alerts.append(
                {
                    "pair": [uid_a, uid_b],
                    "risk": round(risk, 3),
                    "severity": severity,
                }
            )

    if update_history:
        _PREVIOUS_ANOMALY.update(current_anomalies)

    alerts.sort(key=lambda item: item["risk"], reverse=True)
    return alerts


def assess_risk(scores):
    """Return risk alerts for connected universe pairs, highest risk first."""
    return {"alerts": _calculate_alerts(scores, update_history=True)}


def _maximum_risk_for(uid, alerts):
    related = [
        alert["risk"]
        for alert in alerts
        if uid in alert["pair"]
    ]
    return max(related, default=0.0)


def what_if_stabilize(uid, scores):
    """Estimate the maximum connected-pair risk before and after stabilizing uid."""
    if uid not in GRAPH:
        raise ValueError(f"Unknown universe: {uid}")

    before_alerts = _calculate_alerts(scores, update_history=False)
    before = _maximum_risk_for(uid, before_alerts)

    adjusted_scores = {
        key: dict(value)
        for key, value in scores.items()
    }
    if uid not in adjusted_scores:
        raise ValueError(f"Scores do not contain universe: {uid}")

    adjusted_scores[uid]["stability"] = 100.0
    adjusted_scores[uid]["anomaly"] = 0.0

    after_alerts = _calculate_alerts(adjusted_scores, update_history=False)
    after = _maximum_risk_for(uid, after_alerts)

    return {
        "universe_id": uid,
        "risk_before": round(before, 3),
        "risk_after": round(after, 3),
    }


def apply_stabilizer(uid):
    """Cancel active anomaly events in the live simulator for this universe."""
    if uid not in GRAPH:
        raise ValueError(f"Unknown universe: {uid}")
    _sim.stabilize(uid)
