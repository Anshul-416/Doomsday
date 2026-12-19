"""Stand-in for C's collision.py: risk is high when two close universes are both unstable."""
from schemas import WATCH, severity_for
from topology import TOPOLOGY

SHIELD_TICKS = 12
SHIELD_FACTOR = 0.35
_shield = {}


def reset():
    _shield.clear()


def apply_stabilizer(uid: str):
    if uid not in TOPOLOGY.neighbors:
        raise ValueError(f"unknown universe {uid}")
    _shield[uid] = SHIELD_TICKS


def assess_risk(scores):
    alerts = []
    for a, b, closeness in TOPOLOGY.edges:
        if a not in scores or b not in scores:
            continue
        ia, ib = scores[a]["anomaly"], scores[b]["anomaly"]
        hi, lo = max(ia, ib), min(ia, ib)
        risk = (closeness ** 0.5) * (0.7 * hi + 0.3 * lo) * 1.15
        if a in _shield or b in _shield:
            risk *= SHIELD_FACTOR
        risk = min(1.0, risk)
        if risk >= WATCH:
            alerts.append({"pair": [a, b], "risk": round(risk, 3), "severity": severity_for(risk)})
    for u in list(_shield):
        _shield[u] -= 1
        if _shield[u] <= 0:
            del _shield[u]
    return {"alerts": alerts}
