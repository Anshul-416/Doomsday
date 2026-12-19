"""
collision.py  --  Person C (ML 2)

Turns per-universe stability scores (from B) into collision-risk alerts
for pairs of neighbouring universes, and provides the demo "Stabilize" action.

Public functions (match schemas.py):
    assess_risk(scores)    -> {"alerts": [{"pair", "risk", "severity"}, ...]}
    apply_stabilizer(uid)  -> None
    get_neighbors()        -> {"U-01": ["U-02", ...], ...}
Extra helper:
    jarvis_message(alert)  -> str   (template-based J.A.R.V.I.S. text)
"""

import math

import networkx as nx

import simulator

UNIVERSE_IDS = list(simulator._sim.ids)   # same 30 universes the simulator produces

# ----------------------------------------------------------------------
# Tunable settings (change these while tuning the demo, nothing else)
# ----------------------------------------------------------------------
NEIGHBORS_PER_NODE = 3    # each universe links to its 3 nearest universes

WATCH_T = 0.25            # risk >= this  -> Watch
WARNING_T = 0.45          # risk >= this  -> Warning
CRITICAL_T = 0.65         # risk >= this  -> Critical

W_STABILITY = 0.7         # weight of (100 - stability) in instability
W_ANOMALY = 0.3           # weight of B's anomaly score in instability

STABILIZER_STRENGTH = 0.85   # 0.85 -> up to 85% less instability at full boost
STABILIZER_DECAY = 0.97      # boost shrinks 3% each tick, so effect fades slowly

# Predict near-term spread from a rapidly worsening epicentre.
EARLY_WARNING_WEIGHT = 0.80
EARLY_WARNING_MIN_INSTABILITY = 0.35
EARLY_WARNING_MIN_RISE = 0.08
EARLY_WARNING_TARGET_RATIO = 0.65
EARLY_WARNING_CAP = CRITICAL_T - 0.01


# ----------------------------------------------------------------------
# Proximity graph (built once, at import time)
# ----------------------------------------------------------------------
def _build_graph() -> nx.Graph:
    # use the simulator's own positions so the risk graph matches who is
    # really a neighbour (collisions in simulator.py spread to these universes)
    pos = {uid: tuple(p) for uid, p in simulator._sim.get_positions().items()}

    g = nx.Graph()
    for uid, p in pos.items():
        g.add_node(uid, pos=p)

    def dist(a, b):
        return math.dist(pos[a], pos[b])

    # connect every universe to its k nearest universes
    edges = {}
    for uid in UNIVERSE_IDS:
        nearest = sorted((o for o in UNIVERSE_IDS if o != uid),
                         key=lambda o: dist(uid, o))[:NEIGHBORS_PER_NODE]
        for o in nearest:
            edges[tuple(sorted((uid, o)))] = dist(uid, o)

    # proximity: 1.0 = touching, closer to 0 = far apart (but still linked)
    max_d = max(edges.values())
    for (a, b), d in edges.items():
        proximity = 1.0 - 0.6 * (d / max_d)      # range roughly 0.4 .. 1.0
        g.add_edge(a, b, proximity=round(proximity, 3))
    return g


G = _build_graph()

# uid -> remaining stabilizer boost (1.0 = just pressed, fades toward 0)
_stabilized: dict = {}
_previous_instability: dict = {}


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _instability(uid: str, scores: dict) -> float:
    """0 (perfectly stable) .. 1 (about to collapse), after stabilizer effect."""
    s = scores[uid]
    base = (W_STABILITY * (100.0 - s["stability"]) / 100.0
            + W_ANOMALY * s["anomaly"])
    base = min(max(base, 0.0), 1.0)
    boost = _stabilized.get(uid, 0.0)
    return base * (1.0 - STABILIZER_STRENGTH * boost)


def _tier(risk: float):
    if risk >= CRITICAL_T:
        return "Critical"
    if risk >= WARNING_T:
        return "Warning"
    if risk >= WATCH_T:
        return "Watch"
    return None


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------
def assess_risk(scores: dict) -> dict:
    """
    Combine current pair risk with a short-horizon propagation warning.

    The original geometric-mean risk remains unchanged. A one-sided forecast
    may raise an edge to Warning when one universe is rapidly destabilising
    while its neighbour is still materially more stable. It uses only current
    and previous scores; no labels or future simulator state are used.
    """
    inst = {uid: _instability(uid, scores) for uid in G.nodes if uid in scores}
    rising = {
        uid: max(0.0, value - _previous_instability.get(uid, value))
        for uid, value in inst.items()
    }

    alerts = []
    pairwise = []
    for a, b, data in G.edges(data=True):
        if a not in inst or b not in inst:
            continue

        # Existing risk: both universes must currently be unstable.
        risk = data["proximity"] * math.sqrt(inst[a] * inst[b])

        # Predictive risk: a rapidly worsening endpoint may destabilise its
        # still-healthier neighbour. Predictive alerts cannot reach Critical.
        source, target = (a, b) if inst[a] >= inst[b] else (b, a)
        if (
            inst[source] >= EARLY_WARNING_MIN_INSTABILITY
            and rising[source] >= EARLY_WARNING_MIN_RISE
            and inst[target] < inst[source] * EARLY_WARNING_TARGET_RATIO
        ):
            forecast = min(
                EARLY_WARNING_CAP,
                data["proximity"] * inst[source] * EARLY_WARNING_WEIGHT,
            )
            risk = max(risk, forecast)

        severity = _tier(risk)
        pairwise.append({
            "pair": [a, b],
            "risk": round(risk, 4),
            "severity": severity or "Normal",
        })
        if severity:
            alerts.append({
                "pair": [a, b],
                "risk": round(risk, 2),
                "severity": severity,
            })

    # Update only after every edge has used the same previous-tick values.
    _previous_instability.update(inst)

    # Stabilizer effect fades a little every tick.
    for uid in list(_stabilized):
        _stabilized[uid] *= STABILIZER_DECAY
        if _stabilized[uid] < 0.05:
            del _stabilized[uid]

    alerts.sort(key=lambda item: -item["risk"])
    pairwise.sort(key=lambda item: -item["risk"])
    return {"alerts": alerts, "pairwise": pairwise}


def apply_stabilizer(uid: str) -> None:
    """Demo button: stabilize universe uid and (partly) its neighbours."""
    if uid not in G:
        return
    _stabilized[uid] = 1.0
    for n in G.neighbors(uid):
        _stabilized[n] = max(_stabilized.get(n, 0.0), 0.5)

    # also cancel the injected anomaly in the live simulator (uid + its neighbours),
    # so the telemetry and the stability scores really recover
    simulator.stabilize(uid)
    for n in simulator._sim.get_neighbors(uid):
        simulator.stabilize(n)


def get_neighbors() -> dict:
    """Graph for D to draw: {"U-01": ["U-05", "U-09", ...], ...}"""
    return {uid: sorted(G.neighbors(uid)) for uid in UNIVERSE_IDS}


def jarvis_message(alert: dict) -> str:
    """Template J.A.R.V.I.S. text. Swap for an LLM later if time is left."""
    a, b = alert["pair"]
    pct = int(alert["risk"] * 100)
    sev = alert["severity"]
    if sev == "Critical":
        return (f"Sir, CRITICAL: universes {a} and {b} are on a collision "
                f"course ({pct}% risk). Recommend immediate stabilization.")
    if sev == "Warning":
        return (f"Sir, warning: instability between {a} and {b} is rising "
                f"({pct}% risk). Preparing countermeasures.")
    return f"Sir, watch advisory: minor drift detected between {a} and {b} ({pct}% risk)."


# ----------------------------------------------------------------------
# Quick self-test with mock scores:  python collision.py
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # all healthy
    healthy = {u: {"stability": 90.0, "anomaly": 0.05} for u in UNIVERSE_IDS}
    print("Healthy:", assess_risk(healthy))

    # collapse U-05 and spill instability onto its neighbours
    bad = dict(healthy)
    bad["U-05"] = {"stability": 5.0, "anomaly": 0.97}
    for n in get_neighbors()["U-05"]:
        bad[n] = {"stability": 20.0, "anomaly": 0.8}

    print("\nCollision at U-05:")
    for al in assess_risk(bad)["alerts"][:5]:
        print(" ", al, "->", jarvis_message(al))

    print("\nAfter Stabilize on U-05:")
    apply_stabilizer("U-05")
    for _ in range(3):
        res = assess_risk(bad)
    print(" top alert now:", res["alerts"][0] if res["alerts"] else "none")
    print("\nNeighbors of U-05:", get_neighbors()["U-05"])
