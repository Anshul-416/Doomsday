"""Stand-in for A's simulator.py so the dashboard can run before the real one exists."""
import random

from schemas import FEATURES, NOMINAL
from topology import TOPOLOGY

SIGN = {"energy": 1, "flux": 1, "curvature": 1, "entropy": 1, "boundary": -1}
RISE, FALL = 0.22, 0.10        # how fast "pressure" builds / drains per tick
COLLISION_TICKS = 80           # a collision burns out by itself if nobody stabilizes


class _World:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.t = 0
        self.base = {
            u: {f: NOMINAL[f][0] + self.rng.gauss(0, 0.3 * NOMINAL[f][1]) for f in FEATURES}
            for u in TOPOLOGY.ids
        }
        self.pressure = {u: 0.0 for u in TOPOLOGY.ids}
        self.collisions = {}   # uid -> ticks left
        self.blips = {}        # uid -> ticks left, small random disturbances


_w = _World(11)


def reset():
    global _w
    _w = _World(11)


def trigger_collision(uid: str):
    if uid not in _w.pressure:
        raise ValueError(f"unknown universe {uid}")
    _w.collisions[uid] = COLLISION_TICKS


def stabilize(uid: str):
    _w.collisions.pop(uid, None)
    _w.blips.pop(uid, None)
    if uid in _w.pressure:
        _w.pressure[uid] *= 0.5


def next_tick():
    w = _w
    w.t += 1
    target = {u: 0.0 for u in TOPOLOGY.ids}

    for u, left in list(w.collisions.items()):
        target[u] = 1.0
        for v, closeness in TOPOLOGY.neighbors[u]:
            target[v] = max(target[v], 0.6 * closeness)
        if left <= 1:
            del w.collisions[u]
        else:
            w.collisions[u] = left - 1

    if not w.blips and not w.collisions and w.rng.random() < 0.03:
        w.blips[w.rng.choice(TOPOLOGY.ids)] = 4
    for u, left in list(w.blips.items()):
        target[u] = max(target[u], 0.5)
        if left <= 1:
            del w.blips[u]
        else:
            w.blips[u] = left - 1

    out = []
    for u in TOPOLOGY.ids:
        gap = target[u] - w.pressure[u]
        w.pressure[u] += max(-FALL, min(RISE, gap))
        row = {"universe_id": u, "t": w.t}
        for f in FEATURES:
            mean, std = NOMINAL[f]
            noise = w.rng.gauss(0, 0.35 * std)
            row[f] = round(w.base[u][f] + noise + SIGN[f] * w.pressure[u] * 4.0 * std, 4)
        out.append(row)
    return out
