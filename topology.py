"""Which universes sit next to which. Fixed layout so the graph doesn't jump around on screen."""
import math
import random
from dataclasses import dataclass, field

ROWS, COLS = 5, 6          # 30 universes
K_NEAREST = 3


@dataclass
class Topology:
    ids: list
    pos: dict
    edges: list                      # (a, b, closeness 0.4..1.0)
    neighbors: dict = field(default_factory=dict)


def uid(n: int) -> str:
    return f"U-{n:02d}"


def build(seed: int = 7) -> Topology:
    rng = random.Random(seed)
    ids, pos = [], {}
    n = 0
    for r in range(ROWS):
        for c in range(COLS):
            n += 1
            u = uid(n)
            ids.append(u)
            x = (c + 0.5 + rng.uniform(-0.28, 0.28)) / COLS
            y = (r + 0.5 + rng.uniform(-0.28, 0.28)) / ROWS
            pos[u] = (round(x, 4), round(y, 4))

    def dist(a, b):
        return math.hypot((pos[a][0] - pos[b][0]) * 1.2, pos[a][1] - pos[b][1])

    pairs = set()
    for a in ids:
        near = sorted((b for b in ids if b != a), key=lambda b: dist(a, b))[:K_NEAREST]
        for b in near:
            pairs.add(tuple(sorted((a, b))))

    edges, neighbors = [], {u: [] for u in ids}
    for a, b in sorted(pairs):
        closeness = max(0.4, min(1.0, 1.35 - 3.2 * dist(a, b)))
        closeness = round(closeness, 3)
        edges.append((a, b, closeness))
        neighbors[a].append((b, closeness))
        neighbors[b].append((a, closeness))
    return Topology(ids=ids, pos=pos, edges=edges, neighbors=neighbors)


TOPOLOGY = build()
