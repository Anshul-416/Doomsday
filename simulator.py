"""simulator.py - A owns this.
Simulates telemetry for N universes and injects anomalies with ground-truth labels.
"""

import numpy as np
import pandas as pd

from schemas import FEATURES, N_UNIVERSES, NEIGHBOR_RADIUS

# Healthy baseline: mean and standard deviation for each feature.
BASELINE = {
    "energy": (8.0, 0.30),
    "flux": (0.6, 0.03),
    "curvature": (1.9, 0.08),
    "entropy": (4.0, 0.15),
    "boundary": (0.8, 0.03),
}

# Anomalies increase all signals except boundary, which becomes thinner.
DIRECTION = {
    "energy": 1,
    "flux": 1,
    "curvature": 1,
    "entropy": 1,
    "boundary": -1,
}


class Simulator:
    def __init__(self, n=N_UNIVERSES, seed=42, random_events=True):
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.random_events = random_events
        self.ids = [f"U-{i + 1:02d}" for i in range(n)]
        self.pos = {u: self.rng.uniform(0, 10, 2) for u in self.ids}

        # Each universe has a slightly different healthy baseline.
        self.base = {
            u: {
                feature: BASELINE[feature][0] * (1 + self.rng.normal(0, 0.03))
                for feature in FEATURES
            }
            for u in self.ids
        }

        self.events = []
        self.labels = {u: 0 for u in self.ids}
        self.collisions = []

    # Helpers used by the other modules.
    def get_positions(self):
        return {u: position.tolist() for u, position in self.pos.items()}

    def get_neighbors(self, uid):
        if uid not in self.pos:
            raise ValueError(f"Unknown universe: {uid}")
        return [
            other for other in self.ids
            if other != uid
            and np.linalg.norm(self.pos[uid] - self.pos[other]) < NEIGHBOR_RADIUS
        ]

    def get_labels(self):
        return dict(self.labels)

    # Anomaly injection.
    def inject(self, uid, kind, magnitude, duration, start=None):
        """kind: drift (slow ramp), spike (sudden jump), or collision (fast ramp)."""
        if uid not in self.pos:
            raise ValueError(f"Unknown universe: {uid}")
        if kind not in {"drift", "spike", "collision"}:
            raise ValueError(f"Unknown anomaly kind: {kind}")
        if magnitude < 0 or duration < 1:
            raise ValueError("magnitude must be non-negative and duration must be positive")

        self.events.append({
            "uid": uid,
            "kind": kind,
            "mag": magnitude,
            "dur": duration,
            "start": self.t if start is None else start,
        })

    def trigger_collision(self, uid):
        """Demo button: severe event on uid, then it spreads to neighbours 3 ticks later."""
        self.inject(uid, "collision", magnitude=9.0, duration=25)
        for neighbour in self.get_neighbors(uid):
            self.inject(neighbour, "collision", magnitude=5.0, duration=20, start=self.t + 3)
        self.collisions.append((uid, self.t))

    def stabilize(self, uid):
        """Cancel active events on uid so the live telemetry can recover."""
        if uid not in self.pos:
            raise ValueError(f"Unknown universe: {uid}")
        self.events = [event for event in self.events if event["uid"] != uid]

    def _intensity(self, event):
        age = self.t - event["start"]
        if age < 0 or age >= event["dur"]:
            return 0.0
        if event["kind"] == "drift":
            return event["mag"] * (age + 1) / event["dur"]
        if event["kind"] == "spike":
            return event["mag"]
        return event["mag"] * min(1.0, (age + 1) / 3)

    def _random_injection(self):
        if self.rng.random() < 0.04:
            uid = str(self.rng.choice(self.ids))
            if self.rng.random() < 0.5:
                self.inject(
                    uid,
                    "drift",
                    magnitude=float(self.rng.uniform(3, 6)),
                    duration=int(self.rng.integers(15, 30)),
                )
            else:
                self.inject(
                    uid,
                    "spike",
                    magnitude=float(self.rng.uniform(4, 8)),
                    duration=int(self.rng.integers(2, 5)),
                )

    # Main API used by features.py, models.py, and main.py.
    def next_tick(self):
        self.t += 1
        if self.random_events:
            self._random_injection()

        self.events = [
            event for event in self.events
            if self.t < event["start"] + event["dur"]
        ]

        readings = []
        for uid in self.ids:
            level = sum(
                self._intensity(event)
                for event in self.events
                if event["uid"] == uid
            )
            self.labels[uid] = int(level > 0.5)

            reading = {"universe_id": uid, "t": self.t}
            for feature in FEATURES:
                std = BASELINE[feature][1]
                value = (
                    self.base[uid][feature]
                    + self.rng.normal(0, std)
                    + DIRECTION[feature] * level * std
                )
                reading[feature] = round(float(value), 4)

            readings.append(reading)

        return readings


# Module-level live simulator: other modules can import its functions directly.
_sim = Simulator()
next_tick = _sim.next_tick
trigger_collision = _sim.trigger_collision
stabilize = _sim.stabilize


def generate_csv(path="data.csv", n_ticks=600, seed=7):
    """Dump a labelled dataset for model training and evaluation."""
    # Same universes (positions and baselines) as the live simulator, so per-universe
    # baselines learned from this CSV match what the model sees live; only the noise
    # and random events use `seed`.
    simulator = Simulator(seed=42)
    simulator.rng = np.random.default_rng(seed)
    rows = []

    for _ in range(n_ticks):
        for reading in simulator.next_tick():
            reading["label"] = simulator.labels[reading["universe_id"]]
            rows.append(reading)

    pd.DataFrame(rows).to_csv(path, index=False)
    anomaly_rate = float(np.mean([row["label"] for row in rows])) if rows else 0.0
    print(
        f"saved {len(rows)} rows to {path}, "
        f"anomaly rate = {anomaly_rate:.3f}"
    )


if __name__ == "__main__":
    generate_csv()