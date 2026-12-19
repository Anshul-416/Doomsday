"""Synthetic telemetry generator for the multiverse monitoring demo."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd


class UniverseSimulator:
    """Generate repeatable telemetry for a fixed grid of simulated universes."""

    def __init__(self, n_universes: int = 50, seed: int = 42) -> None:
        if n_universes < 2:
            raise ValueError("At least two universes are required.")
        self.n_universes = n_universes
        self.rng = np.random.default_rng(seed)
        self.tick_number = 0
        self.started_at = datetime.now(timezone.utc)
        self._injections: dict[str, int] = {}
        self._universe_ids = [f"U-{index + 1:03d}" for index in range(n_universes)]

    def inject_anomaly(self, universe_id: str, ticks: int = 5) -> None:
        """Schedule an anomaly in one universe for the next few ticks."""
        if universe_id not in self._universe_ids:
            raise ValueError(f"Unknown universe: {universe_id}")
        if ticks < 1:
            raise ValueError("ticks must be at least 1.")
        self._injections[universe_id] = ticks

    def tick(
        self,
        inject_anomalies: bool = True,
        anomaly_probability: float = 0.025,
    ) -> list[dict]:
        """Return one telemetry reading per universe."""
        if not 0 <= anomaly_probability <= 1:
            raise ValueError("anomaly_probability must be between 0 and 1.")

        self.tick_number += 1
        timestamp = (self.started_at + timedelta(seconds=2 * self.tick_number)).isoformat()
        readings = []

        for index, universe_id in enumerate(self._universe_ids):
            # Arrange universes on a ten-column grid for a simple proximity graph.
            position_x = index % 10
            position_y = index // 10

            energy = 5.0 + self.rng.normal(0, 0.25)
            flux = 1.0 + self.rng.normal(0, 0.12)
            curvature = 1.0 + self.rng.normal(0, 0.10)
            entropy = 3.0 + self.rng.normal(0, 0.20)
            boundary = 0.8 + self.rng.normal(0, 0.04)

            scheduled = self._injections.get(universe_id, 0) > 0
            random_event = inject_anomalies and self.rng.random() < anomaly_probability
            event_active = scheduled or random_event

            if event_active:
                energy += self.rng.normal(2.2, 0.25)
                flux += self.rng.normal(2.5, 0.30)
                curvature += self.rng.normal(1.1, 0.15)
                entropy += self.rng.normal(2.2, 0.25)
                boundary += self.rng.normal(0.50, 0.06)

            readings.append(
                {
                    "universe_id": universe_id,
                    "timestamp": timestamp,
                    "energy": float(np.clip(energy, 0, 10)),
                    "flux": float(np.clip(flux, 0, 10)),
                    "curvature": float(np.clip(curvature, 0, 5)),
                    "entropy": float(np.clip(entropy, 0, 10)),
                    "boundary_thickness": float(np.clip(boundary, 0, 2)),
                    "position_x": position_x,
                    "position_y": position_y,
                    "ground_truth_anomaly": bool(event_active),
                }
            )

            if scheduled:
                remaining = self._injections[universe_id] - 1
                if remaining <= 0:
                    self._injections.pop(universe_id, None)
                else:
                    self._injections[universe_id] = remaining

        return readings


def generate_baseline_dataframe(
    n_ticks: int = 80,
    n_universes: int = 50,
    seed: int = 123,
) -> pd.DataFrame:
    """Generate clean synthetic readings for unsupervised model training."""
    simulator = UniverseSimulator(n_universes=n_universes, seed=seed)
    rows = []
    for _ in range(n_ticks):
        rows.extend(simulator.tick(inject_anomalies=False))
    return pd.DataFrame(rows)
