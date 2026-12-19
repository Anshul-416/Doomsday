"""Three-feed telemetry fusion and deliberate sensor-fault injection.

A single corrupted feed is rejected by median fusion while the remaining
feeds preserve the underlying signal. Feed disagreement is exposed separately
from physical anomaly scores so uncertainty is not mistaken for a threat.
"""
import numpy as np

from simulator import BASELINE, DIRECTION

SOURCES = ("FEED-A", "FEED-B", "FEED-C")
FAULT_SOURCE = "FEED-C"
OUTLIER_THRESHOLD = 3.5
FAULT_SIGMA = 8.0
SOURCE_NOISE_FRACTION = 0.04


class SensorFusion:
    def __init__(self, seed=20261219):
        self.rng = np.random.default_rng(seed)
        self.faults = {}

    def inject_conflict(self, universe_id, current_tick, duration=15):
        """Make one monitoring feed contradict the other two for a fixed duration."""
        self.faults[universe_id] = {
            "source": FAULT_SOURCE,
            "start_tick": int(current_tick) + 1,
            "end_tick": int(current_tick) + int(duration),
        }
        return dict(self.faults[universe_id])

    def clear_conflict(self, universe_id):
        """Clear a deliberately injected monitoring-feed fault."""
        self.faults.pop(universe_id, None)

    def fuse(self, readings):
        """Return median-fused readings and per-universe feed-quality diagnostics."""
        fused_readings = []
        diagnostics = {}

        for reading in readings:
            uid = reading["universe_id"]
            tick = int(reading.get("t", 0))
            fault = self.faults.get(uid)
            fault_active = bool(
                fault
                and fault["start_tick"] <= tick <= fault["end_tick"]
            )

            source_rows = {}
            for source in SOURCES:
                row = {}
                for feature, (baseline_mean, baseline_std) in BASELINE.items():
                    value = float(reading[feature])
                    value += self.rng.normal(0.0, baseline_std * SOURCE_NOISE_FRACTION)
                    if fault_active and source == fault["source"]:
                        value += DIRECTION[feature] * baseline_std * FAULT_SIGMA
                    row[feature] = value
                source_rows[source] = row

            fused = dict(reading)
            for feature in BASELINE:
                fused[feature] = round(
                    float(np.median([source_rows[s][feature] for s in SOURCES])), 5
                )

            # A feed is an outlier if any of its sensor channels is far from the
            # cross-feed median, measured in that sensor's normal standard units.
            source_deviation = {}
            for source in SOURCES:
                source_deviation[source] = max(
                    abs(source_rows[source][feature] - fused[feature])
                    / max(BASELINE[feature][1], 1e-9)
                    for feature in BASELINE
                )

            unreliable = [
                source for source in SOURCES
                if source_deviation[source] > OUTLIER_THRESHOLD
            ]
            trusted = [source for source in SOURCES if source not in unreliable]
            quality = 100.0 * len(trusted) / len(SOURCES)

            fused_readings.append(fused)
            diagnostics[uid] = {
                "data_quality": round(quality, 1),
                "trusted_sources": trusted,
                "unreliable_sources": unreliable,
                "max_source_deviation": round(max(source_deviation.values()), 2),
                "source_deviation": {
                    source: round(value, 2)
                    for source, value in source_deviation.items()
                },
            }

        return fused_readings, diagnostics
