"""Three-feed telemetry fusion with automatic and manual source-fault simulation."""
import numpy as np

from simulator import BASELINE, DIRECTION

SOURCES = ("FEED-A", "FEED-B", "FEED-C")
FAULT_SOURCE = "FEED-C"
OUTLIER_THRESHOLD = 3.5
FAULT_SIGMA = 8.0
SOURCE_NOISE_FRACTION = 0.04
DEFAULT_AUTO_INTERVAL = (45, 90)  # ticks; at 1 second/tick, about once per 45–90 seconds


class SensorFusion:
    def __init__(
        self,
        seed=20261219,
        auto_faults=True,
        auto_interval=DEFAULT_AUTO_INTERVAL,
    ):
        self.rng = np.random.default_rng(seed)
        self.faults = {}
        self.auto_faults = bool(auto_faults)
        self.auto_interval = auto_interval
        self.current_tick = 0
        self.next_auto_tick = self._next_interval()

    def _next_interval(self):
        low, high = self.auto_interval
        return int(self.rng.integers(int(low), int(high) + 1))

    def inject_conflict(
        self, universe_id, current_tick, duration=15,
        source=FAULT_SOURCE, origin="manual"
    ):
        """Mark one monitoring feed unreliable until repaired or explicitly expired."""
        if source not in SOURCES:
            raise ValueError(f"Unknown telemetry source: {source}")
        end_tick = None if duration is None else int(current_tick) + int(duration)
        self.faults[universe_id] = {
            "source": source,
            "origin": origin,
            "start_tick": int(current_tick) + 1,
            "end_tick": end_tick,
        }
        return dict(self.faults[universe_id])

    def clear_conflict(self, universe_id):
        """Clear an active or scheduled fault and return its metadata."""
        fault = self.faults.pop(universe_id, None)
        if (
            fault is not None
            and self.auto_faults
            and self.next_auto_tick <= self.current_tick
        ):
            self.next_auto_tick = self.current_tick + self._next_interval()
        return fault

    def _maybe_inject_automatic_fault(self, readings, tick):
        if not self.auto_faults or tick < self.next_auto_tick:
            return

        active = {
            uid for uid, fault in self.faults.items()
            if fault["start_tick"] <= tick
            and (fault["end_tick"] is None or tick <= fault["end_tick"])
        }
        candidates = [
            row["universe_id"] for row in readings
            if row["universe_id"] not in active
        ]
        if active:
            return

        if candidates:
            uid = str(self.rng.choice(candidates))
            source = str(self.rng.choice(SOURCES))
            self.inject_conflict(
                uid,
                current_tick=int(tick) - 1,
                duration=None,
                source=source,
                origin="automatic",
            )

        # Schedule the next opportunity from this tick. A detected fault remains
        # latched until repaired, so no second fault is created while one is open.
        self.next_auto_tick = int(tick) + self._next_interval()

    def fuse(self, readings):
        """Return median-fused readings and per-universe feed-quality diagnostics."""
        if not readings:
            return [], {}

        tick = int(readings[0].get("t", 0))
        self.current_tick = tick
        for uid, fault in list(self.faults.items()):
            if fault["end_tick"] is not None and int(fault["end_tick"]) < tick:
                self.faults.pop(uid, None)

        self._maybe_inject_automatic_fault(readings, tick)

        fused_readings = []
        diagnostics = {}

        for reading in readings:
            uid = reading["universe_id"]
            fault = self.faults.get(uid)
            fault_active = bool(
                fault
                and fault["start_tick"] <= tick
                and (fault["end_tick"] is None or tick <= fault["end_tick"])
            )

            source_rows = {}
            for source in SOURCES:
                row = {}
                for feature, (_, baseline_std) in BASELINE.items():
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

            # Flag a source when one or more channels disagree strongly with
            # the cross-feed median, measured in normal sensor-standard units.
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
            flagged_fault = fault if fault_active and fault["source"] in unreliable else None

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
                "fault_origin": flagged_fault["origin"] if flagged_fault else None,
                "fault_end_tick": flagged_fault["end_tick"] if flagged_fault else None,
            }

        return fused_readings, diagnostics
