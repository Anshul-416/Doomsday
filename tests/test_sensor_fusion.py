"""Tests for resilient fusion of conflicting simulated monitoring feeds."""

import unittest

from sensor_fusion import SensorFusion
from simulator import BASELINE, DIRECTION


class SensorFusionTests(unittest.TestCase):
    def make_reading(self, tick=1, signal_level=0.0):
        reading = {"universe_id": "U-01", "t": tick}
        for feature, (mean, std) in BASELINE.items():
            reading[feature] = mean + DIRECTION[feature] * signal_level * std
        return reading

    def test_single_corrupt_feed_is_rejected_by_median_fusion(self):
        fusion = SensorFusion(seed=7)
        original = self.make_reading()
        fusion.inject_conflict("U-01", current_tick=0, duration=1)

        fused_rows, diagnostics = fusion.fuse([original])
        result = fused_rows[0]
        quality = diagnostics["U-01"]

        self.assertEqual(quality["unreliable_sources"], ["FEED-C"])
        self.assertEqual(quality["trusted_sources"], ["FEED-A", "FEED-B"])
        self.assertAlmostEqual(quality["data_quality"], 200.0 / 3.0, places=1)
        for feature, (_, std) in BASELINE.items():
            self.assertLess(abs(result[feature] - original[feature]), std * 0.2)

    def test_common_mode_change_is_preserved_as_genuine_signal(self):
        fusion = SensorFusion(seed=11)
        changed = self.make_reading(signal_level=6.0)

        fused_rows, diagnostics = fusion.fuse([changed])
        result = fused_rows[0]
        quality = diagnostics["U-01"]

        self.assertEqual(quality["unreliable_sources"], [])
        self.assertEqual(quality["data_quality"], 100.0)
        for feature, (_, std) in BASELINE.items():
            self.assertLess(abs(result[feature] - changed[feature]), std * 0.2)

    def test_automatic_fault_appears_and_stays_flagged_until_repaired(self):
        fusion = SensorFusion(seed=23, auto_faults=True, auto_interval=(1, 1))
        readings = [
            self.make_reading(tick=1),
            {**self.make_reading(tick=1), "universe_id": "U-02"},
        ]

        _, first = fusion.fuse(readings)
        flagged = [
            (uid, detail) for uid, detail in first.items()
            if detail["unreliable_sources"]
        ]
        self.assertEqual(len(flagged), 1)
        uid = flagged[0][0]
        self.assertEqual(flagged[0][1]["fault_origin"], "automatic")

        later = [{**self.make_reading(tick=2), "universe_id": uid}]
        _, second = fusion.fuse(later)
        self.assertTrue(second[uid]["unreliable_sources"])
        self.assertEqual(fusion.clear_conflict(uid)["origin"], "automatic")
        fusion.auto_faults = False

        repaired = [{**self.make_reading(tick=3), "universe_id": uid}]
        _, third = fusion.fuse(repaired)
        self.assertEqual(third[uid]["unreliable_sources"], [])

    def test_repair_clears_automatic_fault_metadata(self):
        fusion = SensorFusion(seed=29, auto_faults=False)
        fault = fusion.inject_conflict("U-01", current_tick=0, duration=5)
        self.assertEqual(fault["origin"], "manual")
        cleared = fusion.clear_conflict("U-01")
        self.assertEqual(cleared["source"], "FEED-C")
        self.assertIsNone(fusion.clear_conflict("U-01"))

    def test_conflict_expires_after_configured_ticks(self):
        fusion = SensorFusion(seed=13)
        fusion.inject_conflict("U-01", current_tick=0, duration=1)

        _, during = fusion.fuse([self.make_reading(tick=1)])
        _, after = fusion.fuse([self.make_reading(tick=2)])

        self.assertEqual(during["U-01"]["unreliable_sources"], ["FEED-C"])
        self.assertEqual(after["U-01"]["unreliable_sources"], [])


if __name__ == "__main__":
    unittest.main()
