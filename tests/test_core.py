"""Smoke tests for the shared simulator and rolling-feature contract."""

import unittest

from features import FEATURE_COLUMNS, RollingFeatureBuilder, fit_healthy_baselines
from schemas import FEATURES, N_UNIVERSES, NEIGHBOR_RADIUS
from simulator import Simulator


class SimulatorTests(unittest.TestCase):
    def test_shared_contract_constants(self):
        self.assertEqual(N_UNIVERSES, 30)
        self.assertEqual(len(FEATURES), 5)
        self.assertEqual(NEIGHBOR_RADIUS, 3.0)

    def test_next_tick_returns_one_reading_per_universe(self):
        simulator = Simulator(random_events=False)
        readings = simulator.next_tick()

        self.assertEqual(len(readings), 30)
        self.assertEqual(readings[0]["universe_id"], "U-01")
        self.assertEqual(readings[0]["t"], 1)
        self.assertTrue(set(FEATURES).issubset(readings[0]))

    def test_collision_spreads_to_neighbours_after_three_ticks(self):
        simulator = Simulator(seed=42, random_events=False)
        simulator.trigger_collision("U-01")
        neighbours = simulator.get_neighbors("U-01")

        self.assertTrue(neighbours)
        for _ in range(2):
            simulator.next_tick()
        self.assertEqual(simulator.get_labels()[neighbours[0]], 0)

        simulator.next_tick()
        self.assertEqual(simulator.get_labels()[neighbours[0]], 1)

    def test_stabilize_cancels_active_event(self):
        simulator = Simulator(random_events=False)
        simulator.trigger_collision("U-01")
        simulator.next_tick()
        simulator.stabilize("U-01")
        simulator.next_tick()
        self.assertEqual(simulator.get_labels()["U-01"], 0)


class FeatureTests(unittest.TestCase):
    def test_live_feature_builder_returns_twenty_features(self):
        simulator = Simulator(random_events=False)
        first_tick = simulator.next_tick()
        baselines = {
            "__global__": {
                feature: (8.0, 1.0) if feature == "energy"
                else (0.8, 1.0) if feature == "boundary"
                else (0.6, 1.0) if feature == "flux"
                else (1.9, 1.0) if feature == "curvature"
                else (4.0, 1.0)
                for feature in FEATURES
            }
        }
        builder = RollingFeatureBuilder(baselines, window=5)
        feature_frame = builder.transform_tick(first_tick)

        self.assertEqual(len(FEATURE_COLUMNS), 20)
        self.assertEqual(feature_frame.shape, (30, 20))

    def test_healthy_baselines_can_be_fitted(self):
        simulator = Simulator(random_events=False)
        rows = []
        for _ in range(10):
            for reading in simulator.next_tick():
                reading = dict(reading)
                reading["label"] = 0
                rows.append(reading)

        import pandas as pd

        baselines = fit_healthy_baselines(pd.DataFrame(rows))
        self.assertIn("U-01", baselines)
        self.assertIn("__global__", baselines)


if __name__ == "__main__":
    unittest.main()
