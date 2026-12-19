"""Small smoke tests for the core simulation logic."""

import unittest

import pandas as pd

from collision import assess_collision_risks
from features import calculate_stability_scores
from simulator import UniverseSimulator


class CoreTests(unittest.TestCase):
    def test_nominal_reading_has_high_stability(self):
        frame = pd.DataFrame(
            [
                {
                    "energy": 5.0,
                    "flux": 1.0,
                    "curvature": 1.0,
                    "entropy": 3.0,
                    "boundary_thickness": 0.8,
                }
            ]
        )
        self.assertEqual(float(calculate_stability_scores(frame).iloc[0]), 100.0)

    def test_disturbed_reading_has_lower_stability(self):
        frame = pd.DataFrame(
            [
                {
                    "energy": 7.2,
                    "flux": 3.5,
                    "curvature": 2.1,
                    "entropy": 5.2,
                    "boundary_thickness": 1.3,
                }
            ]
        )
        self.assertLess(float(calculate_stability_scores(frame).iloc[0]), 50.0)

    def test_simulator_returns_fifty_universes(self):
        readings = UniverseSimulator(seed=10).tick(inject_anomalies=False)
        self.assertEqual(len(readings), 50)
        self.assertEqual(readings[0]["universe_id"], "U-001")

    def test_injected_anomaly_is_labelled(self):
        simulator = UniverseSimulator(seed=10)
        simulator.inject_anomaly("U-001", ticks=1)
        readings = simulator.tick(inject_anomalies=False)
        first = next(item for item in readings if item["universe_id"] == "U-001")
        self.assertTrue(first["ground_truth_anomaly"])

    def test_nearby_unstable_pair_gets_collision_risk(self):
        universes = [
            {
                "universe_id": "U-001",
                "position_x": 0,
                "position_y": 0,
                "stability_score": 10,
            },
            {
                "universe_id": "U-002",
                "position_x": 1,
                "position_y": 0,
                "stability_score": 15,
            },
        ]
        risks = assess_collision_risks(universes)
        self.assertEqual(len(risks), 1)
        self.assertGreater(risks[0]["risk_score"], 50)


if __name__ == "__main__":
    unittest.main()
