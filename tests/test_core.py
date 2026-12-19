"""Smoke tests for simulator, rolling features, and collision prevention."""

import unittest
import pandas as pd

from collision import (
    GRAPH,
    apply_stabilizer,
    assess_risk,
    get_neighbors,
    jarvis_message,
    reset_risk_history,
    what_if_stabilize,
)
from features import FEATURE_COLUMNS, RollingFeatureBuilder, fit_healthy_baselines
from schemas import FEATURES, N_UNIVERSES, NEIGHBOR_RADIUS
from simulator import Simulator, _sim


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
        readings = Simulator(random_events=False).next_tick()
        baseline = {
            "__global__": {
                feature: (
                    8.0 if feature == "energy"
                    else 0.6 if feature == "flux"
                    else 1.9 if feature == "curvature"
                    else 4.0 if feature == "entropy"
                    else 0.8,
                    1.0,
                )
                for feature in FEATURES
            }
        }
        feature_frame = RollingFeatureBuilder(baseline, window=5).transform_tick(readings)
        self.assertEqual(len(FEATURE_COLUMNS), 20)
        self.assertEqual(feature_frame.shape, (30, 20))

    def test_healthy_baselines_can_be_fitted(self):
        simulator = Simulator(random_events=False)
        rows = []
        for _ in range(10):
            for reading in simulator.next_tick():
                row = dict(reading)
                row["label"] = 0
                rows.append(row)
        baselines = fit_healthy_baselines(pd.DataFrame(rows))
        self.assertIn("U-01", baselines)
        self.assertIn("__global__", baselines)


class CollisionTests(unittest.TestCase):
    def setUp(self):
        reset_risk_history()

    def test_proximity_graph_has_all_universes(self):
        self.assertEqual(GRAPH.number_of_nodes(), N_UNIVERSES)
        self.assertGreater(GRAPH.number_of_edges(), 0)

    def test_risk_alerts_follow_the_shared_contract(self):
        scores = {
            uid: {"stability": 100.0, "anomaly": 0.0}
            for uid in GRAPH.nodes
        }
        pair = next(iter(GRAPH.edges))
        for uid in pair:
            scores[uid] = {"stability": 5.0, "anomaly": 0.95}
        result = assess_risk(scores)
        self.assertIn("alerts", result)
        self.assertTrue(all(set(item) == {"pair", "risk", "severity"} for item in result["alerts"]))
        self.assertTrue(all(0.0 <= item["risk"] <= 1.0 for item in result["alerts"]))

    def test_what_if_stabilize_reduces_risk_for_selected_pair(self):
        pair = max(GRAPH.edges(data=True), key=lambda edge: edge[2]["weight"])[:2]
        scores = {
            uid: {"stability": 100.0, "anomaly": 0.0}
            for uid in GRAPH.nodes
        }
        for uid in pair:
            scores[uid] = {"stability": 0.0, "anomaly": 1.0}

        result = what_if_stabilize(pair[0], scores)
        self.assertGreater(result["risk_before"], 0.0)
        self.assertLess(result["risk_after"], result["risk_before"])

    def test_apply_stabilizer_cancels_live_event(self):
        _sim.inject("U-01", "spike", magnitude=8.0, duration=10)
        apply_stabilizer("U-01")
        self.assertFalse(any(event["uid"] == "U-01" for event in _sim.events))

    def test_get_neighbors_and_jarvis_message_are_available(self):
        neighbours = get_neighbors()
        self.assertIn("U-01", neighbours)
        sample = {
            "pair": ["U-01", "U-02"],
            "risk": 0.80,
            "severity": "Critical",
        }
        self.assertIn("CRITICAL", jarvis_message(sample))


if __name__ == "__main__":
    unittest.main()
