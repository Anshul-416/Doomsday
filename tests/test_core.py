"""Tests for the teammate FeatureBuilder/model contract and current collision module."""

import unittest

import numpy as np
import pandas as pd

import collision
from collision import G, apply_stabilizer, assess_risk, get_neighbors, jarvis_message
from features import FeatureBuilder, build_training_matrix, robust_center_scale
from models import score_tick
from schemas import FEATURES, N_UNIVERSES, NEIGHBOR_RADIUS
from simulator import Simulator, _sim


class SimulatorTests(unittest.TestCase):
    def test_shared_contract_constants(self):
        self.assertEqual(N_UNIVERSES, 30)
        self.assertEqual(len(FEATURES), 5)
        self.assertEqual(NEIGHBOR_RADIUS, 3.0)

    def test_next_tick_returns_thirty_universes(self):
        simulator = Simulator(seed=11, random_events=False)
        readings = simulator.next_tick()
        self.assertEqual(len(readings), 30)
        self.assertEqual(readings[0]["universe_id"], "U-01")
        self.assertEqual(readings[0]["t"], 1)
        self.assertTrue(set(FEATURES).issubset(readings[0]))

    def test_collision_spreads_after_three_ticks(self):
        simulator = Simulator(seed=42, random_events=False)
        simulator.trigger_collision("U-01")
        neighbours = simulator.get_neighbors("U-01")
        self.assertTrue(neighbours)
        for _ in range(2):
            simulator.next_tick()
        self.assertEqual(simulator.get_labels()[neighbours[0]], 0)
        simulator.next_tick()
        self.assertEqual(simulator.get_labels()[neighbours[0]], 1)

    def test_simulator_stabilize_cancels_source_event(self):
        simulator = Simulator(seed=10, random_events=False)
        simulator.trigger_collision("U-01")
        simulator.next_tick()
        simulator.stabilize("U-01")
        simulator.next_tick()
        self.assertEqual(simulator.get_labels()["U-01"], 0)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "universe_id": ["U-01"] * 20,
            **{
                feature: np.linspace(index + 1, index + 2, 20)
                for index, feature in enumerate(FEATURES)
            },
        })
        self.baselines = robust_center_scale(self.frame)

    def test_robust_center_scale_returns_global_and_universe_baselines(self):
        self.assertIn("__global__", self.baselines)
        self.assertIn("U-01", self.baselines)
        for baseline in self.baselines.values():
            self.assertEqual(baseline["center"].shape, (len(FEATURES),))
            self.assertEqual(baseline["scale"].shape, (len(FEATURES),))
            self.assertTrue(np.all(baseline["scale"] > 0))

    def test_feature_builder_returns_eighteen_features(self):
        builder = FeatureBuilder(self.baselines, window=5)
        center = self.baselines["U-01"]["center"]
        reading = {
            "universe_id": "U-01",
            **{feature: float(center[index]) for index, feature in enumerate(FEATURES)},
        }
        row = builder.update(reading)
        self.assertEqual(row.shape, (18,))
        self.assertTrue(np.allclose(row, 0.0))

    def test_batch_and_live_feature_dimensions_match(self):
        rows = []
        for tick in range(1, 4):
            for index in range(3):
                row = {"universe_id": f"U-{index + 1:02d}", "t": tick, "label": 0}
                row.update({
                    feature: float(tick + index + j)
                    for j, feature in enumerate(FEATURES)
                })
                rows.append(row)

        frame = pd.DataFrame(rows)
        baselines = robust_center_scale(frame)
        matrix, labels = build_training_matrix(frame, baselines)
        self.assertEqual(matrix.shape, (9, 18))
        self.assertEqual(labels.shape, (9,))


class ModelTests(unittest.TestCase):
    def test_score_tick_returns_shared_contract(self):
        simulator = Simulator(seed=55, random_events=False)
        scores = score_tick(simulator.next_tick())
        self.assertEqual(len(scores), N_UNIVERSES)
        for value in scores.values():
            self.assertTrue(0.0 <= value["stability"] <= 100.0)
            self.assertTrue(0.0 <= value["anomaly"] <= 1.0)


class CollisionTests(unittest.TestCase):
    def test_graph_and_neighbor_api(self):
        self.assertEqual(G.number_of_nodes(), N_UNIVERSES)
        self.assertGreater(G.number_of_edges(), 0)
        neighbors = get_neighbors()
        self.assertEqual(set(neighbors), set(G.nodes))
        self.assertTrue(all(len(value) >= 1 for value in neighbors.values()))

    def test_risk_alert_contract_and_jarvis_message(self):
        pair = max(G.edges(data=True), key=lambda edge: edge[2]["proximity"])[:2]
        scores = {
            uid: {"stability": 100.0, "anomaly": 0.0}
            for uid in G.nodes
        }
        for uid in pair:
            scores[uid] = {"stability": 2.0, "anomaly": 0.99}

        result = assess_risk(scores)
        self.assertIn("alerts", result)
        alert = next(item for item in result["alerts"] if set(item["pair"]) == set(pair))
        self.assertEqual(set(alert), {"pair", "risk", "severity"})
        self.assertTrue(0.0 <= alert["risk"] <= 1.0)
        self.assertIn("Sir", jarvis_message(alert))

    def test_apply_stabilizer_reduces_pair_risk_and_cancels_events(self):
        pair = max(G.edges(data=True), key=lambda edge: edge[2]["proximity"])[:2]
        scores = {
            uid: {"stability": 100.0, "anomaly": 0.0}
            for uid in G.nodes
        }
        for uid in pair:
            scores[uid] = {"stability": 0.0, "anomaly": 1.0}

        before_alerts = assess_risk(scores)["alerts"]
        before = next(item["risk"] for item in before_alerts if set(item["pair"]) == set(pair))

        _sim.inject(pair[0], "spike", magnitude=8.0, duration=10)
        apply_stabilizer(pair[0])

        self.assertFalse(any(event["uid"] == pair[0] for event in _sim.events))
        after_alerts = assess_risk(scores)["alerts"]
        after = next(
            (item["risk"] for item in after_alerts if set(item["pair"]) == set(pair)),
            0.0,
        )
        self.assertLess(after, before)


    def test_rising_epicentre_predicts_warning_before_neighbour_spread(self):
        # Keep state independent of previous collision/stabilizer tests.
        collision._stabilized.clear()
        collision._previous_instability.clear()

        a, b, _ = max(G.edges(data=True), key=lambda edge: edge[2]["proximity"])
        healthy = {
            uid: {"stability": 100.0, "anomaly": 0.0}
            for uid in G.nodes
        }
        assess_risk(healthy)  # establish the previous-tick baseline

        rising_epicentre = dict(healthy)
        rising_epicentre[a] = {"stability": 30.0, "anomaly": 0.95}
        alerts = assess_risk(rising_epicentre)["alerts"]

        alert = next(item for item in alerts if set(item["pair"]) == {a, b})
        self.assertEqual(alert["severity"], "Warning")


if __name__ == "__main__":
    unittest.main()
