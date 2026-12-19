"""Tests for the FastAPI app: contract wiring, snapshot shape and the demo buttons."""

import os

# Must be set before main is imported: fast ticks and no random background events.
os.environ["STARK_TICK_SECONDS"] = "0.05"
os.environ["STARK_QUIET"] = "1"
os.environ["STARK_AUTO_CORRUPTION"] = "0"

import time
import unittest

from fastapi.testclient import TestClient

import main


def wait_for(client, condition, timeout=5.0):
    """Poll the latest snapshot until condition(snapshot) is true."""
    deadline = time.time() + timeout
    snapshot = client.get("/api/snapshot").json()
    while time.time() < deadline:
        snapshot = client.get("/api/snapshot").json()
        if condition(snapshot):
            return snapshot
        time.sleep(0.05)
    return None


class ApiTests(unittest.TestCase):
    def test_snapshot_has_what_the_dashboard_reads(self):
        with TestClient(main.app) as client:
            snapshot = client.get("/api/snapshot").json()
        self.assertEqual(snapshot["summary"]["universe_count"], 30)
        self.assertEqual(len(snapshot["universes"]), 30)
        for key in ("tick", "timestamp", "edges", "collision_risks", "alerts",
                    "unreliable_readings", "briefing"):
            self.assertIn(key, snapshot)
        first = snapshot["universes"][0]
        for key in ("universe_id", "stability_score", "anomaly_score", "is_anomaly",
                    "status", "position_x", "position_y", "data_quality",
                    "trusted_sources", "unreliable_sources"):
            self.assertIn(key, first)
        self.assertGreater(len(snapshot["edges"]), 0)

    def test_dashboard_page_is_served(self):
        with TestClient(main.app) as client:
            response = client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("STARK PROTOCOL", response.text)

    def test_unknown_universe_is_404_and_lowercase_is_accepted(self):
        with TestClient(main.app) as client:
            self.assertEqual(client.post("/api/simulate/collision/U-99").status_code, 404)
            self.assertEqual(client.post("/api/stabilize/U-99").status_code, 404)
            self.assertEqual(client.post("/api/simulate/inject/u-03").status_code, 200)

    def test_websocket_streams_new_ticks(self):
        with TestClient(main.app) as client:
            with client.websocket_connect("/ws") as websocket:
                first = websocket.receive_json()
                later = [websocket.receive_json() for _ in range(3)][-1]
        self.assertGreater(later["tick"], first["tick"])

    def test_conflicting_feed_endpoint(self):
        with TestClient(main.app) as client:
            response = client.post("/api/simulate/corrupt/U-05")
            self.assertEqual(response.status_code, 200)
            payload = response.json()
            self.assertEqual(payload["status"], "conflicting feed injected")
            self.assertEqual(payload["source"], "FEED-C")
            self.assertEqual(payload["duration_ticks"], 15)
            main.fusion.clear_conflict("U-05")

    def test_repair_feed_endpoint_clears_conflicting_source(self):
        with TestClient(main.app) as client:
            self.assertEqual(client.post("/api/simulate/corrupt/U-05").status_code, 200)

            def feed_flagged(snapshot):
                return any(
                    item["universe_id"] == "U-05"
                    for item in snapshot.get("unreliable_readings", [])
                )

            flagged = wait_for(client, feed_flagged)
            self.assertIsNotNone(flagged, "unreliable feed was not shown in snapshot")

            response = client.post("/api/simulate/repair/U-05")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["status"], "feed repaired")

            def feed_repaired(snapshot):
                return not any(
                    item["universe_id"] == "U-05"
                    for item in snapshot.get("unreliable_readings", [])
                )

            self.assertIsNotNone(wait_for(client, feed_repaired), "feed issue did not clear")

    def test_collision_raises_alerts_and_stabilize_clears_them(self):
        with TestClient(main.app) as client:
            response = client.post("/api/simulate/collision/U-05")
            self.assertEqual(response.status_code, 200)
            self.assertGreater(len(response.json()["neighbours"]), 0)

            def strong_collision_alert(snapshot):
                return any(a["category"] == "Collision" and a["severity"] in ("Warning", "Critical")
                           for a in snapshot["alerts"])

            self.assertIsNotNone(wait_for(client, strong_collision_alert), "no Warning+ collision alert")

            self.assertEqual(client.post("/api/stabilize/U-05").status_code, 200)

            def calm_again(snapshot):
                return not any(a["category"] == "Collision" for a in snapshot["alerts"])

            self.assertIsNotNone(wait_for(client, calm_again), "alerts did not clear after Stabilize")


if __name__ == "__main__":
    unittest.main()