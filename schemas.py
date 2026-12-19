"""schemas.py - shared contract for the Stark Protocol team."""

N_UNIVERSES = 30
FEATURES = ["energy", "flux", "curvature", "entropy", "boundary"]
NEIGHBOR_RADIUS = 3.0
SEVERITY_LEVELS = ["Normal", "Watch", "Warning", "Critical"]

# Keep these interfaces stable across team members:
# A: simulator.next_tick() -> list[dict]
# B: models.score_tick(readings) -> {uid: {"stability": 0-100, "anomaly": 0-1}}
# C: collision.assess_risk(scores) -> {"alerts": [{"pair": [uid, uid], "risk": 0-1, "severity": str}]}
# C: collision.apply_stabilizer(uid) -> None
# D: main.py calls these modules in order and streams the combined result.
