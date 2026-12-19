"""Proximity-based collision-risk heuristic for the simulated universe grid."""

from itertools import combinations
from math import hypot


def assess_collision_risks(
    universes: list[dict],
    collision_distance: float = 1.75,
) -> list[dict]:
    """Estimate risk for nearby pairs using proximity and instability.

    This is a transparent hackathon heuristic, not a physical collision model.
    """
    if collision_distance <= 0:
        raise ValueError("collision_distance must be positive.")

    risks = []
    for first, second in combinations(universes, 2):
        distance = hypot(
            first["position_x"] - second["position_x"],
            first["position_y"] - second["position_y"],
        )
        if distance > collision_distance:
            continue

        instability_a = 1.0 - first["stability_score"] / 100.0
        instability_b = 1.0 - second["stability_score"] / 100.0
        mean_instability = (instability_a + instability_b) / 2.0
        peak_instability = max(instability_a, instability_b)
        proximity = max(0.0, 1.0 - distance / collision_distance)

        risk_score = min(
            100.0,
            proximity * (0.65 * peak_instability + 0.35 * mean_instability) * 180.0,
        )
        risk_score = round(risk_score, 2)

        if risk_score < 10:
            continue
        if risk_score >= 65:
            severity = "Critical"
        elif risk_score >= 35:
            severity = "Warning"
        else:
            severity = "Watch"

        risks.append(
            {
                "universe_a": first["universe_id"],
                "universe_b": second["universe_id"],
                "distance": round(distance, 3),
                "risk_score": risk_score,
                "severity": severity,
            }
        )

    return sorted(risks, key=lambda item: item["risk_score"], reverse=True)
