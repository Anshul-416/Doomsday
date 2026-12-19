"""Shared contract. Everyone imports from here, nobody edits it without telling the group."""
from typing import TypedDict

from pydantic import BaseModel

FEATURES = ("energy", "flux", "curvature", "entropy", "boundary")

# nominal (mean, std) per feature, only used by the stand-in modules in stubs/
NOMINAL = {
    "energy": (8.0, 0.6),
    "flux": (0.6, 0.08),
    "curvature": (1.9, 0.25),
    "entropy": (4.1, 0.4),
    "boundary": (0.77, 0.06),
}

# pair risk -> severity tier
WATCH, WARNING, CRITICAL = 0.35, 0.55, 0.75
_RANK = {"Nominal": 0, "Watch": 1, "Warning": 2, "Critical": 3}


def severity_for(risk: float) -> str:
    if risk >= CRITICAL:
        return "Critical"
    if risk >= WARNING:
        return "Warning"
    if risk >= WATCH:
        return "Watch"
    return "Nominal"


def rank(sev: str) -> int:
    return _RANK.get(sev, 0)


# A: simulator.next_tick() -> list[Reading]
class Reading(TypedDict):
    universe_id: str
    t: int
    energy: float
    flux: float
    curvature: float
    entropy: float
    boundary: float


# B: models.score_tick(readings) -> dict[str, Score]
class Score(TypedDict):
    stability: float  # 0-100, higher is safer
    anomaly: float    # 0-1


# C: collision.assess_risk(scores) -> {"alerts": [PairAlert, ...]}
class PairAlert(TypedDict):
    pair: list
    risk: float
    severity: str


class CollisionRequest(BaseModel):
    universe_id: str | None = None
