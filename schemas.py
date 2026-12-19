"""Shared data contract for Stark Protocol.

Keep these field names stable across the simulator, model, API, and dashboard.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


Severity = Literal["Stable", "Watch", "Warning", "Critical"]


class TelemetryReading(BaseModel):
    universe_id: str
    timestamp: datetime
    energy: float = Field(ge=0, le=10)
    flux: float = Field(ge=0, le=10)
    curvature: float = Field(ge=0, le=5)
    entropy: float = Field(ge=0, le=10)
    boundary_thickness: float = Field(ge=0, le=2)
    position_x: int = Field(ge=0)
    position_y: int = Field(ge=0)


class UniverseStatus(TelemetryReading):
    stability_score: float = Field(ge=0, le=100)
    anomaly_score: float = Field(ge=0, le=1)
    is_anomaly: bool
    status: Severity


class CollisionRisk(BaseModel):
    universe_a: str
    universe_b: str
    distance: float
    risk_score: float = Field(ge=0, le=100)
    severity: Literal["Watch", "Warning", "Critical"]


class AlertEvent(BaseModel):
    alert_id: str
    timestamp: datetime
    severity: Literal["Watch", "Warning", "Critical"]
    category: Literal["Anomaly", "Collision"]
    message: str


class SystemSnapshot(BaseModel):
    timestamp: datetime
    tick: int
    summary: dict
    universes: list[UniverseStatus]
    collision_risks: list[CollisionRisk]
    alerts: list[AlertEvent]
