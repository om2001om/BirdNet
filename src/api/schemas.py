from __future__ import annotations

from pydantic import BaseModel, Field


class ManualPredictionRequest(BaseModel):
    bird_count: int | None = Field(default=None, ge=0)
    timestamp: str | None = None
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    location_name: str | None = None


class HealthResponse(BaseModel):
    status: str
    service: str
    weather_loaded: bool
    temporal_loaded: bool
    fusion_model_loaded: bool


class PredictionResponse(BaseModel):
    timestamp: str
    latitude: float | None
    longitude: float | None
    location_name: str | None
    bird_count: int
    weather_features: dict
    temporal_features: dict
    risk_score: float
    risk_level: str
    vision: dict
    fusion_model_source: str
