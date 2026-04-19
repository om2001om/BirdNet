from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from src.fusion.model import FusionRiskModel
from src.temporal.activity import BirdActivityStore
from src.utils.logging import get_logger
from src.vision.detector import BirdDetector
from src.weather.features import WeatherFeatureStore


logger = get_logger(__name__)


@dataclass(frozen=True)
class PipelinePrediction:
    timestamp: str
    latitude: float | None
    longitude: float | None
    location_name: str | None
    bird_count: int
    weather_features: dict[str, Any]
    temporal_features: dict[str, Any]
    risk_score: float
    risk_level: str
    vision: dict[str, Any]
    fusion_model_source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RiskPredictionPipeline:
    def __init__(
        self,
        detector: BirdDetector | None = None,
        weather_store: WeatherFeatureStore | None = None,
        temporal_store: BirdActivityStore | None = None,
        fusion_model: FusionRiskModel | None = None,
    ) -> None:
        self.detector = detector
        self.weather_store = weather_store or WeatherFeatureStore()
        self.temporal_store = temporal_store or BirdActivityStore()
        self.fusion_model = fusion_model or FusionRiskModel()

    def predict(
        self,
        timestamp: str | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        location_name: str | None = None,
        bird_count: int | None = None,
        image: bytes | None = None,
    ) -> PipelinePrediction:
        ts = timestamp or pd.Timestamp.utcnow().isoformat()
        vision_payload: dict[str, Any] = {"model_source": "manual", "boxes": []}

        if bird_count is None:
            if image is None:
                bird_count = 0
                vision_payload["model_source"] = "none"
            else:
                if self.detector is None:
                    self.detector = BirdDetector()
                vision_result = self.detector.detect(image)
                bird_count = vision_result.bird_count
                vision_payload = vision_result.to_dict()

        weather = self.weather_store.get_weather_features(ts, latitude, longitude).to_dict()
        temporal = self.temporal_store.get_temporal_features(ts, latitude, longitude).to_dict()
        risk = self.fusion_model.predict(bird_count, weather, temporal)

        if risk.risk_level == "HIGH":
            logger.warning(
                "HIGH bird strike risk: score=%s count=%s location=%s",
                risk.risk_score,
                bird_count,
                location_name or f"{latitude},{longitude}",
            )
            print(f"ALERT: HIGH bird strike risk ({risk.risk_score})")

        return PipelinePrediction(
            timestamp=ts,
            latitude=latitude,
            longitude=longitude,
            location_name=location_name,
            bird_count=int(bird_count),
            weather_features=weather,
            temporal_features=temporal,
            risk_score=risk.risk_score,
            risk_level=risk.risk_level,
            vision=vision_payload,
            fusion_model_source=risk.model_source,
        )
