from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.utils.config import get_config_value, resolve_path
from src.utils.logging import get_logger


logger = get_logger(__name__)


@dataclass(frozen=True)
class RiskPrediction:
    risk_score: float
    risk_level: str
    model_source: str

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


class FusionRiskModel:
    feature_order = [
        "bird_count_norm",
        "wind_speed_norm",
        "temporal_score",
        "precipitation_norm",
        "low_visibility",
    ]

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.model_path = resolve_path(model_path or get_config_value("paths.fusion_model"))
        self.model = self._load_model()
        self.weights = get_config_value("fusion.weights", {})
        self.norm = get_config_value("fusion.normalization", {})
        self.thresholds = get_config_value("fusion.thresholds", {})

    def predict(
        self,
        bird_count: int | float,
        weather_features: dict[str, Any],
        temporal_features: dict[str, Any],
    ) -> RiskPrediction:
        vector = self._feature_vector(bird_count, weather_features, temporal_features)
        if self.model is not None:
            try:
                score = float(self.model.predict_proba([vector])[0][1])
                return self._format(score, "trained_mlp")
            except Exception as exc:
                logger.warning("Fusion model failed; falling back to formula: %s", exc)

        values = dict(zip(self.feature_order, vector, strict=True))
        score = (
            self.weights.get("bird_count", 0.45) * values["bird_count_norm"]
            + self.weights.get("wind_speed", 0.18) * values["wind_speed_norm"]
            + self.weights.get("temporal_score", 0.27) * values["temporal_score"]
            + self.weights.get("precipitation", 0.05) * values["precipitation_norm"]
            + self.weights.get("visibility_proxy", 0.05) * values["low_visibility"]
        )
        return self._format(float(np.clip(score, 0.0, 1.0)), "weighted_formula")

    def _feature_vector(
        self,
        bird_count: int | float,
        weather_features: dict[str, Any],
        temporal_features: dict[str, Any],
    ) -> list[float]:
        bird_max = float(self.norm.get("bird_count_max", 20))
        wind_max = float(self.norm.get("wind_speed_max", 60))
        prcp_max = float(self.norm.get("precipitation_max", 50))

        bird_count_norm = np.clip(float(bird_count) / max(bird_max, 1.0), 0.0, 1.0)
        wind_speed_norm = np.clip(
            float(weather_features.get("wind_speed", 0.0)) / max(wind_max, 1.0), 0.0, 1.0
        )
        temporal_score = np.clip(float(temporal_features.get("temporal_score", 0.0)), 0.0, 1.0)
        precipitation_norm = np.clip(
            float(weather_features.get("precipitation", 0.0)) / max(prcp_max, 1.0),
            0.0,
            1.0,
        )
        low_visibility = 1.0 - np.clip(
            float(weather_features.get("visibility_proxy", 1.0)), 0.0, 1.0
        )
        return [
            float(bird_count_norm),
            float(wind_speed_norm),
            float(temporal_score),
            float(precipitation_norm),
            float(low_visibility),
        ]

    def _format(self, score: float, source: str) -> RiskPrediction:
        high = float(self.thresholds.get("high", 0.70))
        medium = float(self.thresholds.get("medium", 0.35))
        if score >= high:
            level = "HIGH"
        elif score >= medium:
            level = "MEDIUM"
        else:
            level = "LOW"
        return RiskPrediction(risk_score=round(score, 4), risk_level=level, model_source=source)

    def _load_model(self) -> Any | None:
        use_model = bool(get_config_value("fusion.use_trained_model_if_available", True))
        if not use_model or not self.model_path.exists():
            return None
        try:
            return joblib.load(self.model_path)
        except Exception as exc:
            logger.warning("Could not load fusion model %s: %s", self.model_path, exc)
            return None
