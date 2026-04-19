from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import get_config_value, resolve_path
from src.utils.logging import get_logger


logger = get_logger(__name__)


@dataclass(frozen=True)
class TemporalFeatures:
    temporal_score: float
    seasonality_score: float
    hour_activity_score: float
    expected_daily_count: float
    source: str

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


class BirdActivityStore:
    def __init__(self, csv_path: str | Path | None = None) -> None:
        self.csv_path = resolve_path(csv_path or get_config_value("paths.ebird_csv"))
        self.frame = self._load()
        self.monthly = self._monthly_profile()

    def _load(self) -> pd.DataFrame:
        if not self.csv_path.exists():
            logger.warning("eBird CSV not found at %s; using temporal defaults", self.csv_path)
            return pd.DataFrame()

        df = pd.read_csv(self.csv_path)
        if "eventDate" not in df.columns:
            return pd.DataFrame()

        df["event_ts"] = pd.to_datetime(df["eventDate"], errors="coerce", utc=True)
        df["count"] = pd.to_numeric(df.get("individualCount", 1), errors="coerce").fillna(1)
        df.loc[df["count"] <= 0, "count"] = 1
        df["month"] = df["event_ts"].dt.month
        df["hour"] = df["event_ts"].dt.hour.fillna(0).astype(int)

        for col in ["decimalLatitude", "decimalLongitude"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        return df.dropna(subset=["event_ts"]).reset_index(drop=True)

    def _monthly_profile(self) -> pd.Series:
        if self.frame.empty:
            return pd.Series(dtype=float)
        monthly = self.frame.groupby("month")["count"].sum()
        max_count = float(monthly.max()) if not monthly.empty else 1.0
        return monthly / max(max_count, 1.0)

    def get_temporal_features(
        self,
        timestamp: str | pd.Timestamp,
        latitude: float | None = None,
        longitude: float | None = None,
    ) -> TemporalFeatures:
        if self.frame.empty:
            return self._default_features(timestamp)

        ts = pd.to_datetime(timestamp, errors="coerce")
        if pd.isna(ts):
            ts = pd.Timestamp.utcnow()
        month = int(ts.month)
        hour = int(ts.hour)

        local = self._local_subset(latitude, longitude)
        source = "local" if len(local) >= 20 else "global"
        subset = local if source == "local" else self.frame

        month_counts = subset.groupby("month")["count"].sum()
        max_month = float(month_counts.max()) if not month_counts.empty else 1.0
        seasonality = float(month_counts.get(month, 0.0) / max(max_month, 1.0))

        hour_score = self._hour_activity(hour)
        expected_daily_count = float(subset["count"].mean()) if not subset.empty else 1.0
        temporal_score = float(np.clip(0.72 * seasonality + 0.28 * hour_score, 0.0, 1.0))

        return TemporalFeatures(
            temporal_score=temporal_score,
            seasonality_score=float(np.clip(seasonality, 0.0, 1.0)),
            hour_activity_score=hour_score,
            expected_daily_count=expected_daily_count,
            source=source,
        )

    def _local_subset(self, latitude: float | None, longitude: float | None) -> pd.DataFrame:
        if latitude is None or longitude is None:
            return pd.DataFrame()
        required = {"decimalLatitude", "decimalLongitude"}
        if not required.issubset(self.frame.columns):
            return pd.DataFrame()
        distances = (self.frame["decimalLatitude"] - latitude) ** 2 + (
            self.frame["decimalLongitude"] - longitude
        ) ** 2
        return self.frame[distances <= 1.0]

    @staticmethod
    def _hour_activity(hour: int) -> float:
        morning_peak = np.exp(-((hour - 7) ** 2) / 18)
        evening_peak = np.exp(-((hour - 17) ** 2) / 24)
        return float(np.clip(max(morning_peak, evening_peak), 0.05, 1.0))

    def _default_features(self, timestamp: str | pd.Timestamp) -> TemporalFeatures:
        ts = pd.to_datetime(timestamp, errors="coerce")
        hour = int(ts.hour) if pd.notna(ts) else 12
        hour_score = self._hour_activity(hour)
        return TemporalFeatures(
            temporal_score=hour_score * 0.45,
            seasonality_score=0.45,
            hour_activity_score=hour_score,
            expected_daily_count=1.0,
            source="default",
        )
