from __future__ import annotations

from typing import Annotated

from fastapi import FastAPI, File, Form, UploadFile

from src.api.schemas import HealthResponse, ManualPredictionRequest, PredictionResponse
from src.fusion.pipeline import RiskPredictionPipeline
from src.utils.config import get_config_value


app = FastAPI(
    title=get_config_value("project.name", "Multi-Modal Bird Strike Risk Prediction System"),
    version="0.1.0",
)
pipeline = RiskPredictionPipeline()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="bird-strike-risk-api",
        weather_loaded=not pipeline.weather_store.frame.empty,
        temporal_loaded=not pipeline.temporal_store.frame.empty,
        fusion_model_loaded=pipeline.fusion_model.model is not None,
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    image: Annotated[UploadFile | None, File()] = None,
    bird_count: Annotated[int | None, Form(ge=0)] = None,
    timestamp: Annotated[str | None, Form()] = None,
    latitude: Annotated[float | None, Form(ge=-90, le=90)] = None,
    longitude: Annotated[float | None, Form(ge=-180, le=180)] = None,
    location_name: Annotated[str | None, Form()] = None,
) -> PredictionResponse:
    image_bytes = await image.read() if image is not None else None
    result = pipeline.predict(
        timestamp=timestamp,
        latitude=latitude,
        longitude=longitude,
        location_name=location_name,
        bird_count=bird_count,
        image=image_bytes,
    )
    return PredictionResponse(**result.to_dict())


@app.post("/predict/json", response_model=PredictionResponse)
def predict_json(payload: ManualPredictionRequest) -> PredictionResponse:
    result = pipeline.predict(**payload.model_dump())
    return PredictionResponse(**result.to_dict())
