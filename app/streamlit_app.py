from __future__ import annotations

import io
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fusion.pipeline import RiskPredictionPipeline
from src.utils.config import get_config_value


st.set_page_config(page_title="Bird Strike Risk", layout="wide")


@st.cache_resource
def local_pipeline() -> RiskPredictionPipeline:
    return RiskPredictionPipeline()


def risk_color(level: str) -> str:
    return {"LOW": "#1f8f4d", "MEDIUM": "#b7791f", "HIGH": "#c53030"}.get(level, "#444")


def call_api(
    api_url: str,
    timestamp: str,
    latitude: float,
    longitude: float,
    location_name: str,
    bird_count: int | None,
    uploaded_file,
) -> dict:
    files = {}
    data = {
        "timestamp": timestamp,
        "latitude": str(latitude),
        "longitude": str(longitude),
        "location_name": location_name,
    }
    if bird_count is not None:
        data["bird_count"] = str(bird_count)
    if uploaded_file is not None:
        files["image"] = (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)
    response = requests.post(f"{api_url.rstrip('/')}/predict", data=data, files=files, timeout=60)
    response.raise_for_status()
    return response.json()


def local_predict(
    timestamp: str,
    latitude: float,
    longitude: float,
    location_name: str,
    bird_count: int,
) -> dict:
    return local_pipeline().predict(
        timestamp=timestamp,
        latitude=latitude,
        longitude=longitude,
        location_name=location_name,
        bird_count=bird_count,
    ).to_dict()


st.title("Multi-Modal Bird Strike Risk Prediction System")

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Input")
    mode = st.radio("Prediction mode", ["Local manual count", "API image/count"], index=0)
    api_url = st.text_input("API URL", "http://127.0.0.1:8000")
    location_name = st.text_input(
        "Location", get_config_value("simulation.default_location_name", "Mumbai Airport")
    )
    latitude = st.number_input(
        "Latitude",
        min_value=-90.0,
        max_value=90.0,
        value=float(get_config_value("simulation.default_latitude", 19.0896)),
        format="%.6f",
    )
    longitude = st.number_input(
        "Longitude",
        min_value=-180.0,
        max_value=180.0,
        value=float(get_config_value("simulation.default_longitude", 72.8656)),
        format="%.6f",
    )
    timestamp_value = st.datetime_input("Timestamp", value=datetime.now())
    manual_count = st.slider("Manual bird count", 0, 50, 3)
    uploaded_file = st.file_uploader("Image frame", type=["jpg", "jpeg", "png"])
    run = st.button("Predict", type="primary")

left, right = st.columns([1.2, 1])

with left:
    st.subheader("Frame")
    if uploaded_file is not None:
        image = Image.open(io.BytesIO(uploaded_file.getvalue()))
        st.image(image, use_container_width=True)
    else:
        st.info("Upload an image frame or use manual bird count.")

with right:
    st.subheader("Risk")
    if run:
        ts = timestamp_value.isoformat()
        try:
            if mode == "API image/count":
                result = call_api(
                    api_url,
                    ts,
                    latitude,
                    longitude,
                    location_name,
                    None if uploaded_file is not None else manual_count,
                    uploaded_file,
                )
            else:
                result = local_predict(ts, latitude, longitude, location_name, manual_count)

            st.session_state.history.append(
                {
                    "timestamp": result["timestamp"],
                    "bird_count": result["bird_count"],
                    "risk_score": result["risk_score"],
                    "risk_level": result["risk_level"],
                    "wind_speed": result["weather_features"].get("wind_speed"),
                    "temperature": result["weather_features"].get("temperature"),
                    "temporal_score": result["temporal_features"].get("temporal_score"),
                }
            )
            color = risk_color(result["risk_level"])
            st.markdown(
                f"""
                <div style="border:1px solid #ddd;padding:16px;border-radius:8px">
                  <div style="font-size:18px">Risk level</div>
                  <div style="font-size:42px;font-weight:700;color:{color}">{result["risk_level"]}</div>
                  <div style="font-size:24px">Score: {result["risk_score"]:.2f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.metric("Bird count", result["bird_count"])
            st.write("Weather", result["weather_features"])
            st.write("Temporal activity", result["temporal_features"])
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

history = pd.DataFrame(st.session_state.history)
if not history.empty:
    st.subheader("Risk History")
    chart_data = history[["timestamp", "risk_score", "bird_count"]].copy()
    chart_data["timestamp"] = pd.to_datetime(chart_data["timestamp"], errors="coerce")
    chart_data = chart_data.set_index("timestamp")
    st.line_chart(chart_data)

    st.subheader("Recent Predictions")
    st.dataframe(history.tail(20), use_container_width=True)
