# Multi-Modal Bird Strike Risk Prediction System

An end-to-end MVP that simulates an AI-powered aviation wildlife hazard platform. It combines vision-based bird counts, weather conditions, and temporal bird observation patterns into a bird strike risk score served through FastAPI and displayed in Streamlit.

This is a research/demo prototype, not an aviation-certified safety system.

## Architecture

```text
                 +---------------------+
Image / Video -> | Vision Module       | -> bird_count, boxes
                 | YOLOv8 bird filter  |
                 +----------+----------+
                            |
                            v
+----------------+   +------+-------+   +----------------+
| Weather Data   |-> | Fusion Model | <-| eBird Activity |
| Meteostat CSV  |   | Formula/MLP  |   | temporal score |
+----------------+   +------+-------+   +----------------+
                            |
                            v
                  risk_score, LOW/MEDIUM/HIGH
                            |
               +------------+-------------+
               |                          |
         FastAPI /predict          Streamlit Dashboard
```

## Project Structure

```text
data/
models/
  vision/
  fusion/
src/
  vision/
  weather/
  temporal/
  fusion/
  api/
  utils/
app/
  streamlit_app.py
scripts/
  prepare_data.py
  train_vision.py
  train_fusion.py
main.py
config.yaml
requirements.txt
README.md
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The local dataset archives are expected at:

```text
../Multi-Modal Bird Strike Risk Prediction System using Vision + Temporal Data/archive.zip
../Multi-Modal Bird Strike Risk Prediction System using Vision + Temporal Data/metostat-weather-data.zip
../Multi-Modal Bird Strike Risk Prediction System using Vision + Temporal Data/eBird Indian Birds Observations.zip
```

These paths can be changed in `config.yaml`.

## Prepare Sample Data

The full archives are large, so the default flow creates sampled extracts:

```bash
python scripts/prepare_data.py --sample
```

Outputs:

```text
data/bird_train/
data/weather/weather_sample.csv
data/ebird/ebird_sample.csv
```

You can increase sample size:

```bash
python scripts/prepare_data.py --max-classes 25 --max-images-per-class 50 --weather-rows 150000 --ebird-rows 250000
```

## Train Models

Train the optional fusion MLP:

```bash
python scripts/train_fusion.py
```

Train the optional vision classifier on sampled iNaturalist class folders:

```bash
python scripts/train_vision.py --epochs 3
```

The production path for bird counting uses pretrained YOLOv8 (`yolov8n.pt`) and filters detections to the `bird` class. Training the classifier is included to satisfy the separate training/inference structure and to support experimentation.

Device selection prefers CUDA, then Apple MPS, then CPU. Batch size defaults are adjusted automatically by device.

## Run API

```bash
uvicorn src.api.main:app --reload --host 127.0.0.1 --port 8000
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Manual count prediction:

```bash
curl -X POST http://127.0.0.1:8000/predict/json \
  -H "Content-Type: application/json" \
  -d '{
    "bird_count": 6,
    "timestamp": "2024-07-01T07:30:00",
    "latitude": 19.0896,
    "longitude": 72.8656,
    "location_name": "Mumbai Airport"
  }'
```

Image prediction:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -F "image=@sample.jpg" \
  -F "timestamp=2024-07-01T07:30:00" \
  -F "latitude=19.0896" \
  -F "longitude=72.8656" \
  -F "location_name=Mumbai Airport"
```

## Run Dashboard

```bash
streamlit run app/streamlit_app.py
```

The dashboard supports:

- Local manual-count prediction without starting the API
- API-backed image/count prediction
- Weather feature display
- Temporal activity display
- Numeric and colored risk indicator
- Bird count and risk history charts

## Run Simulation

Manual simulation:

```bash
python main.py --mode manual --bird-count 8
```

Image simulation:

```bash
python main.py --mode image --source path/to/frame.jpg
```

Webcam/video simulation:

```bash
python main.py --mode video --source webcam
python main.py --mode video --source path/to/video.mp4
```

Press `q` to exit the OpenCV video window.

## Sample Output

```json
{
  "timestamp": "2024-07-01T07:30:00",
  "latitude": 19.0896,
  "longitude": 72.8656,
  "location_name": "Mumbai Airport",
  "bird_count": 6,
  "weather_features": {
    "temperature": 28.4,
    "wind_speed": 14.2,
    "pressure": 1008.6,
    "precipitation": 2.0,
    "visibility_proxy": 0.96,
    "station": "43003",
    "source": "date_match"
  },
  "temporal_features": {
    "temporal_score": 0.78,
    "seasonality_score": 0.86,
    "hour_activity_score": 0.58,
    "expected_daily_count": 4.2,
    "source": "local"
  },
  "risk_score": 0.48,
  "risk_level": "MEDIUM",
  "fusion_model_source": "weighted_formula"
}
```

If the risk level is `HIGH`, the pipeline logs and prints an alert:

```text
ALERT: HIGH bird strike risk (0.82)
```

## Tests

```bash
pytest
```

The default tests cover weather lookup, temporal aggregation, fusion thresholds, and the manual-count pipeline without requiring YOLO weights or large datasets.
