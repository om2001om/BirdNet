from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fusion.model import FusionRiskModel
from src.utils.config import get_config_value, resolve_path
from src.utils.logging import get_logger


logger = get_logger(__name__)


def generate_synthetic_training_data(samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    formula = FusionRiskModel(model_path="/tmp/nonexistent-bird-fusion-formula-only.joblib")
    rows: list[list[float]] = []
    labels: list[int] = []
    target_high = samples // 2
    target_low = samples - target_high
    high_count = 0
    low_count = 0
    attempts = 0

    while (high_count < target_high or low_count < target_low) and attempts < samples * 200:
        attempts += 1
        want_high = high_count < target_high and (low_count >= target_low or rng.random() < 0.5)
        if want_high:
            bird_count = int(rng.integers(12, 45))
            wind = float(rng.uniform(15, 75))
            temporal = float(rng.uniform(0.55, 1.0))
            precipitation = float(rng.uniform(0, 60))
        else:
            bird_count = int(rng.integers(0, 12))
            wind = float(rng.uniform(0, 35))
            temporal = float(rng.uniform(0.0, 0.65))
            precipitation = float(rng.uniform(0, 20))
        visibility = float(np.clip(1 - precipitation / 60 + rng.normal(0, 0.08), 0, 1))

        weather = {
            "wind_speed": wind,
            "precipitation": precipitation,
            "visibility_proxy": visibility,
        }
        temporal_features = {"temporal_score": temporal}
        vector = formula._feature_vector(bird_count, weather, temporal_features)
        score = formula.predict(bird_count, weather, temporal_features).risk_score
        label = 1 if score >= 0.70 else 0
        if label == 1 and high_count < target_high:
            rows.append(vector)
            labels.append(label)
            high_count += 1
        elif label == 0 and low_count < target_low:
            rows.append(vector)
            labels.append(label)
            low_count += 1

    if high_count == 0 or low_count == 0:
        raise RuntimeError("Could not generate both high and low synthetic fusion classes")
    return np.array(rows), np.array(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train lightweight fusion risk model")
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=get_config_value("project.random_seed", 42))
    args = parser.parse_args()

    x, y = generate_synthetic_training_data(args.samples, args.seed)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=args.seed, stratify=y
    )
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(24, 12),
                    max_iter=350,
                    random_state=args.seed,
                    early_stopping=True,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    report = classification_report(y_test, model.predict(x_test), zero_division=0)
    output = resolve_path(get_config_value("paths.fusion_model"))
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    logger.info("Saved fusion model to %s", output)
    print(report)


if __name__ == "__main__":
    main()
