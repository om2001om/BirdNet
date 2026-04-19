from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src.fusion.pipeline import RiskPredictionPipeline
from src.utils.config import get_config_value
from src.vision.detector import BirdDetector


def run_manual(args: argparse.Namespace) -> None:
    pipeline = RiskPredictionPipeline()
    result = pipeline.predict(
        timestamp=args.timestamp or pd.Timestamp.utcnow().isoformat(),
        latitude=args.latitude,
        longitude=args.longitude,
        location_name=args.location_name,
        bird_count=args.bird_count,
    )
    print(result.to_dict())


def run_video(args: argparse.Namespace) -> None:
    import cv2

    detector = BirdDetector()
    pipeline = RiskPredictionPipeline(detector=detector)
    source: int | str = 0 if args.source == "webcam" else args.source
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    interval = float(get_config_value("simulation.frame_interval_seconds", 1.0))
    last_processed = 0.0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            now = time.time()
            if now - last_processed < interval:
                cv2.imshow("Bird Strike Risk Simulation", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue
            last_processed = now

            vision = detector.detect(frame)
            result = pipeline.predict(
                timestamp=args.timestamp or pd.Timestamp.utcnow().isoformat(),
                latitude=args.latitude,
                longitude=args.longitude,
                location_name=args.location_name,
                bird_count=vision.bird_count,
            )
            annotated = detector.annotate(frame, vision)
            cv2.putText(
                annotated,
                f"Risk: {result.risk_level} {result.risk_score:.2f}",
                (12, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255) if result.risk_level == "HIGH" else (0, 180, 180),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Bird Strike Risk Simulation", annotated)
            print(result.to_dict())
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


def run_image(args: argparse.Namespace) -> None:
    import cv2

    detector = BirdDetector()
    pipeline = RiskPredictionPipeline(detector=detector)
    image_path = Path(args.source)
    frame = detector.load_image(image_path)
    vision = detector.detect(frame)
    result = pipeline.predict(
        timestamp=args.timestamp or pd.Timestamp.utcnow().isoformat(),
        latitude=args.latitude,
        longitude=args.longitude,
        location_name=args.location_name,
        bird_count=vision.bird_count,
    )
    annotated = detector.annotate(frame, vision)
    output = image_path.with_name(f"{image_path.stem}_annotated{image_path.suffix}")
    cv2.imwrite(str(output), annotated)
    print(result.to_dict())
    print(f"Annotated image written to {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bird strike risk prediction simulation")
    parser.add_argument("--mode", choices=["manual", "image", "video"], default="manual")
    parser.add_argument("--source", default="webcam", help="Image/video path or 'webcam'")
    parser.add_argument("--bird-count", type=int, default=3)
    parser.add_argument(
        "--latitude",
        type=float,
        default=float(get_config_value("simulation.default_latitude", 19.0896)),
    )
    parser.add_argument(
        "--longitude",
        type=float,
        default=float(get_config_value("simulation.default_longitude", 72.8656)),
    )
    parser.add_argument(
        "--location-name",
        default=get_config_value("simulation.default_location_name", "Mumbai Airport"),
    )
    parser.add_argument("--timestamp", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.mode == "manual":
        run_manual(cli_args)
    elif cli_args.mode == "image":
        run_image(cli_args)
    else:
        run_video(cli_args)
