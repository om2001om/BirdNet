from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.vision.detector import BirdDetector


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLOv8 bird detection on an image")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--output", default=None, help="Optional annotated output path")
    args = parser.parse_args()

    detector = BirdDetector()
    frame = detector.load_image(args.image)
    result = detector.detect(frame)
    print(result.to_dict())

    output = Path(args.output) if args.output else Path(args.image).with_name(
        f"{Path(args.image).stem}_detections{Path(args.image).suffix}"
    )
    annotated = detector.annotate(frame, result)
    cv2.imwrite(str(output), annotated)
    print(f"Annotated image written to {output}")


if __name__ == "__main__":
    main()
