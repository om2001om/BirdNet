from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.config import get_config_value
from src.utils.device import select_torch_device
from src.utils.logging import get_logger


logger = get_logger(__name__)


def _cv2():
    try:
        import cv2

        return cv2
    except Exception as exc:
        raise RuntimeError("OpenCV is required for image/video inference. Install opencv-python.") from exc


@dataclass(frozen=True)
class DetectionBox:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    label: str = "bird"

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


@dataclass(frozen=True)
class VisionResult:
    bird_count: int
    boxes: list[DetectionBox]
    model_source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "bird_count": self.bird_count,
            "boxes": [box.to_dict() for box in self.boxes],
            "model_source": self.model_source,
        }


class BirdDetector:
    def __init__(self, model_name: str | None = None, confidence_threshold: float | None = None):
        self.model_name = model_name or get_config_value("vision.yolo_model", "yolov8n.pt")
        self.confidence_threshold = float(
            confidence_threshold
            if confidence_threshold is not None
            else get_config_value("vision.confidence_threshold", 0.25)
        )
        self.device = select_torch_device()
        self.model = self._load_yolo()

    def detect(self, image: str | Path | np.ndarray | bytes) -> VisionResult:
        frame = self.load_image(image)
        if self.model is None:
            logger.warning("YOLO unavailable; returning zero detections")
            return VisionResult(bird_count=0, boxes=[], model_source="unavailable")

        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            imgsz=int(get_config_value("vision.image_size", 640)),
            device=self.device,
            verbose=False,
        )
        boxes: list[DetectionBox] = []
        for result in results:
            names = getattr(result, "names", {})
            for box in getattr(result, "boxes", []):
                cls_id = int(box.cls.item())
                label = str(names.get(cls_id, cls_id)).lower()
                if label != "bird":
                    continue
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                confidence = float(box.conf.item())
                boxes.append(DetectionBox(x1, y1, x2, y2, confidence))

        return VisionResult(bird_count=len(boxes), boxes=boxes, model_source=self.model_name)

    @staticmethod
    def load_image(image: str | Path | np.ndarray | bytes) -> np.ndarray:
        cv2 = _cv2()
        if isinstance(image, np.ndarray):
            return image
        if isinstance(image, bytes):
            arr = np.frombuffer(image, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("Could not decode image bytes")
            return frame
        path = Path(image)
        frame = cv2.imread(str(path))
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return frame

    @staticmethod
    def annotate(frame: np.ndarray, result: VisionResult) -> np.ndarray:
        cv2 = _cv2()
        annotated = frame.copy()
        for box in result.boxes:
            p1 = (int(box.x1), int(box.y1))
            p2 = (int(box.x2), int(box.y2))
            cv2.rectangle(annotated, p1, p2, (0, 200, 0), 2)
            cv2.putText(
                annotated,
                f"bird {box.confidence:.2f}",
                (p1[0], max(p1[1] - 8, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 200, 0),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            annotated,
            f"Birds: {result.bird_count}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (20, 20, 255),
            2,
            cv2.LINE_AA,
        )
        return annotated

    def _load_yolo(self) -> Any | None:
        try:
            from ultralytics import YOLO

            logger.info("Loading YOLO model %s on %s", self.model_name, self.device)
            return YOLO(self.model_name)
        except Exception as exc:
            logger.warning("YOLO could not be loaded: %s", exc)
            return None
