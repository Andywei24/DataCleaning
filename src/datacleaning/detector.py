from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]


class YoloDetector:
    def __init__(
        self,
        model_path: str,
        *,
        conf: float,
        iou: float,
        imgsz: int,
        device: str,
        batch: int,
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = _resolve_device(device)
        self.batch = batch

    def predict(self, images: Iterable[Path]) -> list[list[Detection]]:
        image_strings = [str(path) for path in images]
        if not image_strings:
            return []

        kwargs: dict[str, Any] = {
            "source": image_strings,
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "batch": self.batch,
            "verbose": False,
            "stream": False,
        }
        if self.device != "auto":
            kwargs["device"] = self.device

        results = self.model.predict(**kwargs)
        return [_result_to_detections(result) for result in results]


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _result_to_detections(result: Any) -> list[Detection]:
    names = getattr(result, "names", {}) or {}
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []

    detections: list[Detection] = []
    for box in boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())
        coords = tuple(float(value) for value in box.xyxy[0].tolist())
        detections.append(
            Detection(
                class_id=class_id,
                class_name=str(names.get(class_id, class_id)),
                confidence=confidence,
                xyxy=coords,  # type: ignore[arg-type]
            )
        )
    return detections
