from __future__ import annotations

import csv
import json
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import yaml
from tqdm import tqdm

from datacleaning.config import PipelineConfig
from datacleaning.dataset import DatasetImage, load_yolo_images
from datacleaning.detector import Detection, YoloDetector


class Detector(Protocol):
    device: str

    def predict(self, images: list[Path]) -> list[list[Detection]]:
        ...


@dataclass(frozen=True)
class ImageResult:
    image: DatasetImage
    detections: list[Detection]
    ball_detections: list[Detection]
    status: str
    reason: str
    copied_path: Path | None

    @property
    def max_confidence(self) -> float | None:
        if not self.ball_detections:
            return None
        return max(detection.confidence for detection in self.ball_detections)


def run_pipeline(
    data_yaml: Path,
    output_dir: Path,
    config: PipelineConfig,
    detector: Detector | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    images = load_yolo_images(data_yaml, config.splits)
    active_detector = detector or YoloDetector(
        config.model,
        conf=config.conf,
        iou=config.iou,
        imgsz=config.imgsz,
        device=config.device,
        batch=config.batch,
    )

    results: list[ImageResult] = []
    for start in tqdm(range(0, len(images), config.batch), desc="Detecting", unit="batch"):
        batch = images[start : start + config.batch]
        predictions = active_detector.predict([item.path for item in batch])
        if len(predictions) != len(batch):
            raise RuntimeError(
                f"Detector returned {len(predictions)} predictions for {len(batch)} images"
            )
        for item, detections in zip(batch, predictions):
            results.append(_evaluate_image(item, detections, output_dir, config))

    _write_reports(results, output_dir, data_yaml, config, getattr(active_detector, "device", "unknown"))
    summary = _build_summary(results)
    print(_format_summary(summary))
    return summary


def _evaluate_image(
    image: DatasetImage,
    detections: list[Detection],
    output_dir: Path,
    config: PipelineConfig,
) -> ImageResult:
    ball_detections = [
        detection
        for detection in detections
        if detection.class_name == config.class_name or detection.class_id == config.class_id
    ]
    ball_count = len(ball_detections)
    if ball_count == config.expected_count:
        return ImageResult(image, detections, ball_detections, "passed", "expected_count", None)

    reason = "no_ball" if ball_count == 0 else "multiple_balls"
    copied_path = None
    if config.copy_failed_images:
        copied_path = _copy_failed_image(image, output_dir)
    return ImageResult(image, detections, ball_detections, "failed", reason, copied_path)


def _copy_failed_image(image: DatasetImage, output_dir: Path) -> Path:
    destination = output_dir / "images" / image.split / image.relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination = _deduplicate_path(destination)
    shutil.copy2(image.path, destination)
    return destination


def _deduplicate_path(path: Path) -> Path:
    for index in range(1, 10_000):
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not create unique copy path for {path}")


def _write_reports(
    results: list[ImageResult],
    output_dir: Path,
    data_yaml: Path,
    config: PipelineConfig,
    device: str,
) -> None:
    _write_csv(results, output_dir / "results.csv")
    _write_jsonl(results, output_dir / "results.jsonl")
    summary = _build_summary(results)
    _write_json(output_dir / "summary.json", summary)
    run_config = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_yaml": str(data_yaml.resolve()),
        "output_dir": str(output_dir.resolve()),
        "device": device,
        **config.to_dict(),
    }
    with (output_dir / "run_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(run_config, handle, sort_keys=False)


def _write_csv(results: list[ImageResult], path: Path) -> None:
    fieldnames = [
        "image_path",
        "split",
        "status",
        "reason",
        "ball_count",
        "max_confidence",
        "ball_boxes_xyxy",
        "all_detection_classes",
        "copied_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "image_path": str(result.image.path),
                    "split": result.image.split,
                    "status": result.status,
                    "reason": result.reason,
                    "ball_count": len(result.ball_detections),
                    "max_confidence": result.max_confidence,
                    "ball_boxes_xyxy": json.dumps([d.xyxy for d in result.ball_detections]),
                    "all_detection_classes": json.dumps(
                        [d.class_name for d in result.detections], ensure_ascii=True
                    ),
                    "copied_path": "" if result.copied_path is None else str(result.copied_path),
                }
            )


def _write_jsonl(results: list[ImageResult], path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(_result_to_record(result), ensure_ascii=True) + "\n")


def _write_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=True)
        handle.write("\n")


def _result_to_record(result: ImageResult) -> dict:
    return {
        "image_path": str(result.image.path),
        "split": result.image.split,
        "status": result.status,
        "reason": result.reason,
        "ball_count": len(result.ball_detections),
        "max_confidence": result.max_confidence,
        "copied_path": None if result.copied_path is None else str(result.copied_path),
        "detections": [_detection_to_dict(detection) for detection in result.detections],
        "ball_detections": [_detection_to_dict(detection) for detection in result.ball_detections],
    }


def _detection_to_dict(detection: Detection) -> dict:
    return {
        "class_id": detection.class_id,
        "class_name": detection.class_name,
        "confidence": detection.confidence,
        "xyxy": detection.xyxy,
    }


def _build_summary(results: list[ImageResult]) -> dict:
    by_split: dict[str, Counter] = defaultdict(Counter)
    reasons: Counter = Counter()
    for result in results:
        by_split[result.image.split][result.status] += 1
        if result.status == "failed":
            reasons[result.reason] += 1
    total = len(results)
    failed = sum(1 for result in results if result.status == "failed")
    return {
        "total_images": total,
        "passed_images": total - failed,
        "failed_images": failed,
        "failure_reasons": dict(sorted(reasons.items())),
        "splits": {split: dict(counts) for split, counts in sorted(by_split.items())},
    }


def _format_summary(summary: dict) -> str:
    return (
        "Done. "
        f"total={summary['total_images']} "
        f"passed={summary['passed_images']} "
        f"failed={summary['failed_images']} "
        f"reasons={summary['failure_reasons']}"
    )
