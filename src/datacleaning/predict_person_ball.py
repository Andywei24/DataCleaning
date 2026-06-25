from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from PIL import Image, ImageDraw, ImageFont

from datacleaning.dataset import IMAGE_EXTENSIONS
from datacleaning.detector import Detection


DEFAULT_INPUT = Path(r"D:\Thesis\Dataset\ball_frames_10k")
DEFAULT_MODEL = Path("model") / "yolo26m.pt"
DEFAULT_OUTPUT = Path("runs") / "yolo26m_person_ball_20"
PERSON_CLASS_NAMES = {"person"}
BALL_CLASS_NAMES = {"ball", "sports ball"}
CLASS_COLORS = {
    "person": (0, 117, 255),
    "ball": (230, 57, 70),
}


@dataclass(frozen=True)
class PredictionResult:
    image_path: Path
    output_image_path: Path
    detections: list[Detection]
    inference_ms: float | None

    @property
    def person_count(self) -> int:
        return sum(1 for detection in self.detections if detection_category(detection) == "person")

    @property
    def ball_count(self) -> int:
        return sum(1 for detection in self.detections if detection_category(detection) == "ball")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run YOLO26m on images and annotate person/sports-ball detections."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input image directory")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="YOLO model path")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="Output directory")
    parser.add_argument("--limit", type=int, default=20, help="Number of sorted images to process")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    parser.add_argument("--device", default="auto", help="Device, for example auto, cuda:0, or cpu")
    parser.add_argument("--batch", type=int, default=4, help="Inference batch size")
    parser.add_argument(
        "--imgsz",
        type=int,
        nargs="+",
        default=[1080, 1920],
        metavar=("HEIGHT", "WIDTH"),
        help="Inference image size. Use two values for native 1080p rectangular inference.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    image_size = parse_imgsz(args.imgsz)
    results = run_prediction(
        input_dir=args.input,
        model_path=args.model,
        output_dir=args.out,
        limit=args.limit,
        conf=args.conf,
        iou=args.iou,
        imgsz=image_size,
        device=args.device,
        batch=args.batch,
    )
    print(f"Done. processed={len(results)} output={args.out.resolve()}")
    return 0


def parse_imgsz(values: Sequence[int]) -> int | tuple[int, int]:
    if len(values) == 1:
        return values[0]
    if len(values) == 2:
        return (values[0], values[1])
    raise ValueError("--imgsz must contain one value or HEIGHT WIDTH")


def run_prediction(
    *,
    input_dir: Path,
    model_path: Path,
    output_dir: Path,
    limit: int,
    conf: float,
    iou: float,
    imgsz: int | tuple[int, int],
    device: str,
    batch: int,
) -> list[PredictionResult]:
    images = select_images(input_dir, limit)
    if not images:
        raise ValueError(f"No supported images found in {input_dir}")

    annotated_dir = output_dir / "images"
    annotated_dir.mkdir(parents=True, exist_ok=True)

    predictions = predict_images(
        model_path=model_path,
        images=images,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        batch=batch,
    )
    if len(predictions) != len(images):
        raise RuntimeError(f"Model returned {len(predictions)} predictions for {len(images)} images")

    results: list[PredictionResult] = []
    for image_path, detections, inference_ms in predictions:
        output_image_path = annotated_dir / image_path.name
        annotate_image(image_path, detections, output_image_path)
        results.append(
            PredictionResult(
                image_path=image_path,
                output_image_path=output_image_path,
                detections=detections,
                inference_ms=inference_ms,
            )
        )

    write_csv(results, output_dir / "results.csv")
    return results


def select_images(input_dir: Path, limit: int) -> list[Path]:
    if limit < 1:
        raise ValueError("--limit must be at least 1")
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")

    images = sorted(
        path.resolve()
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    return images[:limit]


def predict_images(
    *,
    model_path: Path,
    images: Sequence[Path],
    conf: float,
    iou: float,
    imgsz: int | tuple[int, int],
    device: str,
    batch: int,
) -> list[tuple[Path, list[Detection], float | None]]:
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    class_ids = resolve_target_class_ids(getattr(model, "names", {}) or {})
    kwargs: dict[str, Any] = {
        "source": [str(path) for path in images],
        "conf": conf,
        "iou": iou,
        "imgsz": imgsz,
        "batch": batch,
        "classes": class_ids,
        "rect": True,
        "verbose": False,
        "stream": False,
    }
    resolved_device = resolve_device(device)
    if resolved_device != "auto":
        kwargs["device"] = resolved_device

    raw_results = model.predict(**kwargs)
    return [
        (image_path, result_to_detections(result, class_ids), result_to_inference_ms(result))
        for image_path, result in zip(images, raw_results)
    ]


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def resolve_target_class_ids(names: dict[int, str] | dict[str, str]) -> list[int]:
    class_ids = sorted(
        int(class_id)
        for class_id, class_name in names.items()
        if class_category(str(class_name)) is not None
    )
    if not class_ids:
        raise ValueError(f"Model does not expose person or ball classes: {names}")
    return class_ids


def result_to_detections(result: Any, class_ids: Sequence[int] | None = None) -> list[Detection]:
    names = getattr(result, "names", {}) or {}
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []

    class_id_filter = set(class_ids) if class_ids is not None else None
    detections: list[Detection] = []
    for box in boxes:
        class_id = int(box.cls.item())
        class_name = str(names.get(class_id, class_id))
        if class_id_filter is not None and class_id not in class_id_filter:
            continue
        if class_category(class_name) is None:
            continue
        confidence = float(box.conf.item())
        coords = tuple(float(value) for value in box.xyxy[0].tolist())
        detections.append(
            Detection(
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                xyxy=coords,  # type: ignore[arg-type]
            )
        )
    return detections


def result_to_inference_ms(result: Any) -> float | None:
    speed = getattr(result, "speed", None)
    if not isinstance(speed, dict):
        return None
    inference = speed.get("inference")
    return float(inference) if inference is not None else None


def annotate_image(image_path: Path, detections: Iterable[Detection], output_path: Path) -> None:
    with Image.open(image_path) as image:
        annotated = image.convert("RGB")

    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()
    width, height = annotated.size
    line_width = max(2, round(min(width, height) / 360))

    for detection in detections:
        category = detection_category(detection)
        color = CLASS_COLORS.get(category or "", (255, 255, 255))
        x1, y1, x2, y2 = clip_box(detection.xyxy, width, height)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        label = f"{detection.class_name} {detection.confidence:.2f}"
        draw_label(draw, label, x1, y1, color, font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    annotated.save(output_path)


def clip_box(
    xyxy: tuple[float, float, float, float], image_width: int, image_height: int
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = xyxy
    left = max(0, min(image_width - 1, round(x1)))
    top = max(0, min(image_height - 1, round(y1)))
    right = max(0, min(image_width - 1, round(x2)))
    bottom = max(0, min(image_height - 1, round(y2)))
    return left, top, right, bottom


def draw_label(
    draw: ImageDraw.ImageDraw,
    label: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    font: ImageFont.ImageFont,
) -> None:
    text_bbox = draw.textbbox((x, y), label, font=font)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    label_y = max(0, y - text_height - 4)
    draw.rectangle((x, label_y, x + text_width + 4, label_y + text_height + 4), fill=color)
    draw.text((x + 2, label_y + 2), label, fill=(255, 255, 255), font=font)


def write_csv(results: Sequence[PredictionResult], path: Path) -> None:
    fieldnames = [
        "image_path",
        "output_image_path",
        "person_count",
        "ball_count",
        "inference_ms",
        "detections",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "image_path": str(result.image_path),
                    "output_image_path": str(result.output_image_path),
                    "person_count": result.person_count,
                    "ball_count": result.ball_count,
                    "inference_ms": "" if result.inference_ms is None else f"{result.inference_ms:.3f}",
                    "detections": json.dumps(
                        [detection_to_dict(detection) for detection in result.detections],
                        ensure_ascii=True,
                    ),
                }
            )


def detection_to_dict(detection: Detection) -> dict[str, object]:
    return {
        "class_id": detection.class_id,
        "class_name": detection.class_name,
        "confidence": detection.confidence,
        "xyxy": list(detection.xyxy),
    }


def detection_category(detection: Detection) -> str | None:
    return class_category(detection.class_name)


def class_category(class_name: str) -> str | None:
    normalized = class_name.strip().lower().replace("_", " ")
    if normalized in PERSON_CLASS_NAMES:
        return "person"
    if normalized in BALL_CLASS_NAMES:
        return "ball"
    return None


if __name__ == "__main__":
    raise SystemExit(main())
