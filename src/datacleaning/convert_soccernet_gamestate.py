from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


SPLITS = {
    "train": "train",
    "valid": "val",
    "test": "test",
}
REQUIRED_SOURCE_SPLITS = {"train", "valid"}
DEFAULT_SPLIT_FRACTIONS_WITH_TEST = {
    "train": 0.80,
    "valid": 0.10,
    "test": 0.10,
}
DEFAULT_SPLIT_FRACTIONS_NO_TEST = {
    "train": 0.90,
    "valid": 0.10,
}
UPLOAD_SIZE_OVERHEAD_FRACTION = 0.04

PERSON_CATEGORY_IDS = {1, 2, 3}
BALL_CATEGORY_ID = 4
PITCH_CATEGORY_ID = 5
PERSON_ROLES = {"player", "goalkeeper", "referee"}


@dataclass
class ConversionStats:
    sequences: int = 0
    images: int = 0
    label_files: int = 0
    labels: int = 0
    skipped_pitch: int = 0
    skipped_unknown: int = 0
    skipped_invalid_boxes: int = 0
    skipped_by_stride: int = 0
    skipped_by_size: int = 0

    def add(self, other: "ConversionStats") -> None:
        self.sequences += other.sequences
        self.images += other.images
        self.label_files += other.label_files
        self.labels += other.labels
        self.skipped_pitch += other.skipped_pitch
        self.skipped_unknown += other.skipped_unknown
        self.skipped_invalid_boxes += other.skipped_invalid_boxes
        self.skipped_by_stride += other.skipped_by_stride
        self.skipped_by_size += other.skipped_by_size


@dataclass(frozen=True)
class ImageRecord:
    sequence_name: str
    file_name: str
    length: int
    score: float


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert SoccerNet GameState labels to an Ultralytics YOLO dataset."
    )
    parser.add_argument(
        "--source",
        required=True,
        type=Path,
        help="Directory containing extracted SoccerNet train/ and valid/ folders.",
    )
    parser.add_argument("--out", required=True, type=Path, help="YOLO output directory.")
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Keep every Nth frame from each sequence. Default: 1 keeps all frames.",
    )
    parser.add_argument(
        "--zip",
        action="store_true",
        help="Create a ZIP archive of the converted YOLO dataset.",
    )
    parser.add_argument(
        "--target-size-gb",
        type=float,
        help=(
            "Approximate maximum upload ZIP size in decimal GB. "
            "When set, images are sampled deterministically with a train-heavy split budget."
        ),
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        help="Optional ZIP output path. Defaults to <out>.zip.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing converted dataset at --out.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    convert_dataset(
        source=args.source,
        out=args.out,
        frame_stride=args.frame_stride,
        create_zip=args.zip,
        zip_path=args.zip_path,
        overwrite=args.overwrite,
        target_size_gb=args.target_size_gb,
    )
    return 0


def convert_dataset(
    source: Path,
    out: Path,
    frame_stride: int = 1,
    create_zip: bool = False,
    zip_path: Path | None = None,
    overwrite: bool = False,
    target_size_gb: float | None = None,
) -> ConversionStats:
    if frame_stride < 1:
        raise ValueError("--frame-stride must be 1 or greater")
    if target_size_gb is not None and target_size_gb <= 0:
        raise ValueError("--target-size-gb must be greater than 0")

    source = source.resolve()
    out = out.resolve()
    split_map = _validate_source(source)

    _prepare_output(out, overwrite, split_map)
    split_budgets = _split_budgets(split_map, target_size_gb)
    total = ConversionStats()
    for source_split, yolo_split in split_map.items():
        split_stats = _convert_split(
            source / source_split,
            out,
            yolo_split,
            frame_stride,
            split_budgets.get(source_split),
        )
        total.add(split_stats)

    _write_data_yaml(out, include_test="test" in split_map)
    if create_zip:
        _zip_dataset(out, zip_path.resolve() if zip_path else out.with_suffix(".zip"))

    _print_summary(total)
    return total


def _validate_source(source: Path) -> dict[str, str]:
    if not source.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source}")
    missing = [split for split in REQUIRED_SOURCE_SPLITS if not (source / split).is_dir()]
    if missing:
        names = ", ".join(missing)
        raise FileNotFoundError(f"Source is missing required split directories: {names}")
    return {
        source_split: yolo_split
        for source_split, yolo_split in SPLITS.items()
        if (source / source_split).is_dir()
    }


def _prepare_output(out: Path, overwrite: bool, split_map: dict[str, str]) -> None:
    generated_paths = [out / "images", out / "labels", out / "data.yaml"]
    existing = [path for path in generated_paths if path.exists()]
    if existing and not overwrite:
        paths = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            f"Output already contains converted dataset files: {paths}. "
            "Use --overwrite to replace them."
        )
    if overwrite:
        for path in existing:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    for split in split_map.values():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)


def _split_budgets(
    split_map: dict[str, str],
    target_size_gb: float | None,
) -> dict[str, int]:
    if target_size_gb is None:
        return {}
    usable_bytes = int(target_size_gb * 1_000_000_000 * (1.0 - UPLOAD_SIZE_OVERHEAD_FRACTION))
    fractions = (
        DEFAULT_SPLIT_FRACTIONS_WITH_TEST
        if "test" in split_map
        else DEFAULT_SPLIT_FRACTIONS_NO_TEST
    )
    active_fraction_sum = sum(fractions[split] for split in split_map)
    return {
        split: int(usable_bytes * fractions[split] / active_fraction_sum)
        for split in split_map
    }


def _convert_split(
    split_dir: Path,
    out: Path,
    yolo_split: str,
    frame_stride: int,
    byte_budget: int | None,
) -> ConversionStats:
    stats = ConversionStats()
    sequences = sorted(path for path in split_dir.iterdir() if path.is_dir())
    selected_images, skipped_by_size = _select_images_for_split(
        sequences,
        frame_stride,
        byte_budget,
    )
    stats.skipped_by_size += skipped_by_size
    for sequence_dir in sequences:
        stats.add(
            _convert_sequence(
                sequence_dir,
                out,
                yolo_split,
                frame_stride,
                selected_images,
            )
        )
    return stats


def _select_images_for_split(
    sequences: list[Path],
    frame_stride: int,
    byte_budget: int | None,
) -> tuple[set[tuple[str, str]] | None, int]:
    if byte_budget is None:
        return None, 0

    records: list[ImageRecord] = []
    for sequence_dir in sequences:
        labels_path = sequence_dir / "Labels-GameState.json"
        image_dir = sequence_dir / "img1"
        with labels_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        images = data.get("images")
        if not isinstance(images, list):
            raise ValueError(f"Label file has no images list: {labels_path}")
        for index, image in enumerate(images):
            if not isinstance(image, dict) or index % frame_stride != 0:
                continue
            file_name = str(image.get("file_name") or "")
            source_image = image_dir / file_name
            if not source_image.is_file():
                raise FileNotFoundError(f"Missing image file: {source_image}")
            records.append(
                ImageRecord(
                    sequence_name=sequence_dir.name,
                    file_name=file_name,
                    length=source_image.stat().st_size,
                    score=_stable_score(sequence_dir.name, file_name),
                )
            )

    total_bytes = sum(record.length for record in records)
    if total_bytes <= byte_budget:
        return None, 0

    keep_probability = byte_budget / total_bytes
    selected = [record for record in records if record.score <= keep_probability]
    if not selected and records:
        selected = [min(records, key=lambda record: record.length)]

    selected_bytes = sum(record.length for record in selected)
    if selected_bytes > byte_budget:
        for record in sorted(selected, key=lambda item: item.score, reverse=True):
            if selected_bytes <= byte_budget or len(selected) <= 1:
                break
            selected.remove(record)
            selected_bytes -= record.length

    selected_keys = {(record.sequence_name, record.file_name) for record in selected}
    return selected_keys, len(records) - len(selected_keys)


def _stable_score(sequence_name: str, file_name: str) -> float:
    digest = hashlib.blake2b(
        f"{sequence_name}/{file_name}".encode("utf-8"),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, "big") / float(2**64 - 1)


def _convert_sequence(
    sequence_dir: Path,
    out: Path,
    yolo_split: str,
    frame_stride: int,
    selected_images: set[tuple[str, str]] | None,
) -> ConversionStats:
    labels_path = sequence_dir / "Labels-GameState.json"
    image_dir = sequence_dir / "img1"
    if not labels_path.is_file():
        raise FileNotFoundError(f"Missing label file: {labels_path}")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Missing image directory: {image_dir}")

    with labels_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    images = data.get("images")
    annotations = data.get("annotations")
    if not isinstance(images, list):
        raise ValueError(f"Label file has no images list: {labels_path}")
    if not isinstance(annotations, list):
        raise ValueError(f"Label file has no annotations list: {labels_path}")

    annotations_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for annotation in annotations:
        if isinstance(annotation, dict):
            annotations_by_image[str(annotation.get("image_id"))].append(annotation)

    stats = ConversionStats(sequences=1)
    for index, image in enumerate(images):
        if not isinstance(image, dict):
            continue
        if index % frame_stride != 0:
            stats.skipped_by_stride += 1
            continue
        file_name = str(image.get("file_name") or "")
        if selected_images is not None and (sequence_dir.name, file_name) not in selected_images:
            continue
        stats.add(
            _convert_image(
                sequence_dir.name,
                image,
                annotations_by_image.get(str(image.get("image_id")), []),
                image_dir,
                out,
                yolo_split,
            )
        )
    return stats


def _convert_image(
    sequence_name: str,
    image: dict[str, Any],
    annotations: list[dict[str, Any]],
    source_image_dir: Path,
    out: Path,
    yolo_split: str,
) -> ConversionStats:
    file_name = str(image.get("file_name") or "")
    if not file_name:
        raise ValueError(f"Image entry in {sequence_name} has no file_name")

    source_image = source_image_dir / file_name
    if not source_image.is_file():
        raise FileNotFoundError(f"Missing image file: {source_image}")

    image_width = _positive_float(image.get("width"), "width", sequence_name, file_name)
    image_height = _positive_float(image.get("height"), "height", sequence_name, file_name)
    output_stem = f"{sequence_name}_{Path(file_name).stem}"
    output_image = out / "images" / yolo_split / f"{output_stem}{Path(file_name).suffix}"
    output_label = out / "labels" / yolo_split / f"{output_stem}.txt"

    stats = ConversionStats(images=1, label_files=1)
    yolo_lines: list[str] = []
    for annotation in annotations:
        class_id = _annotation_class_id(annotation)
        if class_id is None:
            if _is_pitch_annotation(annotation):
                stats.skipped_pitch += 1
            else:
                stats.skipped_unknown += 1
            continue

        yolo_box = _yolo_box(annotation, image_width, image_height)
        if yolo_box is None:
            stats.skipped_invalid_boxes += 1
            continue
        x_center, y_center, width, height = yolo_box
        yolo_lines.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
        )
        stats.labels += 1

    _link_or_copy(source_image, output_image)
    output_label.write_text(
        "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
        encoding="utf-8",
    )
    return stats


def _positive_float(value: object, field: str, sequence_name: str, file_name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{sequence_name}/{file_name} has invalid {field}: {value}") from exc
    if number <= 0:
        raise ValueError(f"{sequence_name}/{file_name} has non-positive {field}: {value}")
    return number


def _annotation_class_id(annotation: dict[str, Any]) -> int | None:
    category_id = _category_id(annotation)
    role = _annotation_role(annotation)
    if category_id in PERSON_CATEGORY_IDS or role in PERSON_ROLES:
        return 0
    if category_id == BALL_CATEGORY_ID or role == "ball":
        return 1
    return None


def _annotation_role(annotation: dict[str, Any]) -> str:
    attributes = annotation.get("attributes")
    if not isinstance(attributes, dict):
        return ""
    role = attributes.get("role")
    return str(role).strip().lower() if role is not None else ""


def _is_pitch_annotation(annotation: dict[str, Any]) -> bool:
    supercategory = str(annotation.get("supercategory") or "").strip().lower()
    return _category_id(annotation) == PITCH_CATEGORY_ID or supercategory == "pitch"


def _category_id(annotation: dict[str, Any]) -> int | None:
    try:
        return int(annotation.get("category_id"))
    except (TypeError, ValueError):
        return None


def _yolo_box(
    annotation: dict[str, Any],
    image_width: float,
    image_height: float,
) -> tuple[float, float, float, float] | None:
    bbox = annotation.get("bbox_image")
    if not isinstance(bbox, dict):
        return None
    try:
        x = float(bbox["x"])
        y = float(bbox["y"])
        width = float(bbox["w"])
        height = float(bbox["h"])
    except (KeyError, TypeError, ValueError):
        return None

    x_min = max(0.0, min(image_width, x))
    y_min = max(0.0, min(image_height, y))
    x_max = max(0.0, min(image_width, x + width))
    y_max = max(0.0, min(image_height, y + height))
    clipped_width = x_max - x_min
    clipped_height = y_max - y_min
    if clipped_width <= 0 or clipped_height <= 0:
        return None

    return (
        (x_min + clipped_width / 2.0) / image_width,
        (y_min + clipped_height / 2.0) / image_height,
        clipped_width / image_width,
        clipped_height / image_height,
    )


def _link_or_copy(source: Path, destination: Path) -> None:
    if destination.exists():
        destination.unlink()
    try:
        destination.hardlink_to(source)
    except OSError:
        shutil.copy2(source, destination)


def _write_data_yaml(out: Path, include_test: bool) -> None:
    data = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "names": {
            0: "person",
            1: "ball",
        },
    }
    if include_test:
        data["test"] = "images/test"
    with (out / "data.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def _zip_dataset(out: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.resolve() != zip_path:
                archive.write(path, path.relative_to(out))


def _print_summary(stats: ConversionStats) -> None:
    print("SoccerNet GameState conversion complete")
    print(f"  sequences: {stats.sequences}")
    print(f"  images: {stats.images}")
    print(f"  label files: {stats.label_files}")
    print(f"  labels: {stats.labels}")
    print(f"  skipped pitch annotations: {stats.skipped_pitch}")
    print(f"  skipped unknown annotations: {stats.skipped_unknown}")
    print(f"  skipped invalid boxes: {stats.skipped_invalid_boxes}")
    print(f"  skipped images by stride: {stats.skipped_by_stride}")
    print(f"  skipped images by size budget: {stats.skipped_by_size}")


if __name__ == "__main__":
    raise SystemExit(main())
