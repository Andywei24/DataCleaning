from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml


IMAGE_EXTENSIONS = {
    ".bmp",
    ".dng",
    ".jpeg",
    ".jpg",
    ".mpo",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}


@dataclass(frozen=True)
class DatasetImage:
    path: Path
    split: str
    dataset_root: Path

    @property
    def relative_path(self) -> Path:
        try:
            return self.path.relative_to(self.dataset_root)
        except ValueError:
            return Path(self.path.name)


def load_yolo_images(data_yaml: Path, splits: Iterable[str]) -> list[DatasetImage]:
    data_yaml = data_yaml.resolve()
    with data_yaml.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YOLO data file must contain a YAML mapping: {data_yaml}")

    dataset_root = _resolve_dataset_root(data_yaml, data)
    images: list[DatasetImage] = []
    seen: set[tuple[str, Path]] = set()
    for split in splits:
        split_value = data.get(split)
        if split_value is None:
            continue
        for image_path in _resolve_split_images(split_value, dataset_root):
            key = (split, image_path)
            if key not in seen:
                seen.add(key)
                images.append(DatasetImage(image_path, split, dataset_root))

    if not images:
        requested = ", ".join(splits)
        raise ValueError(f"No images found in splits [{requested}] from {data_yaml}")
    return images


def _resolve_dataset_root(data_yaml: Path, data: dict) -> Path:
    raw_path = data.get("path")
    if raw_path is None:
        return data_yaml.parent
    root = Path(str(raw_path))
    if not root.is_absolute():
        root = data_yaml.parent / root
    return root.resolve()


def _resolve_split_images(value: object, dataset_root: Path) -> list[Path]:
    paths: list[Path] = []
    entries = value if isinstance(value, list) else [value]
    for entry in entries:
        if entry is None:
            continue
        candidate = Path(str(entry))
        if not candidate.is_absolute():
            candidate = dataset_root / candidate
        candidate = candidate.resolve()
        if candidate.is_dir():
            paths.extend(_iter_images(candidate))
        elif candidate.is_file() and candidate.suffix.lower() == ".txt":
            paths.extend(_read_image_list(candidate, dataset_root))
        elif candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS:
            paths.append(candidate)
        else:
            raise FileNotFoundError(f"Could not resolve YOLO split entry: {candidate}")
    return sorted(paths)


def _iter_images(directory: Path) -> list[Path]:
    return sorted(
        path.resolve()
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _read_image_list(list_file: Path, dataset_root: Path) -> list[Path]:
    images: list[Path] = []
    with list_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            item = line.strip()
            if not item:
                continue
            path = Path(item)
            if not path.is_absolute():
                first = (list_file.parent / path).resolve()
                second = (dataset_root / path).resolve()
                path = first if first.exists() else second
            path = path.resolve()
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError(f"Image list entry is not a supported image: {path}")
            if not path.exists():
                raise FileNotFoundError(f"Image list entry does not exist: {path}")
            images.append(path)
    return sorted(images)
