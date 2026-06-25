from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PipelineConfig:
    model: str = "yolo26m.pt"
    conf: float = 0.25
    iou: float = 0.7
    imgsz: int = 640
    device: str = "auto"
    batch: int = 16
    class_name: str = "sports ball"
    class_id: int = 32
    expected_count: int = 1
    splits: tuple[str, ...] = ("train", "val", "test")
    copy_failed_images: bool = True

    @classmethod
    def from_yaml(cls, path: Path | None) -> "PipelineConfig":
        if path is None:
            return cls()
        with path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Config file must contain a YAML mapping: {path}")
        return cls.from_mapping(raw)

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "PipelineConfig":
        data = dict(raw)
        if "splits" in data:
            data["splits"] = tuple(str(split) for split in data["splits"])
        return cls(**data)

    def with_overrides(self, **overrides: Any) -> "PipelineConfig":
        clean = {key: value for key, value in overrides.items() if value is not None}
        return replace(self, **clean)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "device": self.device,
            "batch": self.batch,
            "class_name": self.class_name,
            "class_id": self.class_id,
            "expected_count": self.expected_count,
            "splits": list(self.splits),
            "copy_failed_images": self.copy_failed_images,
        }
