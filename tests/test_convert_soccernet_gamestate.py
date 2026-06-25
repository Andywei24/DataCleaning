from __future__ import annotations

import json
from pathlib import Path

import yaml

from datacleaning.convert_soccernet_gamestate import convert_dataset


def make_sequence(root: Path, split: str, sequence: str) -> Path:
    sequence_dir = root / split / sequence
    image_dir = sequence_dir / "img1"
    image_dir.mkdir(parents=True)
    (image_dir / "000001.jpg").write_bytes(b"image-1")
    (image_dir / "000002.jpg").write_bytes(b"image-2")
    return sequence_dir


def write_labels(sequence_dir: Path, annotations: list[dict]) -> None:
    labels = {
        "images": [
            {
                "image_id": "1",
                "file_name": "000001.jpg",
                "width": 100,
                "height": 50,
            },
            {
                "image_id": "2",
                "file_name": "000002.jpg",
                "width": 100,
                "height": 50,
            },
        ],
        "annotations": annotations,
    }
    (sequence_dir / "Labels-GameState.json").write_text(
        json.dumps(labels),
        encoding="utf-8",
    )


def object_annotation(
    image_id: str,
    category_id: int,
    role: str | None,
    bbox: dict | None = None,
) -> dict:
    annotation = {
        "image_id": image_id,
        "category_id": category_id,
        "supercategory": "object",
        "attributes": {"role": role},
    }
    if bbox is not None:
        annotation["bbox_image"] = bbox
    return annotation


def test_convert_soccernet_gamestate_to_yolo(tmp_path: Path) -> None:
    source = tmp_path / "source"
    train_sequence = make_sequence(source, "train", "SNGS-001")
    valid_sequence = make_sequence(source, "valid", "SNGS-002")
    annotations = [
        object_annotation("1", 1, "player", {"x": 10, "y": 5, "w": 20, "h": 10}),
        object_annotation("1", 2, "goalkeeper", {"x": 20, "y": 10, "w": 10, "h": 10}),
        object_annotation("1", 3, "referee", {"x": 30, "y": 15, "w": 10, "h": 10}),
        object_annotation("1", 4, "ball", {"x": 45, "y": 20, "w": 10, "h": 5}),
        {
            "image_id": "1",
            "category_id": 5,
            "supercategory": "pitch",
            "lines": {"Middle line": []},
        },
        object_annotation("1", 99, "unknown", {"x": 0, "y": 0, "w": 10, "h": 10}),
        object_annotation("1", 4, "ball", {"x": 110, "y": 0, "w": 5, "h": 5}),
    ]
    write_labels(train_sequence, annotations)
    write_labels(valid_sequence, [])

    stats = convert_dataset(source, tmp_path / "yolo")

    train_label = tmp_path / "yolo" / "labels" / "train" / "SNGS-001_000001.txt"
    assert train_label.read_text(encoding="utf-8").splitlines() == [
        "0 0.200000 0.200000 0.200000 0.200000",
        "0 0.250000 0.300000 0.100000 0.200000",
        "0 0.350000 0.400000 0.100000 0.200000",
        "1 0.500000 0.450000 0.100000 0.100000",
    ]
    assert (tmp_path / "yolo" / "labels" / "train" / "SNGS-001_000002.txt").read_text(
        encoding="utf-8"
    ) == ""
    assert (tmp_path / "yolo" / "images" / "train" / "SNGS-001_000001.jpg").read_bytes() == b"image-1"

    data_yaml = yaml.safe_load((tmp_path / "yolo" / "data.yaml").read_text(encoding="utf-8"))
    assert data_yaml == {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "names": {0: "person", 1: "ball"},
    }
    assert stats.sequences == 2
    assert stats.images == 4
    assert stats.labels == 4
    assert stats.skipped_pitch == 1
    assert stats.skipped_unknown == 1
    assert stats.skipped_invalid_boxes == 1


def test_convert_soccernet_gamestate_frame_stride(tmp_path: Path) -> None:
    source = tmp_path / "source"
    write_labels(make_sequence(source, "train", "SNGS-001"), [])
    write_labels(make_sequence(source, "valid", "SNGS-002"), [])

    stats = convert_dataset(source, tmp_path / "yolo", frame_stride=2)

    assert (tmp_path / "yolo" / "labels" / "train" / "SNGS-001_000001.txt").is_file()
    assert not (tmp_path / "yolo" / "labels" / "train" / "SNGS-001_000002.txt").exists()
    assert stats.images == 2
    assert stats.skipped_by_stride == 2


def test_convert_soccernet_gamestate_includes_optional_test_split(tmp_path: Path) -> None:
    source = tmp_path / "source"
    write_labels(make_sequence(source, "train", "SNGS-001"), [])
    write_labels(make_sequence(source, "valid", "SNGS-002"), [])
    write_labels(make_sequence(source, "test", "SNGS-003"), [])

    convert_dataset(source, tmp_path / "yolo")

    assert (tmp_path / "yolo" / "labels" / "test" / "SNGS-003_000001.txt").is_file()
    data_yaml = yaml.safe_load((tmp_path / "yolo" / "data.yaml").read_text(encoding="utf-8"))
    assert data_yaml["test"] == "images/test"


def test_convert_soccernet_gamestate_target_size_budget(tmp_path: Path) -> None:
    source = tmp_path / "source"
    write_labels(make_sequence(source, "train", "SNGS-001"), [])
    write_labels(make_sequence(source, "valid", "SNGS-002"), [])

    stats = convert_dataset(source, tmp_path / "yolo", target_size_gb=0.00000001)

    assert 0 < stats.images < 4
    assert stats.skipped_by_size > 0
