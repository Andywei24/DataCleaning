from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image

from datacleaning.detector import Detection
from datacleaning.predict_person_ball import (
    PredictionResult,
    annotate_image,
    parse_imgsz,
    result_to_detections,
    resolve_target_class_ids,
    select_images,
    write_csv,
)


def make_image(path: Path, size: tuple[int, int] = (1920, 1080)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(20, 80, 40)).save(path)


def test_select_images_returns_first_sorted_supported_images(tmp_path: Path) -> None:
    for index in range(25, 0, -1):
        make_image(tmp_path / f"{index:02d}.jpg", size=(16, 9))
    (tmp_path / "skip.txt").write_text("not an image", encoding="utf-8")

    images = select_images(tmp_path, limit=20)

    assert len(images) == 20
    assert [path.name for path in images[:3]] == ["01.jpg", "02.jpg", "03.jpg"]
    assert images[-1].name == "20.jpg"


def test_parse_imgsz_accepts_single_or_rectangular_size() -> None:
    assert parse_imgsz([1080]) == 1080
    assert parse_imgsz([1080, 1920]) == (1080, 1920)


def test_resolve_target_class_ids_uses_model_names() -> None:
    assert resolve_target_class_ids({0: "ball", 1: "person"}) == [0, 1]
    assert resolve_target_class_ids({0: "person", 32: "sports ball", 5: "bus"}) == [0, 32]


def test_result_to_detections_filters_person_and_ball_by_name() -> None:
    result = FakeResult(
        [
            FakeBox(0, 0.91, (1, 2, 30, 40)),
            FakeBox(1, 0.75, (50, 60, 70, 80)),
            FakeBox(5, 0.88, (0, 0, 10, 10)),
        ]
    )

    detections = result_to_detections(result)

    assert [(d.class_id, d.class_name) for d in detections] == [
        (0, "ball"),
        (1, "person"),
    ]
    assert detections[1].xyxy == (50.0, 60.0, 70.0, 80.0)


def test_annotate_image_preserves_original_image_size(tmp_path: Path) -> None:
    image_path = tmp_path / "frame.jpg"
    output_path = tmp_path / "out" / "frame.jpg"
    make_image(image_path)

    annotate_image(
        image_path,
        [
            Detection(1, "person", 0.9, (10, 10, 200, 400)),
            Detection(0, "ball", 0.8, (500, 300, 540, 340)),
        ],
        output_path,
    )

    with Image.open(output_path) as annotated:
        assert annotated.size == (1920, 1080)


def test_write_csv_records_counts_and_detection_json(tmp_path: Path) -> None:
    result = PredictionResult(
        image_path=tmp_path / "frame.jpg",
        output_image_path=tmp_path / "out" / "frame.jpg",
        detections=[
            Detection(1, "person", 0.9, (1, 2, 3, 4)),
            Detection(0, "ball", 0.8, (5, 6, 7, 8)),
        ],
        inference_ms=12.34567,
    )

    write_csv([result], tmp_path / "results.csv")

    with (tmp_path / "results.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["person_count"] == "1"
    assert rows[0]["ball_count"] == "1"
    assert rows[0]["inference_ms"] == "12.346"
    detections = json.loads(rows[0]["detections"])
    assert detections[0]["class_name"] == "person"
    assert detections[1]["xyxy"] == [5, 6, 7, 8]


class FakeScalar:
    def __init__(self, value: float) -> None:
        self.value = value

    def item(self) -> float:
        return self.value


class FakeXyxy:
    def __init__(self, coords: tuple[float, float, float, float]) -> None:
        self.coords = coords

    def __getitem__(self, index: int) -> "FakeXyxy":
        assert index == 0
        return self

    def tolist(self) -> list[float]:
        return list(self.coords)


class FakeBox:
    def __init__(self, class_id: int, confidence: float, coords: tuple[float, float, float, float]) -> None:
        self.cls = FakeScalar(class_id)
        self.conf = FakeScalar(confidence)
        self.xyxy = FakeXyxy(coords)


class FakeResult:
    names = {0: "ball", 1: "person", 5: "bus"}

    def __init__(self, boxes: list[FakeBox]) -> None:
        self.boxes = boxes
