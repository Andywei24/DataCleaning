from __future__ import annotations

import csv
import json
from pathlib import Path

from datacleaning.config import PipelineConfig
from datacleaning.detector import Detection
from datacleaning.pipeline import run_pipeline


class FakeDetector:
    device = "cpu"

    def __init__(self, predictions: list[list[Detection]]) -> None:
        self.predictions = predictions

    def predict(self, images: list[Path]) -> list[list[Detection]]:
        count = len(images)
        batch = self.predictions[:count]
        self.predictions = self.predictions[count:]
        return batch


def touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"image")


def ball(confidence: float = 0.8) -> Detection:
    return Detection(32, "sports ball", confidence, (1.0, 2.0, 3.0, 4.0))


def person() -> Detection:
    return Detection(0, "person", 0.9, (5.0, 6.0, 7.0, 8.0))


def test_pipeline_selects_zero_and_multiple_ball_failures(tmp_path: Path) -> None:
    for name in ["00_zero.jpg", "01_one.jpg", "02_multi.jpg", "03_person.jpg"]:
        touch(tmp_path / "images" / "val" / name)
    (tmp_path / "data.yaml").write_text(
        "path: .\nval: images/val\n",
        encoding="utf-8",
    )
    detector = FakeDetector(
        [
            [],
            [ball()],
            [ball(0.7), ball(0.6)],
            [person()],
        ]
    )

    summary = run_pipeline(
        tmp_path / "data.yaml",
        tmp_path / "out",
        PipelineConfig(batch=2, splits=("val",)),
        detector,
    )

    assert summary["total_images"] == 4
    assert summary["passed_images"] == 1
    assert summary["failed_images"] == 3
    assert summary["failure_reasons"] == {"multiple_balls": 1, "no_ball": 2}

    copied = sorted(path.name for path in (tmp_path / "out" / "images" / "val").rglob("*.jpg"))
    assert copied == ["00_zero.jpg", "02_multi.jpg", "03_person.jpg"]

    with (tmp_path / "out" / "results.csv").open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["status"] for row in rows] == ["failed", "passed", "failed", "failed"]
    assert rows[1]["ball_count"] == "1"

    jsonl_rows = [
        json.loads(line)
        for line in (tmp_path / "out" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert jsonl_rows[2]["reason"] == "multiple_balls"
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "run_config.yaml").exists()


def test_pipeline_can_disable_image_copy(tmp_path: Path) -> None:
    touch(tmp_path / "images" / "val" / "zero.jpg")
    (tmp_path / "data.yaml").write_text("path: .\nval: images/val\n", encoding="utf-8")

    run_pipeline(
        tmp_path / "data.yaml",
        tmp_path / "out",
        PipelineConfig(batch=1, splits=("val",), copy_failed_images=False),
        FakeDetector([[]]),
    )

    assert not (tmp_path / "out" / "images").exists()
