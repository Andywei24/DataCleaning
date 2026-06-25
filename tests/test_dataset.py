from __future__ import annotations

from pathlib import Path

from datacleaning.dataset import load_yolo_images


def touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"image")


def test_load_yolo_images_from_split_directories(tmp_path: Path) -> None:
    touch(tmp_path / "images" / "train" / "a.jpg")
    touch(tmp_path / "images" / "val" / "b.png")
    (tmp_path / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\nnames: {0: ball}\n",
        encoding="utf-8",
    )

    images = load_yolo_images(tmp_path / "data.yaml", ("train", "val", "test"))

    assert [(image.split, image.path.name) for image in images] == [
        ("train", "a.jpg"),
        ("val", "b.png"),
    ]


def test_load_yolo_images_from_text_list(tmp_path: Path) -> None:
    touch(tmp_path / "images" / "train" / "a.jpg")
    (tmp_path / "train.txt").write_text("images/train/a.jpg\n", encoding="utf-8")
    (tmp_path / "data.yaml").write_text(
        "path: .\ntrain: train.txt\n",
        encoding="utf-8",
    )

    images = load_yolo_images(tmp_path / "data.yaml", ("train",))

    assert len(images) == 1
    assert images[0].path.name == "a.jpg"
