from __future__ import annotations

import argparse
from pathlib import Path

from datacleaning.config import PipelineConfig
from datacleaning.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run YOLO26m and collect football-ball detection failures."
    )
    parser.add_argument("--data", required=True, type=Path, help="Path to YOLO data.yaml")
    parser.add_argument("--out", required=True, type=Path, help="Output directory")
    parser.add_argument("--config", type=Path, help="Optional pipeline YAML config")
    parser.add_argument("--model", help="YOLO model path/name, default yolo26m.pt")
    parser.add_argument("--conf", type=float, help="Detection confidence threshold")
    parser.add_argument("--iou", type=float, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, help="Inference image size")
    parser.add_argument("--device", help="Device, for example auto, cuda:0, or cpu")
    parser.add_argument("--batch", type=int, help="Batch size")
    parser.add_argument("--class-name", help="Class name to count as ball")
    parser.add_argument("--class-id", type=int, help="Class id to count as ball")
    parser.add_argument("--expected-count", type=int, help="Expected ball count per image")
    parser.add_argument(
        "--no-copy",
        action="store_true",
        help="Write reports only; do not copy failed images",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = PipelineConfig.from_yaml(args.config).with_overrides(
        model=args.model,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        batch=args.batch,
        class_name=args.class_name,
        class_id=args.class_id,
        expected_count=args.expected_count,
        copy_failed_images=False if args.no_copy else None,
    )
    run_pipeline(args.data, args.out, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
