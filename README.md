# DataCleaning

Computer-vision dataset preparation pipeline for football-ball detection.

The pipeline runs Ultralytics YOLO26m over a YOLO-format dataset, keeps only
COCO `sports ball` predictions, and selects frames where the number of detected
balls is not exactly one. Those frames are copied into a new review dataset for
labeling and next-generation model fine-tuning.

## Setup

Use the active Python environment, then install this project:

```powershell
python -m pip install -e .[dev]
```

## Run

```powershell
python -m datacleaning.detect_failures --data path\to\data.yaml --out runs\ball_failures
```

Equivalent installed command:

```powershell
datacleaning-detect-failures --data path\to\data.yaml --out runs\ball_failures
```

Defaults:

- Model: `yolo26m.pt`
- Confidence: `0.25`
- IoU: `0.7`
- Class filter: COCO `sports ball` / class id `32`
- Failure rule: detected ball count is `0` or greater than `1`

Override defaults when needed:

```powershell
python -m datacleaning.detect_failures `
  --data path\to\data.yaml `
  --out runs\ball_failures `
  --model yolo26m.pt `
  --conf 0.10 `
  --device cuda:0
```

## Output

The output directory contains:

- `images/<split>/`: failed/suspicious images copied for review.
- `results.csv`: compact one-row-per-image report.
- `results.jsonl`: full prediction details per image.
- `summary.json`: totals by split and failure reason.
- `run_config.yaml`: exact runtime configuration.

Images with exactly one `sports ball` detection are reported as `passed`.
Images with zero or multiple `sports ball` detections are reported as `failed`.
