# eightv8lab

A lightweight VS Code-ready toolkit for rapid 8v8 soccer analysis using Ultralytics YOLOv11, ByteTrack/BoT-SORT, and SoccerNet assets. The Typer CLI (`python -m eightv8lab.cli …`) covers downloads, label conversion, tracking, manual calibration, projection, and metric extraction with Apple Silicon (MPS) and CPU support.

## Project layout
```
eightv8lab/
  pyproject.toml
  src/eightv8lab/*  # CLI + helpers
  data/8v8.mp4      # drop your local scrimmage clip here
  calib/            # homography artifacts
  outputs/          # annotated videos, csvs, metrics
```

## Environment setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -U pip wheel
pip install -e .
```

## Quick run
```bash
python -m eightv8lab.cli track --video data/8v8.mp4 --device mps
python -m eightv8lab.cli calib-click
python -m eightv8lab.cli project
python -m eightv8lab.cli metrics
```

## SoccerNet flows
```bash
export SOCCERNET_PASSWORD="*****"   # only if you have NDA password for raw videos
python -m eightv8lab.cli sn-download --task tracking-2023 --split train test --no-with-videos
python -m eightv8lab.cli labels-convert --src data/SoccerNet/tracking-2023/train --dst data/YOLO
```

## CLI commands
- `sn-download`: wraps `SoccerNetDownloader`, storing assets under `data/SoccerNet/<task>/<split>`. Use `--with-videos` with `SOCCERNET_PASSWORD` for RAW footage.
- `labels-convert`: walks a MOT CSV tree and emits YOLO `.txt` labels, normalizing by frame size metadata.
- `track`: runs Ultralytics YOLOv11 (default `yolo11n.pt`) with ByteTrack/BoT-SORT, saves `outputs/video/annotated.mp4` and `outputs/tracks/raw_tracks.csv`.
- `calib-click`: interactive OpenCV GUI to grab TL/TR/BR/BL pitch points, compute homography + green field map (meters stored as scale factors).
- `project`: projects bottom-center detections into meters via homography, computes per-id speeds, and writes `outputs/field/tracks_field.csv` with pixel + meter coordinates.
- `metrics`: assigns zones (thirds by default or custom polygons) and aggregates per-player distance, average speed, and zone dwell times into `outputs/metrics/player_metrics.csv`.
- `demo`: sequential shorthand (`track → calib-click → project → metrics`) with sensible defaults; prompts for calibration clicks mid-run.

## Custom weights / devices
Set `--model` to any local `.pt` (e.g., `--model runs/train/yolo11_custom.pt`). Device resolver auto-picks MPS (`torch.backends.mps.is_available()`), else CPU, but you can force `--device cpu`.

## Calibration + zones
Calibrations live in `calib/`:
- `pitch_points.json`: clicked image vs. field metadata, meter-per-pixel scales.
- `homography.npy`: 3x3 matrix applied by OpenCV.
- `field_map.png`: reference map used for zone overlays (generated at ~10 px per meter).

Zones default to thirds of the field map. Provide `--zones custom --zones-config zones.json` where `zones.json` contains `[{"name": "box", "polygon": [[x, y], ...]}]` in field-map pixel coordinates to override.

## Outputs
- `outputs/video/annotated.mp4`
- `outputs/tracks/raw_tracks.csv` (`frame,id,cls,x1,y1,x2,y2,conf`)
- `calib/homography.npy`, `calib/pitch_points.json`, `calib/field_map.png`
- `outputs/field/tracks_field.csv` (`frame,id,cls,x_m,y_m,speed_mps,delta_t_s,zone,…`)
- `outputs/metrics/player_metrics.csv`

Run `python -m eightv8lab.cli demo` anytime to regenerate the pipeline artifacts (calibration step requires manual clicks).

## Verification commands
```bash
source .venv/bin/activate
python3 -m pip install -U pip wheel setuptools
python3 -m pip install -e ./eightv8lab
python3 -m eightv8lab.cli --help
python3 -m eightv8lab.cli track --video data/8v8.mp4 --device mps --model yolo11n.pt --imgsz 1280
```


.venv activate 
"""


source .venv/bin/activate
unalias python 2>/dev/null
unalias python3 2>/dev/null
rehash 2>/dev/null || hash -r
command -v python3
python3 -V
python3 -c 'import sys; print(sys.executable)'
"""
