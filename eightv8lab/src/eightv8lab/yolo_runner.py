"""Wrapper around Ultralytics YOLO tracking for consistent outputs."""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from rich.console import Console
from ultralytics import YOLO

from .paths import paths

console = Console()

TrackerName = Literal["bytetrack", "botsort"]

_TRACKER_CONFIG = {
    "bytetrack": "bytetrack.yaml",
    "botsort": "botsort.yaml",
}


def resolve_device(choice: str) -> str:
    """Resolve `auto` devices to mps if available else cpu."""

    choice = choice.lower()
    if choice != "auto":
        return choice

    if torch.backends.mps.is_available():
        console.print("Using Apple MPS backend.")
        return "mps"
    console.print("Falling back to CPU backend.")
    return "cpu"


def _result_to_rows(result, frame_idx: int) -> list[dict[str, float]]:  # type: ignore[no-untyped-def]
    if result.boxes is None or not len(result.boxes):
        return []

    boxes = result.boxes
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy() if boxes.conf is not None else np.ones(len(boxes))
    cls = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else np.zeros(len(boxes))
    ids = (
        boxes.id.cpu().numpy().astype(int)
        if boxes.id is not None
        else np.full(len(boxes), -1, dtype=int)
    )

    rows = []
    for (x1, y1, x2, y2), trk_id, cl, score in zip(xyxy, ids, cls, conf, strict=False):
        rows.append(
            {
                "frame": frame_idx,
                "id": int(trk_id),
                "cls": int(cl),
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "conf": float(score),
            }
        )
    return rows


def track_video(
    video_path: Path,
    model_path: Path | str,
    tracker: TrackerName = "bytetrack",
    imgsz: int = 1280,
    device_choice: str = "auto",
) -> tuple[pd.DataFrame, Path]:
    """Run YOLO tracking and return a dataframe + annotated video path."""

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    tracker_cfg = _TRACKER_CONFIG[tracker]
    device = resolve_device(device_choice)
    model = YOLO(str(model_path))

    save_dir = paths.outputs_video / "track"
    save_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        f"Running YOLOv11 tracking on {video_path} with {tracker} ({device}) …"
    )
    results = model.track(
        source=str(video_path),
        tracker=tracker_cfg,
        imgsz=imgsz,
        device=device,
        project=str(paths.outputs_video),
        name="track",
        exist_ok=True,
        save=True,
        persist=True,
    )

    rows: list[dict[str, float]] = []
    for frame_idx, result in enumerate(results):
        rows.extend(_result_to_rows(result, frame_idx))

    df = pd.DataFrame(rows, columns=["frame", "id", "cls", "x1", "y1", "x2", "y2", "conf"])
    df.sort_values(["frame", "id"], inplace=True)

    annotated_candidates = sorted(save_dir.glob("*.mp4"))
    if not annotated_candidates:
        raise FileNotFoundError("Ultralytics did not emit an annotated video.")

    annotated_src = annotated_candidates[0]
    annotated_dst = paths.outputs_video / "annotated.mp4"
    shutil.copy2(annotated_src, annotated_dst)

    console.print(f"✓ Tracking complete. Video saved to {annotated_dst}")
    return df, annotated_dst


__all__ = ["track_video", "resolve_device"]
