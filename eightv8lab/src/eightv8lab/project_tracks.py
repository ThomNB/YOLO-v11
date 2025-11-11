"""Project image-space tracks into field coordinates."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from rich.console import Console

from .calib import load_homography
from .fieldmap import load_field_map
from .paths import paths

console = Console()


def _read_fps(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video for FPS: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if fps <= 0:
        raise RuntimeError("FPS could not be read from video.")
    return fps


def _compute_motion(df: pd.DataFrame, fps: float) -> tuple[pd.Series, pd.Series]:
    speeds = np.zeros(len(df), dtype=float)
    dts = np.zeros(len(df), dtype=float)
    for _, idx in df.groupby("id").groups.items():
        seq = df.loc[idx, ["frame", "x_m", "y_m"]].to_numpy(dtype=float)
        if len(seq) < 2:
            continue
        frames = seq[:, 0]
        coords = seq[:, 1:]
        deltas = np.linalg.norm(np.diff(coords, axis=0), axis=1)
        dt = np.diff(frames) / fps
        valid = (dt > 0) & (dt < 2.0)
        inst_speed = np.zeros(len(seq))
        inst_speed[1:][valid] = np.clip(deltas[valid] / dt[valid], 0.0, 10.0)
        speeds[idx] = inst_speed
        delta_t = np.zeros(len(seq))
        delta_t[1:][valid] = dt[valid]
        dts[idx] = delta_t
    return pd.Series(speeds, index=df.index), pd.Series(dts, index=df.index)


def project_tracks(
    tracks_csv: Path,
    homography_path: Path | None = None,
    video_path: Path | None = None,
) -> pd.DataFrame:
    if not tracks_csv.exists():
        raise FileNotFoundError(tracks_csv)

    df = pd.read_csv(tracks_csv)
    if df.empty:
        raise ValueError("Track CSV is empty. Run track first.")

    H = load_homography() if homography_path is None else np.load(homography_path)
    field_map = load_field_map()

    bottom_centers = np.column_stack(((df["x1"] + df["x2"]) / 2.0, df["y2"]))
    projected = cv2.perspectiveTransform(
        bottom_centers.to_numpy(dtype=np.float32).reshape(-1, 1, 2), H
    ).reshape(-1, 2)

    df["field_px_x"] = projected[:, 0]
    df["field_px_y"] = projected[:, 1]
    meters = field_map.pixels_to_meters(projected)
    df["x_m"] = meters[:, 0]
    df["y_m"] = meters[:, 1]

    fps = _read_fps(video_path or (paths.data / "8v8.mp4"))
    speed, delta_t = _compute_motion(df, fps)
    df["speed_mps"] = speed
    df["delta_t_s"] = delta_t
    df["zone"] = "unknown"

    output_path = paths.outputs_field / "tracks_field.csv"
    df.to_csv(output_path, index=False)
    console.print(f"✓ Field tracks saved to {output_path}")
    return df


__all__ = ["project_tracks"]
