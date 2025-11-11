"""Manual calibration utilities (homography & pitch map)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from rich.console import Console

from .paths import paths

console = Console()

CALIB_IMAGE_NAME = "field_map.png"
H_FILE = "homography.npy"
POINTS_FILE = "pitch_points.json"


@dataclass
class PitchCalibration:
    src_points: np.ndarray  # shape (4,2)
    dst_points: np.ndarray  # shape (4,2)
    field_length_m: float
    field_width_m: float
    meters_per_px_x: float
    meters_per_px_y: float
    frame_idx: int

    def to_dict(self) -> dict:
        return {
            "src_points": self.src_points.tolist(),
            "dst_points": self.dst_points.tolist(),
            "field_length_m": self.field_length_m,
            "field_width_m": self.field_width_m,
            "meters_per_px_x": self.meters_per_px_x,
            "meters_per_px_y": self.meters_per_px_y,
            "video_frame_idx": self.frame_idx,
        }


WINDOW_NAME = "eightv8lab calibration"


def _grab_frame(video_path: Path, frame_idx: int | None) -> Tuple[np.ndarray, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_idx is None or frame_idx < 0 or frame_idx >= total_frames:
        frame_idx = total_frames // 2

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Failed to read frame for calibration.")
    return frame, frame_idx


def _collect_points(frame: np.ndarray) -> np.ndarray:
    points: list[Tuple[int, int]] = []
    display = frame.copy()

    def on_click(event, x, y, *_):  # type: ignore[no-untyped-def]
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))
            cv2.circle(display, (x, y), 6, (0, 255, 0), -1)
            cv2.putText(
                display,
                str(len(points)),
                (x + 8, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_click)
    console.print("Click TL, TR, BR, BL corners. Press ESC to finish.")

    while True:
        cv2.imshow(WINDOW_NAME, display)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 and len(points) == 4:
            break

    cv2.destroyAllWindows()

    if len(points) != 4:
        raise RuntimeError("Calibration aborted before 4 points were selected.")

    return np.array(points, dtype=np.float32)


def _build_field_map(
    field_length_m: float, field_width_m: float, meters_to_px: float = 10.0
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    width_px = int(field_length_m * meters_to_px)
    height_px = int(field_width_m * meters_to_px)
    image = np.zeros((height_px, width_px, 3), dtype=np.uint8)
    image[:, :] = (40, 120, 40)
    cv2.rectangle(image, (0, 0), (width_px - 1, height_px - 1), (255, 255, 255), 2)

    meters_per_px_x = field_length_m / width_px
    meters_per_px_y = field_width_m / height_px

    dst_pts = np.array(
        [
            [0, 0],
            [width_px - 1, 0],
            [width_px - 1, height_px - 1],
            [0, height_px - 1],
        ],
        dtype=np.float32,
    )
    return image, dst_pts, meters_per_px_x, meters_per_px_y


def run_calibration(
    video_path: Path,
    frame_idx: int | None,
    field_length_m: float,
    field_width_m: float,
) -> PitchCalibration:
    frame, actual_idx = _grab_frame(video_path, frame_idx)
    src_pts = _collect_points(frame)
    field_map, dst_pts, mpp_x, mpp_y = _build_field_map(field_length_m, field_width_m)

    H, status = cv2.findHomography(src_pts, dst_pts)
    if H is None or status is None:
        raise RuntimeError("Failed to compute homography.")

    calib_dir = paths.calib
    cv2.imwrite(str(calib_dir / CALIB_IMAGE_NAME), field_map)
    np.save(calib_dir / H_FILE, H)

    calibration = PitchCalibration(
        src_points=src_pts,
        dst_points=dst_pts,
        field_length_m=field_length_m,
        field_width_m=field_width_m,
        meters_per_px_x=mpp_x,
        meters_per_px_y=mpp_y,
        frame_idx=actual_idx,
    )
    (calib_dir / POINTS_FILE).write_text(
        json.dumps(calibration.to_dict(), indent=2), encoding="utf-8"
    )

    console.print(f"✓ Saved homography to {calib_dir / H_FILE}")
    console.print(f"✓ Saved pitch points to {calib_dir / POINTS_FILE}")
    console.print(f"✓ Saved field map to {calib_dir / CALIB_IMAGE_NAME}")
    return calibration


def load_homography() -> np.ndarray:
    path = paths.calib / H_FILE
    if not path.exists():
        raise FileNotFoundError("Homography not computed yet. Run calib-click.")
    return np.load(path)


def load_calibration_meta() -> dict:
    path = paths.calib / POINTS_FILE
    if not path.exists():
        raise FileNotFoundError("pitch_points.json not found. Run calib-click.")
    return json.loads(path.read_text(encoding="utf-8"))


__all__ = [
    "run_calibration",
    "load_homography",
    "load_calibration_meta",
    "PitchCalibration",
]
