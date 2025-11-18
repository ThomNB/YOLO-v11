"""Helpers around the saved field map metadata."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .calib import load_calibration_meta
from .paths import paths


@dataclass(frozen=True)
class FieldMap:
    meters_per_px_x: float
    meters_per_px_y: float
    field_length_m: float
    field_width_m: float

    def pixels_to_meters(self, pixels: np.ndarray) -> np.ndarray:
        meters = pixels.astype(float).copy()
        meters[..., 0] *= self.meters_per_px_x
        meters[..., 1] *= self.meters_per_px_y
        return meters


def load_field_map() -> FieldMap:
    meta = load_calibration_meta()
    return FieldMap(
        meters_per_px_x=float(meta["meters_per_px_x"]),
        meters_per_px_y=float(meta["meters_per_px_y"]),
        field_length_m=float(meta["field_length_m"]),
        field_width_m=float(meta["field_width_m"]),
    )


def field_map_image_path() -> Path:
    path = paths.calib / "field_map.png"
    if not path.exists():
        raise FileNotFoundError("Field map image missing. Run calib-click.")
    return path


def load_field_map_image() -> np.ndarray:
    return cv2.imread(str(field_map_image_path()), cv2.IMREAD_COLOR)


__all__ = ["FieldMap", "load_field_map", "load_field_map_image", "field_map_image_path"]
