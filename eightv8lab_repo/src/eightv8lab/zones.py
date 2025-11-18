"""Spatial zone helpers built on supervision polygons."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import supervision as sv


@dataclass(frozen=True)
class Zone:
    name: str
    polygon: np.ndarray
    polygon_zone: sv.PolygonZone


def thirds_zones(image_shape: tuple[int, int, int]) -> List[Zone]:
    height, width = image_shape[:2]
    slice_width = width / 3
    frame_resolution = (width, height)
    zones: List[Zone] = []
    names = ["left", "middle", "right"]
    for idx, name in enumerate(names):
        x_start = int(idx * slice_width)
        x_end = int((idx + 1) * slice_width)
        polygon = np.array(
            [
                [x_start, 0],
                [x_end, 0],
                [x_end, height - 1],
                [x_start, height - 1],
            ],
            dtype=np.float32,
        )
        polygon_zone = sv.PolygonZone(
            polygon=polygon,
            frame_resolution_wh=frame_resolution,
        )
        zones.append(Zone(name=name, polygon=polygon, polygon_zone=polygon_zone))
    return zones


def load_custom_zones(
    config_path: Path, frame_resolution_wh: Tuple[int, int]
) -> List[Zone]:
    data = json.loads(config_path.read_text(encoding="utf-8"))
    zones: List[Zone] = []
    for entry in data:
        polygon = np.array(entry["polygon"], dtype=np.float32)
        polygon_zone = sv.PolygonZone(
            polygon=polygon,
            frame_resolution_wh=frame_resolution_wh,
        )
        zones.append(Zone(name=entry["name"], polygon=polygon, polygon_zone=polygon_zone))
    return zones


def assign_zone(point: Iterable[float], zone_defs: List[Zone]) -> str:
    x, y = int(round(point[0])), int(round(point[1]))
    for zone in zone_defs:
        mask = zone.polygon_zone.mask
        if mask is None:
            continue
        height, width = mask.shape
        if 0 <= x < width and 0 <= y < height and mask[y, x]:
            return zone.name
    return "unknown"


__all__ = ["Zone", "thirds_zones", "load_custom_zones", "assign_zone"]
