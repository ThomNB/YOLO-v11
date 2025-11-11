"""Player-level metric computation."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from rich.console import Console

from .fieldmap import load_field_map_image
from .paths import paths
from .zones import Zone, assign_zone, load_custom_zones, thirds_zones

console = Console()
ZoneMode = Literal["thirds", "custom"]


def _load_zones(mode: ZoneMode, config: Path | None) -> list[Zone]:
    if mode == "thirds":
        image = load_field_map_image()
        return thirds_zones(image.shape)
    if config is None or not config.exists():
        raise FileNotFoundError("Custom zones config not found.")
    image = load_field_map_image()
    frame_resolution = (image.shape[1], image.shape[0])
    return load_custom_zones(config, frame_resolution)


def _aggregate_metrics(df: pd.DataFrame, zones: list[Zone]) -> pd.DataFrame:
    summaries = []
    for track_id, group in df.groupby("id"):
        coords = group[["x_m", "y_m"]].to_numpy()
        distance = float(np.sum(np.linalg.norm(np.diff(coords, axis=0), axis=1)))
        avg_speed = float(group["speed_mps"].mean())
        zone_times = {zone.name: 0.0 for zone in zones}
        for _, row in group.iterrows():
            zone_name = row["zone"]
            zone_times[zone_name] = zone_times.get(zone_name, 0.0) + float(row.get("delta_t_s", 0.0))
        summaries.append(
            {
                "id": track_id,
                "distance_m": distance,
                "avg_speed_mps": avg_speed,
                **{f"time_in_{name}_s": duration for name, duration in zone_times.items()},
            }
        )
    return pd.DataFrame(summaries)


def compute_metrics(
    field_tracks_csv: Path,
    zone_mode: ZoneMode = "thirds",
    zones_config: Path | None = None,
) -> pd.DataFrame:
    if not field_tracks_csv.exists():
        raise FileNotFoundError(field_tracks_csv)

    df = pd.read_csv(field_tracks_csv)
    if df.empty:
        raise ValueError("Projected tracks CSV is empty. Run project first.")

    zone_defs = _load_zones(zone_mode, zones_config)
    coords = df[["field_px_x", "field_px_y"]].to_numpy(dtype=float)
    zone_labels = []
    for point in coords:
        zone_labels.append(assign_zone(point, zone_defs))
    df["zone"] = zone_labels

    metrics_df = _aggregate_metrics(df, zone_defs)
    output_path = paths.outputs_metrics / "player_metrics.csv"
    metrics_df.to_csv(output_path, index=False)
    console.print(f"✓ Player metrics saved to {output_path}")
    return metrics_df


__all__ = ["compute_metrics"]
