"""Conversion utilities from MOT CSV to YOLO TXT."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from rich.console import Console

console = Console()


def _load_class_map(class_map_path: Path | None) -> Dict[str, int]:
    if not class_map_path:
        return {"player": 0}

    with class_map_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return {str(k): int(v) for k, v in data.items()}


def _infer_frame_size(csv_path: Path) -> Tuple[int, int]:
    """Best-effort attempt to read the frame size from nearby metadata."""

    candidate_files = [
        csv_path.with_suffix(".json"),
        csv_path.parent / "metadata.json",
        csv_path.parent / "info.json",
    ]

    for candidate in candidate_files:
        if candidate.exists():
            with candidate.open("r", encoding="utf-8") as fh:
                meta = json.load(fh)
            width = meta.get("width") or meta.get("imWidth") or meta.get("frameWidth")
            height = meta.get("height") or meta.get("imHeight") or meta.get("frameHeight")
            if width and height:
                return int(width), int(height)

    raise FileNotFoundError(
        f"Unable to infer frame size metadata for {csv_path}."
        " Please place a JSON file with width/height next to the CSV."
    )


def convert_dataset(src_root: Path, dst_root: Path, class_map_path: Path | None) -> None:
    class_map = _load_class_map(class_map_path)
    dst_root.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(src_root.rglob("*.csv"))
    if not csv_files:
        console.print(f"[yellow]No CSV files found under {src_root}.[/yellow]")
        return

    for csv_file in csv_files:
        console.print(f"Converting {csv_file.relative_to(src_root)} …")
        width, height = _infer_frame_size(csv_file)
        df = pd.read_csv(csv_file)
        required_cols = {"frame", "id", "x", "y", "w", "h"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"CSV {csv_file} missing columns: {missing}")

        class_col = None
        for candidate in ("class", "label", "cls"):
            if candidate in df.columns:
                class_col = candidate
                break

        sequence_dst = dst_root / csv_file.stem
        sequence_dst.mkdir(parents=True, exist_ok=True)

        for frame_idx, frame_rows in df.groupby("frame"):
            label_file = sequence_dst / f"{int(frame_idx):06d}.txt"
            lines = []
            for _, row in frame_rows.iterrows():
                cls_name = str(row[class_col]) if class_col else "player"
                cls_id = class_map.get(cls_name, class_map.setdefault(cls_name, len(class_map)))
                x_c = (row["x"] + row["w"] / 2) / width
                y_c = (row["y"] + row["h"] / 2) / height
                w_norm = row["w"] / width
                h_norm = row["h"] / height
                lines.append(f"{cls_id} {x_c:.6f} {y_c:.6f} {w_norm:.6f} {h_norm:.6f}")

            label_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        console.print(f"✓ Wrote YOLO labels to {sequence_dst}")


__all__ = ["convert_dataset"]
