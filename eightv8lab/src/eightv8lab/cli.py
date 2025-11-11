"""Typer CLI entrypoint for eightv8lab."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console

from . import calib as calib_mod
from .convert_mot_to_yolo import convert_dataset
from .metrics import compute_metrics
from .paths import paths
from .project_tracks import project_tracks
from .sn_download import download_task
from .yolo_runner import track_video
from .team_color import (
    cluster_teams,
    extract_track_descriptors,
    render_team_video,
    write_team_columns,
)

app = typer.Typer(help="8v8 soccer analytics toolkit")
console = Console()


@app.command("sn-download")
def sn_download(
    task: str = typer.Option("tracking-2023", help="SoccerNet task name."),
    split: List[str] = typer.Option(
        ["train", "test"], "--split", help="One or more data splits to download."
    ),
    with_videos: bool = typer.Option(
        False, "--with-videos/--no-with-videos", help="Download NDA raw videos."
    ),
) -> None:
    """Download SoccerNet assets via the official downloader."""

    download_task(task=task, splits=split, with_videos=with_videos)


@app.command("labels-convert")
def labels_convert(
    src: Path = typer.Option(..., help="Root folder containing MOT CSV files."),
    dst: Path = typer.Option(..., help="Destination root for YOLO txt folders."),
    class_map: Optional[str] = typer.Option(
        None, help="Optional JSON mapping from class name to class id."
    ),
) -> None:
    """Convert SoccerNet MOT CSV annotations into YOLO format."""

    class_map_path = Path(class_map) if class_map else None
    convert_dataset(src, dst, class_map_path)


@app.command("track")
def track(
    video: Path = typer.Option(paths.data / "8v8.mp4", help="Input video path."),
    model: Path = typer.Option(Path("yolo11n.pt"), help="YOLOv11 weights."),
    tracker: str = typer.Option(
        "bytetrack", help="Tracker backend", case_sensitive=False
    ),
    imgsz: int = typer.Option(1280, help="Inference resolution."),
    device: str = typer.Option("auto", help="Device: auto|mps|cpu"),
) -> None:
    """Run YOLOv11 tracking on the provided video."""

    tracker = tracker.lower()
    df, _ = track_video(
        video_path=video,
        model_path=model,
        tracker=tracker if tracker in {"bytetrack", "botsort"} else "bytetrack",
        imgsz=imgsz,
        device_choice=device,
    )
    output_csv = paths.outputs_tracks / "raw_tracks.csv"
    df.to_csv(output_csv, index=False)
    console.print(f"✓ Raw tracks saved to {output_csv}")


@app.command("calib-click")
def calib_click(
    video: Path = typer.Option(paths.data / "8v8.mp4", help="Video for calibration."),
    frame_idx: int = typer.Option(-1, help="Frame index to display; -1 uses median."),
    field_length_m: float = typer.Option(68.0, help="Pitch length in meters."),
    field_width_m: float = typer.Option(45.0, help="Pitch width in meters."),
) -> None:
    """Manual homography capture via 4-click procedure."""

    idx = None if frame_idx < 0 else frame_idx
    calib_mod.run_calibration(
        video_path=video,
        frame_idx=idx,
        field_length_m=field_length_m,
        field_width_m=field_width_m,
    )


@app.command("project")
def project(
    tracks: Path = typer.Option(paths.outputs_tracks / "raw_tracks.csv"),
    H: Path = typer.Option(paths.calib / "homography.npy", help="Homography path."),
    video: Path = typer.Option(paths.data / "8v8.mp4", help="Video for FPS metadata."),
) -> None:
    """Project detections to the top-down pitch and compute speeds."""

    project_tracks(tracks_csv=tracks, homography_path=H, video_path=video)


@app.command("metrics")
def metrics(
    field_tracks: Path = typer.Option(paths.outputs_field / "tracks_field.csv"),
    zones: str = typer.Option("thirds", help="Zone mode: thirds|custom"),
    zones_config: Optional[str] = typer.Option(
        None, help="Path to custom zones JSON."
    ),
) -> None:
    """Aggregate per-player metrics such as distance and zone dwell time."""

    zones_path = Path(zones_config) if zones_config else None

    compute_metrics(
        field_tracks_csv=field_tracks,
        zone_mode="thirds" if zones != "custom" else "custom",
        zones_config=zones_path,
    )


@app.command("teams")
def teams(
    video: Path = typer.Option(..., help="Input video used for descriptor sampling."),
    tracks: Path = typer.Option(..., help="Raw tracks CSV from the tracking step."),
    seed_a: int = typer.Option(-1, help="Track id to seed team A (optional)."),
    seed_b: int = typer.Option(-1, help="Track id to seed team B (optional)."),
    out_tracks: Optional[Path] = typer.Option(
        None, help="Path to write the tracks CSV with team assignments."
    ),
    out_video: Optional[Path] = typer.Option(
        None, help="Path to write the team-colored annotated video."
    ),
) -> None:
    """Cluster tracks by jersey color and render optional team video."""

    seed_a_val = None if seed_a < 0 else seed_a
    seed_b_val = None if seed_b < 0 else seed_b

    descriptors = extract_track_descriptors(video_path=video, tracks_csv=tracks)
    team_map = cluster_teams(
        descriptors, seed_A=seed_a_val, seed_B=seed_b_val
    )

    out_tracks_path = out_tracks or (paths.outputs_tracks / "tracks_with_teams.csv")
    write_team_columns(tracks_csv=tracks, team_map_df=team_map, out_csv=out_tracks_path)
    console.print(f"✓ Team assignments saved to {out_tracks_path}")

    out_video_path = out_video or (paths.outputs_video / "annotated_teams.mp4")
    render_team_video(
        video_in=video,
        tracks_csv=out_tracks_path,
        team_map_df=team_map,
        video_out=out_video_path,
    )
    console.print(f"✓ Team video saved to {out_video_path}")


@app.command("demo")
def demo() -> None:
    """End-to-end helper: track -> calib -> project -> metrics."""

    default_video = paths.data / "8v8.mp4"
    track(video=default_video)
    calib_click(video=default_video)
    project()
    metrics()
    console.print("Demo pipeline complete. Inspect outputs/ and calib/ directories.")


if __name__ == "__main__":  # pragma: no cover
    app()
