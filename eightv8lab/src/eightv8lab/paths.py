"""Centralized filesystem helpers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    """Resolves and prepares all project directories."""

    root: Path = Path(__file__).resolve().parents[2]

    @property
    def src(self) -> Path:
        return self.root / "src"

    @property
    def data(self) -> Path:
        path = self.root / "data"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def outputs(self) -> Path:
        path = self.root / "outputs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def outputs_video(self) -> Path:
        path = self.outputs / "video"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def outputs_tracks(self) -> Path:
        path = self.outputs / "tracks"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def outputs_field(self) -> Path:
        path = self.outputs / "field"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def outputs_metrics(self) -> Path:
        path = self.outputs / "metrics"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def calib(self) -> Path:
        path = self.root / "calib"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def soccer_net(self) -> Path:
        path = self.data / "SoccerNet"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def yolo_labels(self) -> Path:
        path = self.data / "YOLO"
        path.mkdir(parents=True, exist_ok=True)
        return path


paths = ProjectPaths()

__all__ = ["paths", "ProjectPaths"]
