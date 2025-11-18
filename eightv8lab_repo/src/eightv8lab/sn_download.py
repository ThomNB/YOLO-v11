"""SoccerNet asset downloader wrapper."""
from __future__ import annotations

import os
from typing import Iterable

from rich.console import Console
from SoccerNet.Downloader import SoccerNetDownloader

from .paths import paths

console = Console()


def download_task(
    task: str,
    splits: Iterable[str],
    with_videos: bool = False,
) -> None:
    """Download SoccerNet assets for the requested task/splits."""

    target_dir = paths.soccer_net / task
    target_dir.mkdir(parents=True, exist_ok=True)
    downloader = SoccerNetDownloader(LocalDirectory=str(paths.soccer_net))

    password = os.getenv("SOCCERNET_PASSWORD")
    if with_videos and not password:
        console.print(
            "[yellow]SOCCERNET_PASSWORD not set. Skipping raw video download.[/yellow]"
        )
        with_videos = False

    for split in splits:
        console.print(f"Downloading task '{task}' split '{split}' …")
        downloader.downloadDataTask(task=task, split=split)
        console.print(f"✓ Labels/devkits stored under {target_dir / split}")

        if with_videos:
            console.print(f"Downloading raw videos for '{split}' …")
            downloader.password = password
            downloader.downloadDataTask(
                task=f"v1/{task}/challenge", split=split, version="RAW"
            )
            console.print("✓ Videos downloaded (if permitted by NDA)")


__all__ = ["download_task"]
