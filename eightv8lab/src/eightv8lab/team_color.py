"""Team color clustering utilities for eightv8lab."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np
import pandas as pd

try:  # pragma: no cover - optional dependency
    from sklearn.cluster import KMeans as _SKKMeans

    _HAS_SK = True
except Exception:  # pragma: no cover - optional dependency
    _SKKMeans = None
    _HAS_SK = False

TEAM_COLORS = {
    "A": (40, 160, 255),
    "B": (80, 220, 60),
    "UNK": (200, 200, 200),
}


def _resolve_column(columns: Iterable[str], candidates: Iterable[str]) -> str:
    lowered = {col.lower(): col for col in columns}
    for name in candidates:
        key = name.lower()
        if key in lowered:
            return lowered[key]
    raise KeyError(f"Could not find columns matching {tuple(candidates)}")


def _clip_bbox(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> tuple[int, int, int, int]:
    xa = max(0, min(width - 1, int(round(min(x1, x2)))))
    xb = max(0, min(width - 1, int(round(max(x1, x2)))))
    ya = max(0, min(height - 1, int(round(min(y1, y2)))))
    yb = max(0, min(height - 1, int(round(max(y1, y2)))))
    if xb <= xa:
        xb = min(width - 1, xa + 1)
    if yb <= ya:
        yb = min(height - 1, ya + 1)
    return xa, ya, xb, yb


def _apply_color_mask(crop: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    return (s > 40) & (v > 30) & (v < 230)


def extract_track_descriptors(
    video_path: Path,
    tracks_csv: Path,
    max_tracks: Optional[int] = None,
) -> pd.DataFrame:
    """Extract LAB color descriptors per track from video + detection tracks."""

    if not video_path.exists():
        raise FileNotFoundError(video_path)
    if not tracks_csv.exists():
        raise FileNotFoundError(tracks_csv)

    tracks_df = pd.read_csv(tracks_csv)
    if tracks_df.empty:
        raise ValueError("Tracks CSV is empty.")

    frame_col = _resolve_column(tracks_df.columns, ("frame", "frame_idx"))
    track_col = _resolve_column(tracks_df.columns, ("track_id", "id"))
    x1_col = _resolve_column(tracks_df.columns, ("x1", "left"))
    y1_col = _resolve_column(tracks_df.columns, ("y1", "top"))
    x2_col = _resolve_column(tracks_df.columns, ("x2", "right"))
    y2_col = _resolve_column(tracks_df.columns, ("y2", "bottom"))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    descriptors: list[dict[str, float | int]] = []
    processed = 0
    for track_id, group in tracks_df.groupby(track_col):
        if max_tracks is not None and processed >= max_tracks:
            break
        group = group.sort_values(frame_col).head(12)
        a_pixels: list[np.ndarray] = []
        b_pixels: list[np.ndarray] = []
        for _, row in group.iterrows():
            frame_idx = int(row[frame_col])
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            xa, ya, xb, yb = _clip_bbox(row[x1_col], row[y1_col], row[x2_col], row[y2_col], width, height)
            h = yb - ya
            if h <= 2:
                continue
            top_skip = int(round(0.1 * h))
            body_portion = int(round(0.6 * h))
            y_start = min(yb, ya + top_skip)
            y_end = min(yb, y_start + body_portion)
            if y_end - y_start < 4:
                continue
            crop = frame[y_start:y_end, xa:xb]
            if crop.size == 0:
                continue
            mask = _apply_color_mask(crop)
            if mask.sum() < 50:
                continue
            lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
            a_pixels.append(lab[:, :, 1][mask])
            b_pixels.append(lab[:, :, 2][mask])
        if a_pixels:
            all_a = np.concatenate(a_pixels)
            all_b = np.concatenate(b_pixels)
            descriptors.append(
                {
                    "track_id": int(track_id),
                    "a_med": float(np.median(all_a)),
                    "b_med": float(np.median(all_b)),
                    "samples": int(len(a_pixels)),
                }
            )
            processed += 1
    cap.release()

    if not descriptors:
        raise ValueError("No descriptors extracted (insufficient valid samples).")
    return pd.DataFrame(descriptors)


def _kmeans_numpy(
    X: np.ndarray,
    init_centers: Optional[np.ndarray] = None,
    n_init: int = 5,
    max_iter: int = 100,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    n_samples = X.shape[0]
    if n_samples < 2:
        labels = np.zeros(n_samples, dtype=int)
        centers = np.tile(X.mean(axis=0, keepdims=True), (2, 1))
        return labels, centers

    best_labels = None
    best_centers = None
    best_inertia = np.inf

    def _fit_once(centers: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        centers = centers.copy()
        for _ in range(max_iter):
            distances = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
            labels = distances.argmin(axis=1)
            new_centers = centers.copy()
            for k in range(2):
                members = X[labels == k]
                if len(members) == 0:
                    new_centers[k] = X[rng.integers(0, n_samples)]
                else:
                    new_centers[k] = members.mean(axis=0)
            if np.allclose(new_centers, centers):
                centers = new_centers
                break
            centers = new_centers
        distances = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        labels = distances.argmin(axis=1)
        inertia = float((distances[np.arange(n_samples), labels] ** 2).sum())
        return labels, centers, inertia

    if init_centers is not None:
        labels, centers, inertia = _fit_once(init_centers)
        best_labels, best_centers, best_inertia = labels, centers, inertia
    else:
        for _ in range(n_init):
            idx = rng.choice(n_samples, size=2, replace=False)
            centers0 = X[idx]
            labels, centers, inertia = _fit_once(centers0)
            if inertia < best_inertia:
                best_inertia = inertia
                best_labels = labels
                best_centers = centers

    assert best_labels is not None and best_centers is not None
    return best_labels, best_centers


def cluster_teams(
    desc_df: pd.DataFrame,
    seed_A: Optional[int] = None,
    seed_B: Optional[int] = None,
    outlier_thresh: float = 18.0,
) -> pd.DataFrame:
    """Cluster descriptor dataframe into two jersey-color teams with optional seeds."""

    if desc_df.empty:
        raise ValueError("Descriptor dataframe is empty.")

    X = desc_df[["a_med", "b_med"]].to_numpy(dtype=np.float32)
    if len(desc_df) == 1:
        single = desc_df.copy()
        single["cluster"] = 0
        single["dist"] = 0.0
        single["team"] = "A"
        return single

    init_centers = None
    if seed_A is not None and seed_B is not None:
        lookup = desc_df.set_index("track_id")
        if seed_A in lookup.index and seed_B in lookup.index:
            init_centers = np.vstack(
                [
                    lookup.loc[seed_A, ["a_med", "b_med"]],
                    lookup.loc[seed_B, ["a_med", "b_med"]],
                ]
            ).astype(np.float32)

    if _HAS_SK:
        if init_centers is not None:
            model = _SKKMeans(
                n_clusters=2,
                init=init_centers,
                n_init=1,
                random_state=0,
            )
        else:
            model = _SKKMeans(
                n_clusters=2,
                n_init=10,
                random_state=0,
            )
        labels = model.fit_predict(X)
        centers = model.cluster_centers_
    else:
        labels, centers = _kmeans_numpy(X, init_centers=init_centers, random_state=0)

    order = np.argsort(centers[:, 0])
    cluster_to_team = {order[0]: "A", order[1]: "B"}
    remap = {old: idx for idx, old in enumerate(order)}
    dists = np.linalg.norm(X - centers[labels], axis=1)
    teams = np.array([cluster_to_team[label] for label in labels], dtype=object)
    teams[dists > outlier_thresh] = "UNK"

    result = desc_df.copy()
    result["cluster"] = [remap[label] for label in labels]
    result["dist"] = dists
    result["team"] = teams
    return result


def write_team_columns(tracks_csv: Path, team_map_df: pd.DataFrame, out_csv: Path) -> None:
    """Merge team assignment into the tracks CSV and persist the result."""

    df = pd.read_csv(tracks_csv)
    if df.empty:
        raise ValueError("Tracks CSV is empty, nothing to annotate.")
    track_col = _resolve_column(df.columns, ("track_id", "id"))
    merged = df.copy()
    merged["track_id"] = merged[track_col].astype(int)
    team_subset = team_map_df[["track_id", "team"]].drop_duplicates()
    merged = merged.merge(team_subset, on="track_id", how="left")
    merged["team"] = merged["team"].fillna("UNK")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False)


def render_team_video(
    video_in: Path,
    tracks_csv: Path,
    team_map_df: pd.DataFrame,
    video_out: Path,
    fps: Optional[float] = None,
) -> None:
    """Render an annotated video with TEAM-track_id overlays."""

    if not video_in.exists():
        raise FileNotFoundError(video_in)

    df = pd.read_csv(tracks_csv)
    if df.empty:
        raise ValueError("Tracks CSV is empty.")

    frame_col = _resolve_column(df.columns, ("frame", "frame_idx"))
    track_col = _resolve_column(df.columns, ("track_id", "id"))
    x1_col = _resolve_column(df.columns, ("x1", "left"))
    y1_col = _resolve_column(df.columns, ("y1", "top"))
    x2_col = _resolve_column(df.columns, ("x2", "right"))
    y2_col = _resolve_column(df.columns, ("y2", "bottom"))

    team_lookup = {int(row.track_id): row.team for row in team_map_df.itertuples()}
    frame_groups = {int(frame): group for frame, group in df.groupby(frame_col)}

    cap = cv2.VideoCapture(str(video_in))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_in}")

    actual_fps = fps or cap.get(cv2.CAP_PROP_FPS)
    if actual_fps is None or actual_fps <= 0:
        actual_fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(video_out), fourcc, actual_fps, (width, height))

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        rows = frame_groups.get(frame_idx)
        if rows is not None:
            for _, row in rows.iterrows():
                track_id = int(row[track_col])
                team = team_lookup.get(track_id, "UNK")
                color = TEAM_COLORS.get(team, TEAM_COLORS["UNK"])
                xa, ya, xb, yb = _clip_bbox(row[x1_col], row[y1_col], row[x2_col], row[y2_col], width, height)
                cv2.rectangle(frame, (xa, ya), (xb, yb), color, 2)
                label = f"{team}-{track_id}"
                cv2.putText(
                    frame,
                    label,
                    (xa, max(0, ya - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()


__all__ = [
    "extract_track_descriptors",
    "cluster_teams",
    "write_team_columns",
    "render_team_video",
]
