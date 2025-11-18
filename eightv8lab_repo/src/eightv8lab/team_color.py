"""Team color clustering utilities for eightv8lab."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Optional

import cv2
import numpy as np
import pandas as pd

def _filter_person_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows corresponding to YOLO "person" detections (class id 0)."""

    try:
        cls_col = _resolve_column(df.columns, ("cls", "class", "class_id", "label"))
    except KeyError:
        return df
    return df[df[cls_col].astype(int) == 0]


try:  # pragma: no cover - optional dependency
    from sklearn.cluster import KMeans as _SKKMeans

    _HAS_SK = True
except Exception:  # pragma: no cover - keep working without sklearn
    _SKKMeans = None
    _HAS_SK = False

BINS = 24
BIN_CENTERS = np.linspace(0, 180, BINS, endpoint=False) + (180 / BINS) / 2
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


def coerce_xyxy(row: pd.Series, width: int, height: int) -> tuple[int, int, int, int]:
    """Return clipped xyxy coordinates regardless of stored bbox format."""

    cols = {c.lower(): c for c in row.index}
    if {"x1", "y1", "x2", "y2"}.issubset(cols):
        x1 = float(row[cols["x1"]])
        y1 = float(row[cols["y1"]])
        x2 = float(row[cols["x2"]])
        y2 = float(row[cols["y2"]])
    elif {"x", "y", "w", "h"}.issubset(cols):
        x1 = float(row[cols["x"]])
        y1 = float(row[cols["y"]])
        w = float(row[cols["w"]])
        h = float(row[cols["h"]])
        x2 = x1 + w
        y2 = y1 + h
    else:
        raise KeyError("Bounding box columns missing; expected x1/y1/x2/y2 or x/y/w/h.")

    xa = int(max(0, min(width - 1, min(x1, x2))))
    xb = int(max(0, min(width - 1, max(x1, x2))))
    ya = int(max(0, min(height - 1, min(y1, y2))))
    yb = int(max(0, min(height - 1, max(y1, y2))))
    if xb <= xa:
        xb = min(width - 1, xa + 1)
    if yb <= ya:
        yb = min(height - 1, ya + 1)
    return xa, ya, xb, yb


def torso_crop(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """Return a torso-focused crop within the supplied bbox."""

    h = y2 - y1
    w = x2 - x1
    if w <= 2 or h <= 2:
        return frame[0:0, 0:0]
    cx1 = x1 + int(0.20 * w)
    cx2 = x1 + int(0.80 * w)
    cy1 = y1 + int(0.15 * h)
    cy2 = y1 + int(0.55 * h)
    cx1, cx2 = max(0, min(frame.shape[1], cx1)), max(0, min(frame.shape[1], cx2))
    cy1, cy2 = max(0, min(frame.shape[0], cy1)), max(0, min(frame.shape[0], cy2))
    if cx2 <= cx1 or cy2 <= cy1:
        return frame[0:0, 0:0]
    return frame[cy1:cy2, cx1:cx2]


def hue_hist_descriptor(bgr_crop: np.ndarray, bins: int = BINS) -> Optional[np.ndarray]:
    """Compute a normalized hue histogram descriptor for a crop."""

    if bgr_crop.size == 0:
        return None
    h, w = bgr_crop.shape[:2]
    if max(h, w) > 96:
        if w >= h:
            new_w = 96
            new_h = max(1, int(round(h * 96 / w)))
        else:
            new_h = 96
            new_w = max(1, int(round(w * 96 / h)))
        bgr_crop = cv2.resize(bgr_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)
    grass = (H >= 35) & (H <= 85) & (S > 60) & (V > 40)
    mask = (~grass) & (S > 40) & (V > 40)
    hvals = H[mask]
    if hvals.size < 20:
        return None
    hist, _ = np.histogram(hvals, bins=bins, range=(0, 180))
    hist = hist.astype(np.float32)
    hist /= float(hist.sum() + 1e-6)
    return hist


@dataclass
class OnlineTeamCluster:
    """Online clustering utility with EMA smoothing for descriptors."""

    k: int = 2
    warmup_frames: int = 120
    ema: float = 0.15
    min_ids: int = 16
    frame_idx: int = 0
    track_desc: Dict[int, np.ndarray] = field(default_factory=dict)
    centers: Optional[np.ndarray] = None
    id2label: Dict[int, int] = field(default_factory=dict)

    def update(self, track_id: int, desc: Optional[np.ndarray]) -> None:
        if desc is None:
            return
        prev = self.track_desc.get(track_id)
        if prev is None:
            self.track_desc[track_id] = desc.astype(np.float32)
        else:
            self.track_desc[track_id] = (1 - self.ema) * prev + self.ema * desc

    def _kmeans(self, X: np.ndarray) -> np.ndarray:
        labels, centers = _run_kmeans(X)
        self.centers = centers
        return labels

    def maybe_cluster(self, force: bool = False) -> None:
        self.frame_idx += 1
        if self.centers is not None and not force:
            return
        if not force:
            if self.frame_idx < self.warmup_frames:
                return
            if len(self.track_desc) < self.min_ids:
                return
        if len(self.track_desc) < self.k:
            return
        X = np.stack(list(self.track_desc.values()), axis=0)
        labels = self._kmeans(X)
        for tid, lab in zip(self.track_desc.keys(), labels.tolist(), strict=False):
            self.id2label[int(tid)] = int(lab)

    def label(self, track_id: int) -> Optional[int]:
        return self.id2label.get(track_id)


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
            for k in range(centers.shape[0]):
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
            idx = rng.choice(n_samples, size=min(2, n_samples), replace=False)
            centers0 = X[idx]
            if centers0.shape[0] < 2:
                centers0 = np.vstack([centers0, centers0])
            labels, centers, inertia = _fit_once(centers0)
            if inertia < best_inertia:
                best_inertia = inertia
                best_labels = labels
                best_centers = centers

    assert best_labels is not None and best_centers is not None
    return best_labels, best_centers


def _run_kmeans(
    X: np.ndarray,
    init_centers: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    if _HAS_SK:
        if init_centers is not None:
            model = _SKKMeans(n_clusters=2, init=init_centers, n_init=1, random_state=0)
        else:
            model = _SKKMeans(n_clusters=2, n_init=10, random_state=0)
        labels = model.fit_predict(X)
        return labels, model.cluster_centers_
    return _kmeans_numpy(X, init_centers=init_centers)


def extract_track_descriptors(
    video_path: Path,
    tracks_csv: Path,
    max_tracks: Optional[int] = None,
) -> pd.DataFrame:
    """Extract hue-histogram descriptors per track from the provided video."""

    if not video_path.exists():
        raise FileNotFoundError(video_path)
    if not tracks_csv.exists():
        raise FileNotFoundError(tracks_csv)

    tracks_df = pd.read_csv(tracks_csv)
    tracks_df = _filter_person_rows(tracks_df)
    if tracks_df.empty:
        raise ValueError("Tracks CSV is empty after filtering for person detections.")

    frame_col = _resolve_column(tracks_df.columns, ("frame", "frame_idx"))
    track_col = _resolve_column(tracks_df.columns, ("track_id", "id"))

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
        hist_samples: list[np.ndarray] = []
        for _, row in group.iterrows():
            frame_idx = int(row[frame_col])
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            try:
                xa, ya, xb, yb = coerce_xyxy(row, width, height)
            except KeyError:
                continue
            crop = torso_crop(frame, xa, ya, xb, yb)
            hist = hue_hist_descriptor(crop)
            if hist is not None:
                hist_samples.append(hist)
        if hist_samples:
            desc = np.mean(hist_samples, axis=0)
            desc /= float(desc.sum() + 1e-6)
            entry = {f"hist_{i}": float(val) for i, val in enumerate(desc)}
            entry["track_id"] = int(track_id)
            entry["samples"] = int(len(hist_samples))
            descriptors.append(entry)
            processed += 1
    cap.release()

    if not descriptors:
        raise ValueError("No descriptors extracted (insufficient valid samples).")
    return pd.DataFrame(descriptors)


def cluster_teams(
    desc_df: pd.DataFrame,
    seed_A: Optional[int] = None,
    seed_B: Optional[int] = None,
    outlier_thresh: float = 18.0,
) -> pd.DataFrame:
    """Cluster descriptor dataframe into jersey-color teams using hue histograms."""

    if desc_df.empty:
        raise ValueError("Descriptor dataframe is empty.")

    hist_cols = sorted(col for col in desc_df.columns if col.startswith("hist_"))
    if not hist_cols:
        raise ValueError("Descriptor dataframe is missing histogram columns.")

    if len(desc_df) == 1:
        single = desc_df.copy()
        single["cluster"] = 0
        single["dist"] = 0.0
        single["team"] = "A"
        return single

    features = desc_df[hist_cols].to_numpy(dtype=np.float32)

    cluster = OnlineTeamCluster(k=2, warmup_frames=0, ema=0.15, min_ids=2)
    for track_id, row in desc_df.set_index("track_id")[hist_cols].iterrows():
        cluster.update(int(track_id), row.to_numpy(dtype=np.float32))
    cluster.maybe_cluster(force=True)

    if cluster.centers is not None and len(cluster.id2label) == len(desc_df):
        labels = np.array([cluster.id2label[int(t)] for t in desc_df["track_id"]], dtype=int)
        centers = cluster.centers
    else:
        init_centers = None
        if seed_A is not None and seed_B is not None:
            lookup = desc_df.set_index("track_id")[hist_cols]
            if seed_A in lookup.index and seed_B in lookup.index:
                init_centers = np.vstack(
                    [
                        lookup.loc[seed_A].to_numpy(dtype=np.float32),
                        lookup.loc[seed_B].to_numpy(dtype=np.float32),
                    ]
                )
        labels, centers = _run_kmeans(features, init_centers=init_centers)

    dists = np.linalg.norm(features - centers[labels], axis=1)
    cluster_mean_hue = centers @ BIN_CENTERS
    order = np.argsort(cluster_mean_hue)
    cluster_to_team = {order[0]: "A", order[1]: "B"}

    track_label_map = dict(zip(desc_df["track_id"], labels, strict=False))
    if seed_A is not None and seed_A in track_label_map:
        cluster_to_team[track_label_map[seed_A]] = "A"
    if seed_B is not None and seed_B in track_label_map:
        cluster_to_team[track_label_map[seed_B]] = "B"

    teams = np.array([cluster_to_team.get(label, "UNK") for label in labels], dtype=object)
    teams[dists > outlier_thresh] = "UNK"

    result = desc_df.copy()
    result["cluster"] = labels
    result["dist"] = dists
    result["team"] = teams
    return result


def write_team_columns(tracks_csv: Path, team_map_df: pd.DataFrame, out_csv: Path) -> None:
    """Merge team assignment into the tracks CSV and persist the result."""

    df = pd.read_csv(tracks_csv)
    df = _filter_person_rows(df)
    if df.empty:
        raise ValueError("Tracks CSV is empty after filtering for person detections.")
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
    df = _filter_person_rows(df)
    if df.empty:
        raise ValueError("Tracks CSV is empty after filtering for person detections.")

    frame_col = _resolve_column(df.columns, ("frame", "frame_idx"))
    track_col = _resolve_column(df.columns, ("track_id", "id"))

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
                try:
                    xa, ya, xb, yb = coerce_xyxy(row, width, height)
                except KeyError:
                    continue
                color = TEAM_COLORS.get(team, TEAM_COLORS["UNK"])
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
    "OnlineTeamCluster",
    "cluster_teams",
    "extract_track_descriptors",
    "render_team_video",
    "write_team_columns",
    "hue_hist_descriptor",
    "torso_crop",
]
