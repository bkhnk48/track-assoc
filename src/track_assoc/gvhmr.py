"""Reading the per-track GVHMR results (hmr4d_results_<track>.pt) of one camera."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HMR4D_PREFIX = "hmr4d_results_"
HMR4D_SUFFIX = ".pt"


@dataclass
class TrackRotations:
    track_id: str
    frame_ids: np.ndarray  # (F,) int
    observed: np.ndarray  # (F,) bool, frames the tracker actually saw the person
    global_orient: np.ndarray  # (F, 3) axis-angle, body -> camera (smpl_params_incam)
    body_pose: np.ndarray  # (F, J, 3) axis-angle, local joint rotations
    sha256: str  # of the file it was read from


def natural_key(text: str):
    """Sort "p2" before "p10"."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text)]


def track_file(camera_dir: str | Path, track_id: str) -> Path:
    return Path(camera_dir) / f"{HMR4D_PREFIX}{track_id}{HMR4D_SUFFIX}"


def list_tracks(camera_dir: str | Path) -> list[str]:
    camera_dir = Path(camera_dir)
    if not camera_dir.is_dir():
        raise FileNotFoundError(f"Camera folder not found: {camera_dir}")
    ids = [p.name[len(HMR4D_PREFIX):-len(HMR4D_SUFFIX)] for p in camera_dir.glob(f"{HMR4D_PREFIX}*{HMR4D_SUFFIX}")]
    return sorted(ids, key=natural_key)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def input_hashes(camera_dir: str | Path) -> dict[str, str]:
    """track id -> sha256 of its hmr4d_results file."""
    return {t: sha256_file(track_file(camera_dir, t)) for t in list_tracks(camera_dir)}


def load_track(camera_dir: str | Path, track_id: str) -> TrackRotations:
    path = track_file(camera_dir, track_id)
    if not path.exists():
        raise FileNotFoundError(f"GVHMR result not found: {path}")
    r = _torch_load(path)
    if not isinstance(r, dict) or "smpl_params_incam" not in r:
        raise ValueError(f"{path}: expected a GVHMR result with 'smpl_params_incam'.")
    params = r["smpl_params_incam"]
    global_orient = _np(params["global_orient"], np.float64).reshape(-1, 3)
    n = global_orient.shape[0]
    body_pose = _np(params["body_pose"], np.float64).reshape(n, -1, 3)
    frame_ids = _np(r["frame_ids"], np.int64).reshape(-1) if "frame_ids" in r else np.arange(n)
    observed = _np(r["observed_mask"], bool).reshape(-1) if "observed_mask" in r else np.ones(n, bool)
    if frame_ids.shape[0] != n or observed.shape[0] != n:
        raise ValueError(f"{path}: frame_ids / observed_mask do not have one entry per frame ({n}).")
    return TrackRotations(track_id, frame_ids, observed, global_orient, body_pose, sha256_file(path))


def load_camera(camera_dir: str | Path) -> dict[str, TrackRotations]:
    tracks = list_tracks(camera_dir)
    if not tracks:
        raise FileNotFoundError(f"No {HMR4D_PREFIX}<track>{HMR4D_SUFFIX} file in {camera_dir}")
    return {t: load_track(camera_dir, t) for t in tracks}


def _np(x, dtype) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=dtype)


def _torch_load(path: Path):
    try:
        import torch
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "track-assoc needs torch to read GVHMR's .pt results: install it (pip install track-assoc[torch]) "
            "or use the environment GVHMR runs in."
        ) from e
    # weights_only=True only rebuilds tensors and containers: no code from the file is executed.
    return torch.load(path, map_location="cpu", weights_only=True)
