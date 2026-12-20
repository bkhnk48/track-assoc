"""
Reading the GVHMR results of one camera.

A camera source is one of:
  - a folder of per-track files: <folder>/hmr4d_results_<track>.pt (GVHMR's per-person output);
  - a GVHMR multi-person bundle, given as the file itself or found in the folder as gvhmr_results.pkl,
    *_wham/wham_*.pkl or a single *.pkl: {"format": "gvhmr-...", "people": {<track>: {...}}, ...}.
Both hold the same entries per track (smpl_params_incam, frame_ids, observed_mask, ...). A folder holding
both uses the per-track files.

Every track gets a content hash of exactly what the matching reads (global_orient, body_pose, frame_ids,
observed_mask), so the per-track files and a bundle of the same GVHMR run give the same hash, and an
association file made from one is valid for the other.

Pickles are never unpickled freely: a bundle is read by an unpickler that only rebuilds numpy arrays
(any other import is refused, so no code from the file runs), or by torch.load(weights_only=True) when it
is a torch zip file.
"""

from __future__ import annotations

import hashlib
import io
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HMR4D_PREFIX = "hmr4d_results_"
HMR4D_SUFFIX = ".pt"
BUNDLE_NAME = "gvhmr_results.pkl"
CONTENT_HASH_PREFIX = "content-sha256:"
FILE_HASH_PREFIX = "sha256:"  # file hashes written by track-assoc 1.0.0


@dataclass
class TrackRotations:
    track_id: str
    frame_ids: np.ndarray  # (F,) int
    observed: np.ndarray  # (F,) bool, frames the tracker actually saw the person
    global_orient: np.ndarray  # (F, 3) axis-angle, body -> camera (smpl_params_incam)
    body_pose: np.ndarray  # (F, J, 3) axis-angle, local joint rotations
    content_hash: str  # of what the matching reads, the same for per-track files and bundles
    source: Path | None = None  # file it was read from
    file_sha256: str | None = None  # sha256 of its hmr4d_results file (per-track files only)


@dataclass(frozen=True)
class CameraSource:
    kind: str  # "pt_dir" or "bundle"
    path: Path  # the folder of per-track files, or the bundle file


def natural_key(text: str):
    """Sort "p2" before "p10"."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text)]


def track_file(camera_dir: str | Path, track_id: str) -> Path:
    return Path(camera_dir) / f"{HMR4D_PREFIX}{track_id}{HMR4D_SUFFIX}"


def resolve_source(source: str | Path) -> CameraSource:
    """Where the GVHMR results of a camera are: per-track files or a bundle (module docstring)."""
    p = Path(source)
    if p.is_file():
        return CameraSource("bundle", p)
    if not p.is_dir():
        raise FileNotFoundError(f"Camera source not found: {p}")
    if any(p.glob(f"{HMR4D_PREFIX}*{HMR4D_SUFFIX}")):
        return CameraSource("pt_dir", p)
    if (p / BUNDLE_NAME).is_file():
        return CameraSource("bundle", p / BUNDLE_NAME)
    for pattern in ("*_wham/wham_*.pkl", "*.pkl"):
        found = sorted(p.glob(pattern))
        if len(found) == 1:
            return CameraSource("bundle", found[0])
        if len(found) > 1:
            raise ValueError(f"Several GVHMR bundles in {p} ({[f.name for f in found]}): pass the file itself.")
    raise FileNotFoundError(
        f"No GVHMR results in {p}: expected {HMR4D_PREFIX}<track>{HMR4D_SUFFIX} files or a bundle ({BUNDLE_NAME})."
    )


def list_tracks(source: str | Path) -> list[str]:
    return list(load_camera(source))


def load_camera(source: str | Path) -> dict[str, TrackRotations]:
    """track id -> rotations, from per-track files or a bundle."""
    src = resolve_source(source)
    if src.kind == "pt_dir":
        ids = sorted(
            (f.name[len(HMR4D_PREFIX):-len(HMR4D_SUFFIX)] for f in src.path.glob(f"{HMR4D_PREFIX}*{HMR4D_SUFFIX}")),
            key=natural_key,
        )
        return {t: load_track(src.path, t) for t in ids}
    return _load_bundle(src.path)


def load_track(camera_dir: str | Path, track_id: str) -> TrackRotations:
    path = track_file(camera_dir, track_id)
    if not path.exists():
        raise FileNotFoundError(f"GVHMR result not found: {path}")
    r = _torch_load(path)
    if not isinstance(r, dict):
        raise ValueError(f"{path}: expected a GVHMR result (a dict), got {type(r).__name__}.")
    track = _track_from_entry(track_id, r, path)
    track.file_sha256 = sha256_file(path)
    return track


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return FILE_HASH_PREFIX + h.hexdigest()


def content_hash(global_orient, body_pose, frame_ids, observed) -> str:
    """sha256 of what the matching reads, in a fixed layout, whatever file it came from."""
    n = np.asarray(frame_ids).reshape(-1).shape[0]
    h = hashlib.sha256(b"track-assoc/content/1\0")
    for name, arr, dtype, shape in (
        ("global_orient", global_orient, "<f4", (n, 3)),
        ("body_pose", body_pose, "<f4", (n, -1)),
        ("frame_ids", frame_ids, "<i8", (n,)),
        ("observed_mask", observed, "|u1", (n,)),
    ):
        a = np.ascontiguousarray(np.asarray(arr).astype(dtype).reshape(shape))
        h.update(f"{name}:{a.shape}\0".encode())
        h.update(a.tobytes())
    return CONTENT_HASH_PREFIX + h.hexdigest()


def _track_from_entry(track_id: str, entry: dict, source: Path) -> TrackRotations:
    params = entry.get("smpl_params_incam")
    if params is None:
        for nested in ("gvhmr", "pred", "result"):
            if isinstance(entry.get(nested), dict) and "smpl_params_incam" in entry[nested]:
                params = entry[nested]["smpl_params_incam"]
                break
    if not isinstance(params, dict) or "global_orient" not in params or "body_pose" not in params:
        raise ValueError(f"{source}: track {track_id!r} has no smpl_params_incam global_orient / body_pose.")
    go_raw = _np(params["global_orient"])
    bp_raw = _np(params["body_pose"])
    n = go_raw.reshape(-1, 3).shape[0]
    frame_ids = _np(entry["frame_ids"]).astype(np.int64).reshape(-1) if "frame_ids" in entry else np.arange(n)
    observed = _np(entry["observed_mask"]).astype(bool).reshape(-1) if "observed_mask" in entry else np.ones(n, bool)
    if frame_ids.shape[0] != n or observed.shape[0] != n:
        raise ValueError(f"{source}: track {track_id!r}: frame_ids / observed_mask do not have one entry per frame ({n}).")
    return TrackRotations(
        track_id=track_id,
        frame_ids=frame_ids,
        observed=observed,
        global_orient=go_raw.astype(np.float64).reshape(n, 3),
        body_pose=bp_raw.astype(np.float64).reshape(n, -1, 3),
        content_hash=content_hash(go_raw, bp_raw, frame_ids, observed),
        source=source,
    )


def _load_bundle(path: Path) -> dict[str, TrackRotations]:
    raw = load_pickle_safe(path)
    people = raw.get("people") if isinstance(raw, dict) else None
    if isinstance(people, list):
        people = {
            str(e.get("person_id", e.get("track_id", e.get("id", f"p{i}")))): e
            for i, e in enumerate(people)
            if isinstance(e, dict)
        }
    if not isinstance(people, dict) or not people:
        raise ValueError(f"{path} is not a GVHMR bundle: expected a dict with a non-empty 'people' entry.")
    fmt = raw.get("format")
    if fmt is not None and not str(fmt).startswith("gvhmr"):
        raise ValueError(f"{path}: unsupported bundle format {fmt!r} (expected 'gvhmr-...').")
    by_id = {str(k): v for k, v in people.items()}
    return {t: _track_from_entry(t, by_id[t], path) for t in sorted(by_id, key=natural_key)}


# Only numpy arrays and scalars can be rebuilt from a bundle pickle.
_ALLOWED_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class _NumpyOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(
                f"refused to import {module}.{name}: GVHMR bundles are read with numpy arrays only "
                "(WHAM / joblib pickles are not supported)"
            )
        if module.startswith("numpy.core.") and int(np.__version__.split(".")[0]) >= 2:
            module = module.replace("numpy.core.", "numpy._core.", 1)
        return super().find_class(module, name)


def load_pickle_safe(path: str | Path):
    """Loads a bundle without running code from it: numpy-only unpickler, or torch weights_only for zips."""
    data = Path(path).read_bytes()
    if data[:4] == b"PK\x03\x04":  # torch.save zip file: weights_only, plus the numpy array constructors
        import torch

        with torch.serialization.safe_globals(_numpy_safe_globals()):
            return _torch_load(Path(path))
    return _NumpyOnlyUnpickler(io.BytesIO(data)).load()


def _numpy_safe_globals() -> list:
    import importlib

    import warnings

    allowed = [np.ndarray, np.dtype]
    for module in ("numpy._core.multiarray", "numpy.core.multiarray"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)  # numpy.core is an alias in numpy 2
                m = importlib.import_module(module)
        except ImportError:
            continue
        allowed += [getattr(m, n) for n in ("_reconstruct", "scalar") if hasattr(m, n)]
    allowed += [type(np.dtype(t)) for t in ("f2", "f4", "f8", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "b1")]
    return allowed


def _np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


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
