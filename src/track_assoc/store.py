"""
Association files: one JSON file per unordered pair of cameras, shared by every method.

    <store_dir>/v<major>[-<params hash>]/<camA>__<camB>.json      camA < camB

store_dir defaults to <folder holding the two camera folders>/track_assoc, e.g.
<data_root>/001_mma5/track_assoc/v1/cam19__cam20.json. A camera given as a bundle file has as camera folder
its nearest parent folder named like the camera (exo/cam20/<x>_wham/wham_<x>.pkl -> exo/cam20), else the
folder holding the file.

get_or_create() reads the file when it exists and was made from the same GVHMR results (content hash of
what the matching reads from every track, the same for per-track .pt files and a bundle pkl of one GVHMR
run), algorithm major version and parameters; otherwise it computes the matching and writes the file.
Whoever runs first creates it, the others read it:
  - the matching only depends on the GVHMR results, so it is the same whoever computes it;
  - the file is written to a temporary file then renamed, so a reader never sees half a file, and two
    processes writing at once write the same content;
  - other parameters or another algorithm major version go to another folder and never overwrite it;
  - a file made from other GVHMR results (GVHMR run again) is reported, not silently reused; a camera
    without any GVHMR result (keypoints only) cannot be checked, and the file is trusted;
  - a file written by track-assoc 1.0.0 (sha256 of the .pt files) is checked against the .pt files and
    then rewritten with content hashes; against a bundle it cannot be checked, and is trusted.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from ._version import ALGORITHM_MAJOR, ALGORITHM_NAME, SCHEMA, __version__
from .gvhmr import CONTENT_HASH_PREFIX, FILE_HASH_PREFIX, load_camera, natural_key, resolve_source
from .matching import DEFAULT_PARAMS, AssociationParams, associate_pair

DEFAULT_STORE_NAME = "track_assoc"


class StaleAssociationError(RuntimeError):
    """The association file was made from other GVHMR results than the ones on disk now."""


@dataclass
class Association:
    sequence: str
    cameras: tuple[str, str]  # sorted
    # shared subject id -> {"tracks": {camera: track}, "cost_deg", "c_rot_deg", "c_pose_deg", "overlap_frames"}
    subjects: dict[str, dict]
    unmatched: dict[str, list[str]]  # camera -> tracks matched to nothing in the other camera
    costs: list[dict]  # cost of every pair of tracks
    # camera -> track -> content hash of what the matching reads ("sha256:" file hashes in files of 1.0.0)
    inputs: dict[str, dict[str, str]]
    algorithm: dict  # {"name", "version", "params"}
    path: Path | None = field(default=None, compare=False)  # file it was read from or written to
    created: bool = field(default=False, compare=False)  # True when this call computed it

    def track_map(self, camera: str) -> dict[str, str]:
        """track of `camera` -> shared subject id, for the matched tracks."""
        self._check_camera(camera)
        return {s["tracks"][camera]: sid for sid, s in self.subjects.items()}

    def match(self, from_camera: str, to_camera: str) -> dict[str, str]:
        """track of `from_camera` -> track of `to_camera`, for the matched tracks."""
        self._check_camera(from_camera)
        self._check_camera(to_camera)
        return {s["tracks"][from_camera]: s["tracks"][to_camera] for s in self.subjects.values()}

    def _check_camera(self, camera: str):
        if camera not in self.cameras:
            raise KeyError(f"Camera {camera!r} is not in this association {list(self.cameras)}")

    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "algorithm": self.algorithm,
            "sequence": self.sequence,
            "cameras": list(self.cameras),
            "inputs": self.inputs,
            "subjects": self.subjects,
            "unmatched": self.unmatched,
            "costs": self.costs,
        }

    @classmethod
    def from_dict(cls, d: dict, path: Path | None = None) -> "Association":
        if d.get("schema") != SCHEMA:
            raise ValueError(f"{path or 'association'}: unsupported schema {d.get('schema')!r}, expected {SCHEMA!r}")
        return cls(
            sequence=d["sequence"],
            cameras=tuple(d["cameras"]),
            subjects=d["subjects"],
            unmatched=d["unmatched"],
            costs=d["costs"],
            inputs=d["inputs"],
            algorithm=d["algorithm"],
            path=path,
        )


def association_path(
    store_dir: str | Path, camera_a: str, camera_b: str, params: AssociationParams = DEFAULT_PARAMS
) -> Path:
    a, b = sorted([camera_a, camera_b])
    for name in (a, b):
        if not name or any(c in name for c in '/\\:*?"<>|'):
            raise ValueError(f"Camera name {name!r} cannot be used in a file name.")
    if a == b:
        raise ValueError(f"The two cameras have the same name {a!r}.")
    return Path(store_dir) / _version_dir(params) / f"{a}__{b}.json"


def compute(
    cameras: Mapping[str, str | Path],
    sequence: str | None = None,
    params: AssociationParams = DEFAULT_PARAMS,
    _cache: dict | None = None,
) -> Association:
    """Computes the association of two cameras (camera name -> its GVHMR results: folder or bundle file)."""
    names, dirs = _two_cameras(cameras)
    a, b = names
    tracks = {n: _cached(_cache, ("tracks", str(dirs[n])), lambda n=n: load_camera(dirs[n])) for n in names}
    matches, costs = associate_pair(tracks[a], tracks[b], params)
    by_pair = {(c.track_a, c.track_b): c for c in costs}

    subjects = {}
    for i, (ta, tb) in enumerate(sorted(matches, key=lambda m: natural_key(m[0]))):
        c = by_pair[(ta, tb)]
        subjects[f"s{i}"] = {
            "tracks": {a: ta, b: tb},
            "cost_deg": _r(c.cost_deg),
            "c_rot_deg": _r(c.c_rot_deg),
            "c_pose_deg": _r(c.c_pose_deg),
            "overlap_frames": c.overlap_frames,
        }
    matched_a = {ta for ta, _ in matches}
    matched_b = {tb for _, tb in matches}
    return Association(
        sequence=sequence or _default_sequence(names, dirs),
        cameras=(a, b),
        subjects=subjects,
        unmatched={a: [t for t in tracks[a] if t not in matched_a], b: [t for t in tracks[b] if t not in matched_b]},
        costs=[
            {
                "tracks": {a: c.track_a, b: c.track_b},
                "cost_deg": _r(c.cost_deg),
                "c_rot_deg": _r(c.c_rot_deg),
                "c_pose_deg": _r(c.c_pose_deg),
                "overlap_frames": c.overlap_frames,
            }
            for c in costs
        ],
        inputs={n: {t: tr.content_hash for t, tr in tracks[n].items()} for n in names},
        algorithm={"name": ALGORITHM_NAME, "version": __version__, "params": params.to_dict()},
    )


def get_or_create(
    cameras: Mapping[str, str | Path],
    store_dir: str | Path | None = None,
    *,
    sequence: str | None = None,
    params: AssociationParams = DEFAULT_PARAMS,
    on_stale: str = "error",
    _cache: dict | None = None,
) -> Association:
    """
    Reads the association of two cameras from store_dir, or computes and writes it if there is none.

    cameras: camera name -> its GVHMR results: a folder of hmr4d_results_<track>.pt, or a bundle pkl (or a
             folder holding one), e.g. {"cam19": ".../cam19", "cam20": ".../cam20/gvhmr_results.pkl"}
    store_dir: defaults to <folder holding the two camera folders>/track_assoc (module docstring)
    on_stale: what to do when the file was made from other GVHMR results: "error" (default) or "recompute"
    """
    if on_stale not in ("error", "recompute"):
        raise ValueError(f"on_stale must be 'error' or 'recompute', got {on_stale!r}")
    names, dirs = _two_cameras(cameras)
    if store_dir is None:
        store_dir = _default_store_dir(names, dirs)
    path = association_path(store_dir, *names, params)

    if path.exists():
        existing = load(path)
        current = {n: _cached(_cache, ("maybe_tracks", str(dirs[n])), lambda n=n: _try_load(dirs[n])) for n in names}
        problem, upgrade = _check(existing, names, current, params)
        if problem is None:
            if upgrade:  # written by track-assoc 1.0.0 and checked: store content hashes instead
                existing.inputs = {n: {t: tr.content_hash for t, tr in current[n].items()} for n in names}
                existing.algorithm = dict(existing.algorithm, version=__version__)
                save(existing, path)
            return existing
        if on_stale == "error":
            raise StaleAssociationError(
                f"{path} does not match the GVHMR results on disk ({problem}). If GVHMR was run again, "
                "recompute it (get_or_create(..., on_stale='recompute') or `track-assoc pair --recompute`); "
                "results of other methods made with the old file then need to be run again too."
            )

    assoc = compute(dict(zip(names, (dirs[n] for n in names))), sequence, params, _cache)
    save(assoc, path)
    assoc.created = True
    return assoc


def load(path: str | Path) -> Association:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        try:
            d = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path} is not a valid association file: {e}") from e
    return Association.from_dict(d, path)


def save(assoc: Association, path: str | Path) -> Path:
    """Writes atomically: a temporary file in the same folder, then renamed over `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(assoc.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:  # Windows: the target is briefly open in another process
            if attempt == 9:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.1 * (attempt + 1))
    assoc.path = path
    return path


def _try_load(source):
    try:
        return load_camera(source)
    except FileNotFoundError:
        return None


def _check(existing: Association, names, current, params: AssociationParams) -> tuple[str | None, bool]:
    """(what does not match, or None; whether to rewrite a checked track-assoc 1.0.0 file with content hashes)."""
    algo = existing.algorithm
    if algo.get("name") != ALGORITHM_NAME:
        return f"algorithm {algo.get('name')!r}", False
    if int(str(algo.get("version", "0")).split(".")[0]) != ALGORITHM_MAJOR:
        return f"algorithm version {algo.get('version')!r}", False
    if AssociationParams.from_dict(algo.get("params", {})) != params:
        return "parameters", False
    if tuple(existing.cameras) != tuple(names):
        return f"cameras {list(existing.cameras)}", False
    legacy_checked = legacy_unchecked = 0
    for n in names:
        old, tracks = existing.inputs.get(n, {}), current[n]
        if tracks is None:
            # No GVHMR result for this camera (a copy holding only the 2D keypoints, say): the file
            # cannot be checked against it, so it is trusted.
            warnings.warn(f"{existing.path}: no {n} GVHMR result to check the association against.")
            legacy_unchecked += sum(h.startswith(FILE_HASH_PREFIX) for h in old.values())
            continue
        if set(old) != set(tracks):
            return f"{n}: tracks {sorted(old)} in the file, {sorted(tracks)} on disk", False
        changed = []
        for t, tr in tracks.items():
            h = old[t]
            if h.startswith(CONTENT_HASH_PREFIX):
                if h != tr.content_hash:
                    changed.append(t)
            elif h.startswith(FILE_HASH_PREFIX):  # written by track-assoc 1.0.0: sha256 of the .pt file
                if tr.file_sha256 is None:
                    legacy_unchecked += 1  # read from a bundle: the .pt file hash cannot be checked
                elif h != tr.file_sha256:
                    changed.append(t)
                else:
                    legacy_checked += 1
            else:
                changed.append(t)
        if changed:
            return f"{n}: GVHMR results changed for {changed}", False
    if legacy_unchecked:
        warnings.warn(
            f"{existing.path} was written by track-assoc 1.0.0 from per-track .pt files; it cannot be checked "
            "against a bundle and is trusted. Reading it once next to the .pt files upgrades it."
        )
    return None, legacy_checked > 0 and legacy_unchecked == 0


def _two_cameras(cameras: Mapping[str, str | Path]):
    if len(cameras) != 2:
        raise ValueError(f"An association is made for exactly two cameras, got {list(cameras)}")
    names = tuple(sorted(cameras))
    return names, {n: Path(cameras[n]) for n in names}


def _camera_folder(name: str, source: Path) -> Path:
    """The camera's own folder: the source folder, or for a bundle file its nearest parent named `name`."""
    source = source.resolve()
    if source.is_dir():
        return source
    for parent in source.parents:
        if parent.name == name:
            return parent
    return source.parent


def _default_store_dir(names, dirs: dict[str, Path]) -> Path:
    parents = {_camera_folder(n, dirs[n]).parent for n in names}
    if len(parents) != 1:
        raise ValueError(
            "The two camera folders are not in the same folder: pass store_dir to say where the association "
            f"file goes ({[str(dirs[n]) for n in names]})."
        )
    return parents.pop() / DEFAULT_STORE_NAME


def _default_sequence(names, dirs: dict[str, Path]) -> str:
    parents = {_camera_folder(n, dirs[n]).parent for n in names}
    if len(parents) != 1:
        return ""
    parent = parents.pop()
    return parent.parent.name if parent.name == "exo" else parent.name  # Harmony4D: <sequence>/exo/<camera>


def _version_dir(params: AssociationParams) -> str:
    if params == DEFAULT_PARAMS:
        return f"v{ALGORITHM_MAJOR}"
    digest = hashlib.sha256(json.dumps(params.to_dict(), sort_keys=True).encode()).hexdigest()[:8]
    return f"v{ALGORITHM_MAJOR}-{digest}"


def _cached(cache: dict | None, key, fn):
    if cache is None:
        return fn()
    if key not in cache:
        cache[key] = fn()
    return cache[key]


def _r(x: float | None) -> float | None:
    # Rounded so that two machines write the same bytes.
    return None if x is None else round(float(x), 4)
