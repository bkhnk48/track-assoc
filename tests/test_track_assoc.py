"""Tests of track-assoc. Run with pytest, or as a script: python -I tests/test_track_assoc.py"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from track_assoc import (
    DEFAULT_PARAMS,
    AssociationParams,
    StaleAssociationError,
    associate_pair,
    association_path,
    get_or_create,
    load,
    load_camera,
)

T = 120
REAL_DATA = Path(os.environ.get("TRACK_ASSOC_TEST_DATA", "E:/research/harmony4d_001_mma5/gvhmr"))


def _person(seed: int):
    r = np.random.default_rng(seed)
    yaw = np.cumsum(r.normal(0, 0.08, T))  # the person turns around over time
    go = Rotation.from_euler("y", yaw) * Rotation.from_rotvec(r.normal(0, 0.2, 3))
    bp = np.cumsum(r.normal(0, 0.03, (T, 21, 3)), axis=0) * 0.3
    return go, bp


def _save(folder: Path, track: str, go: Rotation, bp: np.ndarray, observed=None):
    folder.mkdir(parents=True, exist_ok=True)
    n = bp.shape[0]
    observed = np.ones(n, bool) if observed is None else observed
    torch.save(
        {
            "smpl_params_incam": {
                "global_orient": torch.tensor(go.as_rotvec()),
                "body_pose": torch.tensor(bp.reshape(n, -1)),
                "betas": torch.zeros(n, 10),
                "transl": torch.zeros(n, 3),
            },
            "frame_ids": torch.arange(n),
            "observed_mask": torch.tensor(observed),
        },
        folder / f"hmr4d_results_{track}.pt",
    )


def _scene(root: Path, bystander: bool = True, few_overlap: bool = False):
    """camA sees people 1, 2 as p0, p1; camB (rotated) sees them as p1, p0, plus a bystander p2."""
    rng = np.random.default_rng(0)
    rc = Rotation.from_rotvec(rng.normal(0, 1.0, 3))  # static camA -> camB rotation
    people = [_person(1), _person(2), _person(3)]
    noise = lambda x: x + rng.normal(0, 0.05, x.shape)  # noqa: E731
    a, b = root / "seq" / "camA", root / "seq" / "camB"
    _save(a, "p0", *people[0])
    obs = np.zeros(T, bool)
    obs[:10] = True
    _save(a, "p1", *people[1], observed=obs if few_overlap else None)
    _save(b, "p0", rc.inv() * people[1][0], noise(people[1][1]))
    _save(b, "p1", rc.inv() * people[0][0], noise(people[0][1]))
    if bystander:
        _save(b, "p2", rc.inv() * people[2][0], noise(people[2][1]))
    return a, b


def test_swapped_ids_and_bystander():
    with tempfile.TemporaryDirectory() as d:
        a, b = _scene(Path(d))
        assoc = get_or_create({"camA": a, "camB": b})
        assert assoc.created
        assert assoc.match("camA", "camB") == {"p0": "p1", "p1": "p0"}
        assert assoc.match("camB", "camA") == {"p1": "p0", "p0": "p1"}
        assert assoc.track_map("camA") == {"p0": "s0", "p1": "s1"}
        assert assoc.track_map("camB") == {"p1": "s0", "p0": "s1"}
        assert assoc.unmatched == {"camA": [], "camB": ["p2"]}
        assert assoc.path == Path(d).resolve() / "seq" / "track_assoc" / "v1" / "camA__camB.json"
        assert assoc.sequence == "seq"


def test_any_order_reads_the_same_file():
    with tempfile.TemporaryDirectory() as d:
        a, b = _scene(Path(d))
        first = get_or_create({"camB": b, "camA": a})
        second = get_or_create({"camA": a, "camB": b})
        assert first.created and not second.created
        assert first.path == second.path
        assert first.to_dict() == second.to_dict()
        # the costs themselves do not depend on the camera order
        ta, tb = load_camera(a), load_camera(b)
        _, ab = associate_pair(ta, tb)
        _, ba = associate_pair(tb, ta)
        for c in ab:
            r = next(x for x in ba if x.track_a == c.track_b and x.track_b == c.track_a)
            assert abs(c.cost_deg - r.cost_deg) < 1e-6


def test_written_bytes_are_deterministic():
    with tempfile.TemporaryDirectory() as d:
        a, b = _scene(Path(d))
        assoc = get_or_create({"camA": a, "camB": b})
        before = assoc.path.read_bytes()
        get_or_create({"camA": a, "camB": b}, on_stale="recompute")  # file is valid: read, not rewritten
        assoc.path.unlink()
        get_or_create({"camA": a, "camB": b})
        assert assoc.path.read_bytes() == before
        assert not list(assoc.path.parent.glob("*.tmp"))


def test_stale_inputs_are_reported():
    with tempfile.TemporaryDirectory() as d:
        a, b = _scene(Path(d))
        get_or_create({"camA": a, "camB": b})
        _save(b, "p2", *_person(9))  # GVHMR run again: p2 changed
        try:
            get_or_create({"camA": a, "camB": b})
        except StaleAssociationError as e:
            assert "p2" in str(e)
        else:
            raise AssertionError("a stale association file was reused")
        assoc = get_or_create({"camA": a, "camB": b}, on_stale="recompute")
        assert assoc.created


def test_other_params_go_to_another_folder():
    with tempfile.TemporaryDirectory() as d:
        a, b = _scene(Path(d))
        default = get_or_create({"camA": a, "camB": b})
        strict = get_or_create({"camA": a, "camB": b}, params=AssociationParams(max_cost_deg=1.0))
        assert strict.created and strict.path != default.path
        assert strict.path.parent.name.startswith("v1-")
        assert strict.subjects == {}  # nothing is that close
        assert load(default.path).match("camA", "camB") == {"p0": "p1", "p1": "p0"}


def test_too_little_overlap_stays_unmatched():
    with tempfile.TemporaryDirectory() as d:
        a, b = _scene(Path(d), bystander=False, few_overlap=True)
        assoc = get_or_create({"camA": a, "camB": b})
        assert assoc.match("camA", "camB") == {"p0": "p1"}
        assert assoc.unmatched == {"camA": ["p1"], "camB": ["p0"]}
        pair = next(c for c in assoc.costs if c["tracks"] == {"camA": "p1", "camB": "p0"})
        assert pair["cost_deg"] is None and pair["overlap_frames"] == 10


def test_explicit_store_dir_and_json_layout():
    with tempfile.TemporaryDirectory() as d:
        a, b = _scene(Path(d))
        store = Path(d) / "shared"
        assoc = get_or_create({"camA": a, "camB": b}, store)
        assert assoc.path == association_path(store, "camB", "camA", DEFAULT_PARAMS)
        data = json.loads(assoc.path.read_text(encoding="utf-8"))
        assert data["schema"] == "track-association/1"
        assert data["algorithm"]["name"] == "gvhmr-rot-pose-hungarian"
        assert set(data["inputs"]["camB"]) == {"p0", "p1", "p2"}
        assert all(h.startswith("sha256:") for h in data["inputs"]["camA"].values())


def test_reader_without_gvhmr_files_trusts_the_file():
    import warnings

    with tempfile.TemporaryDirectory() as d:
        a, b = _scene(Path(d))
        made = get_or_create({"camA": a, "camB": b})
        for f in b.glob("hmr4d_results_*.pt"):  # a copy of camB that only holds the 2D keypoints
            f.unlink()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            read = get_or_create({"camA": a, "camB": b})
        assert not read.created and read.match("camA", "camB") == made.match("camA", "camB")
        assert any("camB" in str(w.message) for w in caught)


def test_harmony4d_001_mma5():
    if not (REAL_DATA / "cam19").is_dir():
        try:
            import pytest

            pytest.skip(f"no Harmony4D data at {REAL_DATA}")
        except ImportError:
            print(f"  skipped: no Harmony4D data at {REAL_DATA}")
            return
    with tempfile.TemporaryDirectory() as d:
        assoc = get_or_create({"cam19": REAL_DATA / "cam19", "cam20": REAL_DATA / "cam20"}, d)
        assert assoc.match("cam19", "cam20") == {"p0": "p1", "p1": "p0"}
        costs = {(c["tracks"]["cam19"], c["tracks"]["cam20"]): c["cost_deg"] for c in assoc.costs}
        assert round(costs[("p0", "p1")], 1) == 13.4 and round(costs[("p1", "p0")], 1) == 6.7
        assert round(costs[("p0", "p0")], 1) == 21.7 and round(costs[("p1", "p1")], 1) == 23.2


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"{name}: ok")
