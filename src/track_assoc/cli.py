"""
track-assoc pair  <camera A> <camera B> [--names A B] [--store DIR] [--recompute]
track-assoc build <root> [--recompute]      every unordered camera pair of every sequence under <root>
track-assoc show  <association file>

A camera is a folder of hmr4d_results_<track>.pt files, or a GVHMR bundle pkl (or a folder holding one:
gvhmr_results.pkl, *_wham/wham_*.pkl). Cameras are named after their folder; --names overrides that.
build expects <root>/<sequence>/<camera>/ (a <root> that is itself a sequence folder works too) and writes
<root>/<sequence>/track_assoc/v1/<camA>__<camB>.json.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

from .gvhmr import natural_key, resolve_source
from .store import DEFAULT_STORE_NAME, StaleAssociationError, get_or_create, load


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="track-assoc", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("pair", help="associate the tracks of two cameras")
    p.add_argument("camera_a")
    p.add_argument("camera_b")
    p.add_argument("--names", nargs=2, metavar=("A", "B"), default=None, help="camera names (default: folder names)")
    p.add_argument("--store", default=None, help="folder of the association files (default: <parent>/track_assoc)")
    p.add_argument("--recompute", action="store_true", help="recompute a file made from other GVHMR results")

    b = sub.add_parser("build", help="associate every camera pair of every sequence under a folder")
    b.add_argument("root")
    b.add_argument("--recompute", action="store_true", help="recompute files made from other GVHMR results")

    s = sub.add_parser("show", help="print an association file")
    s.add_argument("file")

    args = parser.parse_args(argv)
    if args.command == "pair":
        a, bb = Path(args.camera_a), Path(args.camera_b)
        names = args.names or [_camera_name(a), _camera_name(bb)]
        assoc = get_or_create(
            {names[0]: a, names[1]: bb}, args.store, on_stale="recompute" if args.recompute else "error"
        )
        _print(assoc)
        return 0
    if args.command == "show":
        _print(load(args.file))
        return 0
    return _build(Path(args.root), args.recompute)


def _build(root: Path, recompute: bool) -> int:
    sequences = [root] if _cameras(root) else sorted(d for d in root.iterdir() if d.is_dir() and _cameras(d))
    if not sequences:
        print(f"No <sequence>/<camera>/ folder with GVHMR results under {root}", file=sys.stderr)
        return 1
    n_created = n_read = n_failed = 0
    for seq in sequences:
        cams = _cameras(seq)
        cache: dict = {}
        for a, b in itertools.combinations(cams, 2):
            try:
                assoc = get_or_create(
                    {a.name: a, b.name: b},
                    seq / DEFAULT_STORE_NAME,
                    on_stale="recompute" if recompute else "error",
                    _cache=cache,
                )
            except (StaleAssociationError, ValueError, FileNotFoundError) as e:
                n_failed += 1
                print(f"{seq.name} {a.name}+{b.name}: FAILED {e}", file=sys.stderr)
                continue
            n_created += assoc.created
            n_read += not assoc.created
            unmatched = sum(len(v) for v in assoc.unmatched.values())
            print(
                f"{seq.name} {a.name}+{b.name}: {len(assoc.subjects)} matched, {unmatched} unmatched "
                f"({'computed' if assoc.created else 'read'})"
            )
    print(f"{n_created} computed, {n_read} already there, {n_failed} failed")
    return 1 if n_failed else 0


def _cameras(folder: Path) -> list[Path]:
    cams = [d for d in folder.iterdir() if d.is_dir() and d.name != "track_assoc" and _has_results(d)]
    return sorted(cams, key=lambda d: natural_key(d.name)) if len(cams) >= 2 else []


def _has_results(folder: Path) -> bool:
    try:
        resolve_source(folder)
        return True
    except (FileNotFoundError, ValueError):
        return False


def _camera_name(path: Path) -> str:
    return path.name if path.is_dir() else path.parent.name


def _print(assoc) -> None:
    a, b = assoc.cameras
    print(f"{assoc.path}  ({assoc.algorithm['name']} {assoc.algorithm['version']}, sequence {assoc.sequence!r})")
    for sid, s in assoc.subjects.items():
        print(
            f"  {sid}: {a}:{s['tracks'][a]} <-> {b}:{s['tracks'][b]}  cost {s['cost_deg']:.1f} deg "
            f"(c_rot {s['c_rot_deg']:.1f}, c_pose {s['c_pose_deg']:.1f}, {s['overlap_frames']} frames)"
        )
    for cam, tracks in assoc.unmatched.items():
        if tracks:
            print(f"  unmatched in {cam}: {tracks}")


if __name__ == "__main__":
    sys.exit(main())
