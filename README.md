# track-assoc

Ground-truth-free cross-view track association for GVHMR results, as one shared package and one file
format, so that every fusion method (Kineo, AlignFuse, MUC, UncalibPose, ...) uses the same matching of
the tracks of two cameras. No method has to run first: the first one to need an association computes and
writes it, the others read it.

## Install

While the package only lives on this machine, in a pixi project (`pyproject.toml`):

```toml
[tool.pixi.pypi-dependencies]
track-assoc = { path = "../track-assoc", editable = true }
```

or with pip: `pip install -e ../track-assoc`.

Once it is on GitHub, pin the same tag in every repository:

```toml
track-assoc = { git = "https://github.com/<owner>/track-assoc.git", tag = "v1.1.0" }
```

```text
track-assoc @ git+https://github.com/<owner>/track-assoc.git@v1.1.0
```

Dependencies: numpy, scipy, and torch to read GVHMR's `.pt` files. torch is not a hard dependency so that
installing the package never replaces the CUDA build of torch an environment already has
(`pip install track-assoc[torch]` adds it).

## Use

```python
from track_assoc import get_or_create

assoc = get_or_create({"cam19": "data/001_mma5/cam19", "cam20": "data/001_mma5/cam20"})
assoc.track_map("cam20")        # {"p0": "s1", "p1": "s0"}   track -> shared subject id
assoc.match("cam19", "cam20")   # {"p0": "p1", "p1": "p0"}   track in cam19 -> track in cam20
assoc.unmatched                 # {"cam19": [], "cam20": []} tracks matched to nothing (bystander, ...)
assoc.created                   # True if this call computed it, False if it read the file
```

A camera is given as either:

- a folder of GVHMR's per-track files `hmr4d_results_<track>.pt`;
- a GVHMR multi-person bundle `{"format": "gvhmr-...", "people": {<track>: {...}}, ...}`, as the file itself
  or as a folder holding it (`gvhmr_results.pkl`, `*_wham/wham_*.pkl`, or a single `*.pkl`).

Both hold the same entries per track; the `smpl_params_incam` (`global_orient`, `body_pose`), `frame_ids`
and `observed_mask` entries are used. A folder holding both uses the per-track files.

```python
get_or_create({"cam19": "data/001_mma5/cam19",                          # hmr4d_results_p*.pt
               "cam20": "data/001_mma5/cam20/gvhmr_results.pkl"})     # bundle
```

Bundle pickles are never unpickled freely: an unpickler that only rebuilds numpy arrays reads them (any
other import is refused, so no code from the file runs), or `torch.load(weights_only=True)` for a torch
zip file. WHAM / joblib pickles are not supported.

```text
track-assoc pair  data/001_mma5/cam19 data/001_mma5/cam20
track-assoc pair  data/001_mma5/cam19 data/001_mma5/cam20/gvhmr_results.pkl --names cam19 cam20
track-assoc build data              # every camera pair of every sequence: data/<sequence>/<camera>/
track-assoc show  data/001_mma5/track_assoc/v1/cam19__cam20.json
```

## Files

```text
<store_dir>/v1/<camA>__<camB>.json        camA < camB, one file per unordered pair
```

`store_dir` defaults to `<folder holding the two camera folders>/track_assoc`, e.g.
`data/001_mma5/track_assoc/v1/cam19__cam20.json`. For a camera given as a bundle file, its camera folder
is its nearest parent folder named like the camera (`exo/cam20/x_wham/wham_x.pkl` gives `exo/cam20`), else
the folder holding the file.

```json
{
  "schema": "track-association/1",
  "algorithm": {"name": "gvhmr-rot-pose-hungarian", "version": "1.1.0",
                "params": {"max_cost_deg": 25.0, "min_overlap_frames": 30, "weight_pose": 1.0, "weight_rot": 1.0}},
  "sequence": "001_mma5",
  "cameras": ["cam19", "cam20"],
  "inputs": {"cam19": {"p0": "content-sha256:...", "p1": "content-sha256:..."}, "cam20": {"p0": "content-sha256:...", "p1": "content-sha256:..."}},
  "subjects": {"s0": {"tracks": {"cam19": "p0", "cam20": "p1"}, "cost_deg": 13.4, "c_rot_deg": 14.2, "c_pose_deg": 12.7, "overlap_frames": 170},
               "s1": {"tracks": {"cam19": "p1", "cam20": "p0"}, "cost_deg": 6.7, "c_rot_deg": 7.3, "c_pose_deg": 6.1, "overlap_frames": 131}},
  "unmatched": {"cam19": [], "cam20": []},
  "costs": [{"tracks": {"cam19": "p0", "cam20": "p0"}, "cost_deg": 21.7, "...": "..."}]
}
```

Rules that make "whoever runs first" safe:

- The matching only depends on the GVHMR results, and the costs are symmetric, so it is the same whoever
  computes it and in whichever camera order: `cam19+cam20` and `cam20+cam19` share one file.
- Only the two cameras of the pair are used, so a two-camera method gets no information from a third one.
- Files are written to a temporary file then renamed: a reader never sees half a file, and two processes
  writing at once write the same bytes.
- `inputs` records, per track, a content hash of exactly what the matching reads (`global_orient`,
  `body_pose`, `frame_ids`, `observed_mask`, in a fixed layout). The per-track `.pt` files and a bundle of
  the same GVHMR run give the same hashes, so a file made from one is valid for the other. If GVHMR is
  run again, the old file is reported (`StaleAssociationError`) instead of being reused; recompute it
  with `on_stale="recompute"` or `track-assoc pair --recompute`, and rerun the methods that used it. A
  camera without any GVHMR result (keypoints only) cannot be checked, and the file is trusted with a
  warning.
- Files written by 1.0.0 hold sha256 hashes of the `.pt` files. Read next to the `.pt` files, they are
  checked and rewritten with content hashes (same matching); read from a bundle, they cannot be checked
  and are trusted with a warning. A reader still on 1.0.0 cannot check content hashes and reports files
  written by 1.1.0 as stale: every repository should pin the same tag.
- Other parameters, or another major version of the algorithm, go to another folder
  (`v1-<hash>/`, `v2/`) and never overwrite `v1/`.
- Subject ids (`s0`, `s1`, ...) belong to no camera; each method renames them as it needs.

A ground-truth oracle matching can be written in the same format (with another `algorithm.name`) with
`track_assoc.save`, so that a method only takes an association file and oracle vs. automatic matching
is a clean ablation. Evaluation should match the fused people to the ground truth on its own, not
through these files.

## Algorithm

For two tracks of the same person seen by two static cameras:

- `G_a(t) G_b(t)^T`, with `G` = `global_orient` (body to camera), is the constant camera-to-camera
  rotation, whereas for two different people it drifts as they turn independently:
  `c_rot` = median angle between it and its chordal mean;
- the local joint rotations (`body_pose`) do not depend on the viewpoint: `c_pose` = median geodesic
  angle between the two tracks' joint rotations.

`cost` = weighted mean of `c_rot` and `c_pose` in degrees, over the frames both tracks observed (at least
`min_overlap_frames`). `scipy.optimize.linear_sum_assignment` picks the matching; a pair costing
`max_cost_deg` (25) or more stays unmatched.

## Changes

- 1.1.0: a camera can be a GVHMR bundle pkl (read with numpy arrays only); `inputs` holds content hashes
  instead of file hashes, so `.pt` files and bundles share association files; 1.0.0 files are checked
  and upgraded; `track-assoc pair --names`. The matching itself is unchanged (same `v1/` folder).
- 1.0.0: first version.

## Tests

```text
pytest tests        # or: python tests/test_track_assoc.py
```

`test_harmony4d_001_mma5` and `test_harmony4d_bundle_matches_pt_files` check Harmony4D 001_mma5
cam19/cam20 (set `TRACK_ASSOC_TEST_DATA` to the folder holding `cam19/` and `cam20/`, and
`TRACK_ASSOC_TEST_BUNDLE` to the cam20 `gvhmr_results.pkl`); they are skipped without the data.
