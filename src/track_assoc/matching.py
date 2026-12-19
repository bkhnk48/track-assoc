"""
Matching the tracks of two cameras without ground truth, calibration or intrinsics.

For two tracks of the same person seen by two static cameras:
  - G_a(t) G_b(t)^T, with G = global_orient (body -> camera), is the constant camera-to-camera rotation,
    whereas for two different people it drifts as they turn independently:
    c_rot = median angle between G_a(t) G_b(t)^T and its chordal mean;
  - the local joint rotations (body_pose) do not depend on the viewpoint:
    c_pose = median geodesic angle between the two tracks' joint rotations.
cost = weighted mean of c_rot and c_pose (degrees), over the frames both tracks observed. Both terms are
symmetric, so the matching does not depend on which camera comes first. scipy's linear_sum_assignment
picks the matching; a pair costing max_cost_deg or more stays unmatched (bystander, track on someone else).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .gvhmr import TrackRotations


@dataclass(frozen=True)
class AssociationParams:
    min_overlap_frames: int = 30
    max_cost_deg: float = 25.0
    weight_rot: float = 1.0
    weight_pose: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AssociationParams":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


DEFAULT_PARAMS = AssociationParams()


@dataclass
class PairCost:
    track_a: str
    track_b: str
    overlap_frames: int
    cost_deg: float | None  # None when the tracks share fewer than min_overlap_frames observed frames
    c_rot_deg: float | None
    c_pose_deg: float | None


def pair_cost(a: TrackRotations, b: TrackRotations, params: AssociationParams = DEFAULT_PARAMS) -> PairCost:
    from scipy.spatial.transform import Rotation

    ia = {int(f): i for i, f in enumerate(a.frame_ids) if a.observed[i]}
    ib = {int(f): i for i, f in enumerate(b.frame_ids) if b.observed[i]}
    common = sorted(set(ia) & set(ib))
    if len(common) < params.min_overlap_frames:
        return PairCost(a.track_id, b.track_id, len(common), None, None, None)
    if a.body_pose.shape[1] != b.body_pose.shape[1]:
        raise ValueError(
            f"Tracks {a.track_id} and {b.track_id} have body poses with different joint counts "
            f"({a.body_pose.shape[1]} vs {b.body_pose.shape[1]}): not from the same body model."
        )
    ra = [ia[f] for f in common]
    rb = [ib[f] for f in common]

    # Implied rotation between the two cameras; constant over time for the same person.
    rel = Rotation.from_rotvec(a.global_orient[ra]) * Rotation.from_rotvec(b.global_orient[rb]).inv()
    c_rot = float(np.degrees(np.median((rel.mean().inv() * rel).magnitude())))

    pa = Rotation.from_rotvec(a.body_pose[ra].reshape(-1, 3))
    pb = Rotation.from_rotvec(b.body_pose[rb].reshape(-1, 3))
    c_pose = float(np.degrees(np.median((pa.inv() * pb).magnitude())))

    w_rot, w_pose = params.weight_rot, params.weight_pose
    cost = (w_rot * c_rot + w_pose * c_pose) / max(w_rot + w_pose, 1e-9)
    return PairCost(a.track_id, b.track_id, len(common), cost, c_rot, c_pose)


def associate_pair(
    tracks_a: dict[str, TrackRotations],
    tracks_b: dict[str, TrackRotations],
    params: AssociationParams = DEFAULT_PARAMS,
) -> tuple[list[tuple[str, str]], list[PairCost]]:
    """Returns the matched (track of a, track of b) pairs and the cost of every pair of tracks."""
    from scipy.optimize import linear_sum_assignment

    ids_a, ids_b = list(tracks_a), list(tracks_b)
    n, m = len(ids_a), len(ids_b)
    costs = [pair_cost(tracks_a[x], tracks_b[y], params) for x in ids_a for y in ids_b]
    cost = np.array([c.cost_deg if c.cost_deg is not None else np.inf for c in costs], dtype=float).reshape(n, m)

    # Square problem with "unmatched" slots: leaving one track of a pair unmatched costs max_cost / 2, so a
    # pair is kept only when it costs less than max_cost.
    big = 1e6
    half = params.max_cost_deg / 2.0
    full = np.full((n + m, m + n), big)
    full[:n, :m] = np.where(np.isfinite(cost), cost, big)
    full[np.arange(n), m + np.arange(n)] = half
    full[n + np.arange(m), np.arange(m)] = half
    full[n:, m:] = 0.0
    rows, cols = linear_sum_assignment(full)

    matches = [
        (ids_a[r], ids_b[c])
        for r, c in zip(rows, cols)
        if r < n and c < m and np.isfinite(cost[r, c]) and cost[r, c] < params.max_cost_deg
    ]
    return matches, costs
