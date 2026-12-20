"""
Ground-truth-free cross-view track association for GVHMR results.

One shared implementation and one file format, so that every fusion method (Kineo, AlignFuse, MUC,
UncalibPose, ...) uses the same matching of the tracks of two cameras, whichever runs first:

    from track_assoc import get_or_create

    assoc = get_or_create({"cam19": ".../001_mma5/cam19", "cam20": ".../001_mma5/cam20"})
    # a camera can also be a GVHMR bundle: {"cam20": ".../cam20/gvhmr_results.pkl"}
    assoc.track_map("cam20")          # {"p0": "s1", "p1": "s0"}   track -> shared subject id
    assoc.match("cam19", "cam20")     # {"p0": "p1", "p1": "p0"}   track in cam19 -> track in cam20

The first call computes the matching and writes <sequence>/track_assoc/v1/cam19__cam20.json;
later calls, from any method and in either camera order, read that file.
"""

from ._version import ALGORITHM_NAME, SCHEMA, __version__
from .gvhmr import TrackRotations, content_hash, list_tracks, load_camera, load_pickle_safe, resolve_source
from .matching import DEFAULT_PARAMS, AssociationParams, PairCost, associate_pair, pair_cost
from .store import (
    Association,
    StaleAssociationError,
    association_path,
    compute,
    get_or_create,
    load,
    save,
)

__all__ = [
    "ALGORITHM_NAME",
    "SCHEMA",
    "__version__",
    "TrackRotations",
    "content_hash",
    "list_tracks",
    "load_camera",
    "load_pickle_safe",
    "resolve_source",
    "DEFAULT_PARAMS",
    "AssociationParams",
    "PairCost",
    "associate_pair",
    "pair_cost",
    "Association",
    "StaleAssociationError",
    "association_path",
    "compute",
    "get_or_create",
    "load",
    "save",
]
