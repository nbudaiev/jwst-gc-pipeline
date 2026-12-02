"""Import the production scene model for direct-checkout benchmark scripts."""

from pathlib import Path
import sys

# These scripts can also run directly from a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from jwst_gc_pipeline.photometry.bright_scene import (
    CORE,
    FOLDS,
    RAD,
    RING,
    SKY,
    TAPER,
    XX,
    YY,
    ZONE,
    calibration,
    neighbor_terms,
    peer_features,
    physical,
    predict,
    sky_plane,
    source_design,
    update,
)

__all__ = [
    "CORE",
    "FOLDS",
    "RAD",
    "RING",
    "SKY",
    "TAPER",
    "XX",
    "YY",
    "ZONE",
    "calibration",
    "neighbor_terms",
    "peer_features",
    "physical",
    "predict",
    "sky_plane",
    "source_design",
    "update",
]
