"""Paths supplied by the public experiment command-line entry point."""

from pathlib import Path
import os

HERE = Path(os.environ["PSF_TRIAL_DATA"])
FILTER = os.environ["PSF_TRIAL_FILTER"]
MOSAIC = Path(os.environ["PSF_TRIAL_SCIENCE"])
M7 = Path(os.environ["PSF_TRIAL_RESIDUAL"])
