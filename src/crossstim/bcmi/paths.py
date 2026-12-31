"""Locations of the data, the derived files and the reports of the affective BCMI case study.

``BCMI_DATA`` points to the folder that contains the OpenNeuro datasets ``ds002722`` (calibration) and ``ds002724``
(training); ``BCMI_WORK`` to a writable folder for derived files and reports. Both default to folders under the
current directory. The released data are never modified.
"""

from __future__ import annotations

import os
from pathlib import Path

DATASETS = {"calibration": "ds002722", "training": "ds002724"}
PHASES = tuple(DATASETS)
REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIGS = REPO_ROOT / "configs" / "bcmi"


def data_root() -> Path:
    """Folder with the BIDS datasets of the corpus."""
    return Path(os.environ.get("BCMI_DATA", "data/daly")).resolve()


def work_root() -> Path:
    """Writable folder for derived files and reports."""
    return Path(os.environ.get("BCMI_WORK", "work/bcmi")).resolve()


def derived(*parts: str) -> Path:
    """Path under ``<work>/derived``; parent folders are created."""
    p = work_root().joinpath("derived", *parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def reports(*parts: str) -> Path:
    """Path under ``<work>/reports``; parent folders are created."""
    p = work_root().joinpath("reports", *parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def config(name: str) -> Path:
    """A configuration file of ``configs/bcmi``."""
    return CONFIGS / name


def exclusions_file() -> Path:
    """The versioned list of data exclusions."""
    return config("exclusions.yaml")
