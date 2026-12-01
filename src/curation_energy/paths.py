"""Where data, fits and results live.

Everything is resolved against one project root: $CURATION_ENERGY_ROOT if set,
else the source checkout this package was installed from (editable install),
else the current working directory. Point CURATION_ENERGY_ROOT at your own
project folder to run the CLI on your own data.

    data/     measured inputs: runtime jobs, energy, probe runs, corpus metadata
    fits/     saved posterior fits (.nc)
    results/  analysis outputs (benchmarks, calibration, anchoring, ...)
    paper/    paper tables and figures (paper/assets) built from results/
"""
from __future__ import annotations

import os
from pathlib import Path


def _default_root() -> Path:
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / "pyproject.toml").exists():
        return checkout
    return Path.cwd()


ROOT = Path(os.environ.get("CURATION_ENERGY_ROOT") or _default_root())
DATA = ROOT / "data"
FITS = ROOT / "fits"
RESULTS = ROOT / "results"
ASSETS = ROOT / "paper" / "assets"
