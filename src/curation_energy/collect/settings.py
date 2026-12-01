"""Cluster-side locations, each overridable by an environment variable.

    CE_CLUSTER_HOME     home directory on the cluster     (default: $HOME)
    CE_PIPELINE_DIR     data-curation-pipeline checkout   (default: <home>/projects/data-curation-pipeline)
    CE_EXPERIMENTS_DIR  where experiment run dirs go      (default: <home>/experiments)
    CE_EAR_MONITOR_DIR  directory containing ear_monitor.py (default: <home>)
    CE_PROJECT_DIR      shared project storage holding the input datasets and
                        probes (no default; needed to generate/run experiments)
    CE_EXPERIMENT_CONFIGS  datasets.yaml, grids.yaml, stages/*.yaml
                        (default: <project root>/configs/experiments)
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from curation_energy import paths

HOME            = Path(os.environ.get("CE_CLUSTER_HOME") or Path.home())
PIPELINE_DIR    = Path(os.environ.get("CE_PIPELINE_DIR") or HOME / "projects" / "data-curation-pipeline")
EXPERIMENTS_DIR = Path(os.environ.get("CE_EXPERIMENTS_DIR") or HOME / "experiments")
EAR_MONITOR_DIR = Path(os.environ.get("CE_EAR_MONITOR_DIR") or HOME)
EXPERIMENT_CONFIGS = Path(os.environ.get("CE_EXPERIMENT_CONFIGS") or paths.ROOT / "configs" / "experiments")
PROJECT_DIR     = os.environ.get("CE_PROJECT_DIR")
USERNAME        = os.environ.get("USER", "")

_VAR = re.compile(r"\$\{(CE_[A-Z_]+)\}")


def expand(value, strict: bool = False):
    """Substitute ${CE_PROJECT_DIR} / ${CE_EXPERIMENTS_DIR} (and any other
    ${CE_*} environment variable) in a config path. Unknown variables are left
    in place, or raise with strict=True."""
    if not isinstance(value, str):
        return value
    known = {"CE_EXPERIMENTS_DIR": str(EXPERIMENTS_DIR), "CE_CLUSTER_HOME": str(HOME),
             "CE_PIPELINE_DIR": str(PIPELINE_DIR)}
    if PROJECT_DIR:
        known["CE_PROJECT_DIR"] = PROJECT_DIR

    def sub(m):
        name = m.group(1)
        if name in os.environ or name in known:
            return os.environ.get(name) or known[name]
        if strict:
            raise ValueError(f"{value!r}: set the environment variable {name}")
        return m.group(0)
    return _VAR.sub(sub, value)
