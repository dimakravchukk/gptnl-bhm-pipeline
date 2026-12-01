"""The Stage interface: everything that differs between pipeline stages.

The benchmark, the BHM predictor, the baselines, the power model and the
anchoring workflow are stage-agnostic; they ask the stage for:

  data          data_csv / energy_csv (under data/), prepare_jobs(),
                prepare_energy(), job_key, cell_col
  baselines     design_matrix(df): non-corpus features, shape (rows, d)
  BHM           bhm_model / bhm_meta_model (numpyro models), bhm_args(),
                post_vars, corpus_mu() (the linear predictor for one corpus,
                seen or unseen)
  energy        power: a power family (energy.power)
  anchoring     collect_name, central_probe_config, probe_to_jobs()
  metadata      default_meta_cols / optional_meta_cols for the +meta variants

To add a pipeline stage, subclass Stage, fill these in, and call
register_stage(MyStage()); see docs/adding_a_stage.md and
tests/test_custom_stage.py for a complete minimal example.
"""
from __future__ import annotations

import inspect
from typing import Callable, ClassVar

import numpy as np
import pandas as pd

from ..energy.power import PowerFamily


class Stage:
    # identity
    name: ClassVar[str]                 # short key used on the CLI and in file names, e.g. "hf"
    label: ClassVar[str]                # human-readable, e.g. "heuristic filtering"

    # data (file names are relative to paths.DATA)
    data_csv: ClassVar[str]
    energy_csv: ClassVar[str | None] = None
    cell_col: ClassVar[str]             # column defining a config cell within a corpus (MAPE unit)
    job_key: ClassVar[list[str]]        # columns identifying a job (drop probe rows, join energy)
    corpus_suffix: ClassVar[str] = ""   # suffix this stage appends to base corpus names, if any

    # BHM
    bhm_model: ClassVar[Callable]
    bhm_meta_model: ClassVar[Callable | None] = None
    post_vars: ClassVar[list[str]]      # posterior sites the predictor needs (besides w_alpha/w_beta)
    has_slope: ClassVar[bool] = False   # a varying slope that metadata may also predict (bhm+meta_slope)

    # energy
    power: ClassVar[PowerFamily]
    production_fit: ClassVar[str | None] = None   # saved fit under paths.FITS

    # anchoring / collection
    collect_name: ClassVar[str | None] = None      # stage name in data/probe_runs.csv
    central_probe_config: ClassVar[str | None] = None

    # corpus metadata features for the +meta variants
    default_meta_cols: ClassVar[list[str]] = []
    optional_meta_cols: ClassVar[list[str]] = []
    # stages whose corpora together define which metadata features are usable
    # (a feature missing for any of them is dropped); None = this stage only
    meta_reference: ClassVar[tuple[str, ...] | None] = None

    # ── data ────────────────────────────────────────────────────────────────
    def prepare_jobs(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived columns to the runtime job table after reading it."""
        return df

    def prepare_energy(self, e: pd.DataFrame) -> pd.DataFrame:
        """Bring the measured-energy table onto job_key before the join."""
        return e

    def base_corpus(self, name: str) -> str:
        """Corpus name without this stage's suffix (shared across stages)."""
        return name.removesuffix(self.corpus_suffix) if self.corpus_suffix else name

    # ── baselines ───────────────────────────────────────────────────────────
    def design_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Non-corpus design features shared by all ML baselines, shape (rows, d)."""
        raise NotImplementedError

    # ── BHM ─────────────────────────────────────────────────────────────────
    def bhm_args(self, df: pd.DataFrame, c_idx: np.ndarray, J: int) -> list:
        """Positional arguments of bhm_model for these rows (metadata X_c is appended
        by the predictor)."""
        raise NotImplementedError

    def model_kwargs_for(self, model: Callable, kwargs: dict) -> dict:
        """The subset of kwargs that `model` accepts (e.g. centered_slope only
        exists where there is a slope)."""
        accepted = inspect.signature(model).parameters
        return {k: v for k, v in kwargs.items() if k in accepted}

    def unseen_intercept(self, p: dict, x: np.ndarray | None, n: int, rng: np.random.Generator) -> np.ndarray:
        """Population draw of a new corpus's intercept, centred on X_c.w if metadata."""
        a_mean = p["gamma0"]
        if x is not None:
            a_mean = a_mean + p["w_alpha"] @ x
        return a_mean + p["sigma_alpha"] * rng.standard_normal(n)

    def corpus_mu(self, p: dict, j: int | None, sub: pd.DataFrame, rng: np.random.Generator,
                  x: np.ndarray | None = None, meta_on_slope: bool = False) -> np.ndarray:
        """(n, len(sub)) linear predictor of log(runtime/char) for one corpus.

        p    : posterior draws, {site: (n, ...)}
        j    : the corpus's index in the fit, or None for an unseen corpus
               (then draw its parameters from the population, see unseen_intercept)
        x    : the corpus's standardised metadata, if the model has metadata
        """
        raise NotImplementedError

    # ── anchoring ───────────────────────────────────────────────────────────
    def probe_to_jobs(self, p: pd.DataFrame) -> pd.DataFrame:
        """data/probe_runs.csv rows -> rows in this stage's job-table format."""
        raise NotImplementedError

    def __repr__(self):
        return f"<Stage {self.name}: {self.label}>"


# ── registry ────────────────────────────────────────────────────────────────

STAGES: dict[str, Stage] = {}


def register_stage(stage: Stage) -> Stage:
    """Make a stage available under stage.name to the CLI and STAGES lookups."""
    STAGES[stage.name] = stage
    return stage


def get_stage(name: str) -> Stage:
    try:
        return STAGES[name]
    except KeyError:
        raise KeyError(f"unknown stage {name!r}; registered: {sorted(STAGES)}") from None
