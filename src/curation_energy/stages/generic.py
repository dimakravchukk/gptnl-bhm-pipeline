"""GenericStage: a new pipeline stage from configuration alone.

Runtime per character is modelled as a corpus intercept (partially pooled)
plus population-level linear effects of the stage's numeric design columns
(models.bhm.model_varying_intercept); power is one Normal across jobs.
Use it as-is for a new stage, or subclass Stage directly (see filtering.py)
when the stage needs corpus-specific slopes, categorical effects or a
different power model.

    from curation_energy.stages import GenericStage, register_stage
    register_stage(GenericStage(
        name="dedup", label="deduplication",
        data_csv="df_train_dedup.csv", energy_csv="df_energy_dedup.csv",
        design_cols=["log_shard_mb"], cell_col="config", job_key=["run_id"],
    ))
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..energy.power import NormalPower, PowerFamily
from ..models.bhm import model_varying_intercept
from .base import Stage


class GenericStage(Stage):
    bhm_model = staticmethod(model_varying_intercept)
    post_vars = ["gamma0", "sigma_alpha", "alpha_c", "beta", "tau"]

    def __init__(self, name: str, data_csv: str, design_cols: list[str], cell_col: str,
                 job_key: list[str], energy_csv: str | None = None, label: str | None = None,
                 power: PowerFamily | None = None, **attrs):
        self.name = name
        self.label = label or name
        self.data_csv = data_csv
        self.energy_csv = energy_csv
        self.design_cols = list(design_cols)
        self.cell_col = cell_col
        self.job_key = list(job_key)
        self.power = power or NormalPower()
        for k, v in attrs.items():  # any other Stage attribute, e.g. default_meta_cols
            if not hasattr(Stage, k):
                raise TypeError(f"unknown Stage attribute {k!r}")
            setattr(self, k, v)

    def design_matrix(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.design_cols].to_numpy(float).reshape(len(df), -1)

    def bhm_args(self, df, c_idx, J):
        return [c_idx, self.design_matrix(df), J]

    def corpus_mu(self, p, j, sub, rng, x=None, meta_on_slope=False):
        n = p["tau"].shape[0]
        a = self.unseen_intercept(p, x, n, rng) if j is None else p["alpha_c"][:, j]
        return a[:, None] + p["beta"] @ self.design_matrix(sub).T

    def probe_to_jobs(self, p: pd.DataFrame) -> pd.DataFrame:
        return p.copy()  # probe rows are expected in the job-table format already
