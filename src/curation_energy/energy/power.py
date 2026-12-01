"""Per-task power (P_TASK) models: energy = runtime x P_TASK.

A stage picks a power *family* (stage.power):
  NormalPower            one Normal over all jobs (heuristic filtering)
  MixturePerGroupPower   a Gaussian mixture per level of a column, e.g. the
                         normalisation form (string normalisation)

PowerModel fits the stage's family to the jobs with measured energy and draws
clipped samples; FixedPowerModel is a Normal with given mean/sd (anchoring
on a probe's measured power).
"""
from __future__ import annotations

import json
from typing import TYPE_CHECKING, Protocol

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from ..columns import CHARS, CORPUS, ENERGY, RUNTIME
from .normalisation import sample_p_task_mixture

if TYPE_CHECKING:
    from ..stages.base import Stage

P_TASK_MIN, P_TASK_MAX = 10.0, 50.0  # clip range (W), as in the energy MC functions


def job_power(df: pd.DataFrame) -> pd.Series:
    """Per-task power (W) of each job with measured energy: E / summed task runtime.

    The energy CSVs carry no power column; this is the job-average P_TASK that
    E = runtime * P_TASK implies, i.e. the quantity the sampler must reproduce.
    """
    d = df.dropna(subset=[ENERGY])
    return d[ENERGY] * 1000.0 / d[RUNTIME]


def within_corpus_power_sd(df: pd.DataFrame) -> float:
    """Pooled within-corpus SD of per-task power over the jobs with measured energy."""
    P = job_power(df)
    g = P.groupby(df.loc[P.index, CORPUS])
    dof = (g.size() - 1).clip(lower=0)
    return float(np.sqrt((g.var(ddof=1).fillna(0) * dof).sum() / dof.sum()))


class PowerFamily(Protocol):
    def fit(self, df: pd.DataFrame, P: pd.Series, n_components: int, seed: int) -> dict: ...

    def sample(self, params: dict, df: pd.DataFrame, n: int, rng: np.random.Generator) -> np.ndarray: ...


class NormalPower:
    """P_TASK ~ Normal(mean, sd) for every job."""

    def fit(self, df, P, n_components, seed) -> dict:
        return {"mean": float(P.mean()), "std": float(P.std(ddof=1)), "n": int(len(P))}

    def sample(self, params, df, n, rng) -> np.ndarray:
        return rng.normal(params["mean"], params["std"], size=(n, len(df)))


class MixturePerGroupPower:
    """P_TASK ~ a Gaussian mixture fitted separately per level of group_col
    (an integer column); components are sorted by mean."""

    def __init__(self, group_col: str):
        self.group_col = group_col

    def fit(self, df, P, n_components, seed) -> dict:
        groups = df.loc[P.index, self.group_col].to_numpy(int)
        params = {}
        for k in sorted(set(groups)):
            gm = GaussianMixture(n_components, random_state=seed).fit(P[groups == k].to_numpy()[:, None])
            order = np.argsort(gm.means_.ravel())
            params[int(k)] = {
                "means":   gm.means_.ravel()[order].tolist(),
                "stds":    np.sqrt(gm.covariances_.ravel())[order].tolist(),
                "weights": gm.weights_[order].tolist(),
                "n":       int((groups == k).sum()),
            }
        return params

    def sample(self, params, df, n, rng) -> np.ndarray:
        P = np.empty((n, len(df)))
        for j, k in enumerate(df[self.group_col].to_numpy(int)):
            P[:, j] = sample_p_task_mixture(k, params, n, rng)
        return P


class PowerModel:
    """The stage's power family refit from data; draws are clipped to
    [P_TASK_MIN, P_TASK_MAX]."""

    def __init__(self, stage: "Stage", n_components: int = 2, seed: int = 0):
        self.stage = stage
        self.n_components = n_components
        self.seed = seed

    def fit(self, df: pd.DataFrame) -> "PowerModel":
        self.params = self.stage.power.fit(df, job_power(df), self.n_components, self.seed)
        return self

    def sample(self, df: pd.DataFrame, n: int, rng: np.random.Generator) -> np.ndarray:
        """Per-task power draws (W), shape (n, rows); independent per job."""
        return np.clip(self.stage.power.sample(self.params, df, n, rng), P_TASK_MIN, P_TASK_MAX)

    def to_json(self) -> str:
        return json.dumps(self.params, separators=(",", ":"))


class FixedPowerModel:
    """P_TASK ~ Normal(mean, sd) for every job, clipped as PowerModel: the corpus's own
    power level (from its probe, or its measured jobs as an oracle) with the training
    jobs' within-corpus spread."""

    def __init__(self, mean: float, sd: float, source: str):
        self.params = {"mean": float(mean), "std": float(sd), "source": source}

    def sample(self, df: pd.DataFrame, n: int, rng: np.random.Generator) -> np.ndarray:
        P = rng.normal(self.params["mean"], self.params["std"], size=(n, len(df)))
        return np.clip(P, P_TASK_MIN, P_TASK_MAX)

    def to_json(self) -> str:
        return json.dumps(self.params, separators=(",", ":"))


def derive_runtime_energy(
    y_samples: np.ndarray, test_df: pd.DataFrame, power, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(n, rows) log-rt/char samples -> runtime (s), power (W), energy (kJ)."""
    R = np.exp(y_samples) * test_df[CHARS].to_numpy(float)[None, :]
    P = power.sample(test_df, y_samples.shape[0], rng)
    return R, P, R * P / 1000.0
