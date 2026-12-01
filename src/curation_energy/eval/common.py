"""Shared benchmark plumbing: loading a stage's job table, corpus-name
helpers, corpus metadata, and the Predictor interface every model (BHM and
baselines) implements.

Every model predicts y = log(runtime / total_chars). Runtime and energy are
derived afterwards by derive_runtime_energy() with the SAME fitted power model
for every model in a fold, so differences between models isolate the runtime model.

Stage-specific behaviour lives in curation_energy.stages; column names in
curation_energy.columns; power models in curation_energy.energy.power. The
names below are re-exported here so existing imports keep working.
"""
from __future__ import annotations

from typing import Callable, Protocol

import numpy as np
import pandas as pd

from .. import paths
from ..columns import (  # noqa: F401  (re-exported)
    ALPHA, ANCHORED, ANCHORED_ORACLE_POWER, ANCHORED_PROBE_POWER, CHARS, CONFIG, CORPUS, ENERGY, FORM,
    FORM_IDX, PROBE_POWER, RUNTIME, TARGET, ZERO_SHOT,
)
from ..energy.power import (  # noqa: F401  (re-exported)
    P_TASK_MAX, P_TASK_MIN, FixedPowerModel, PowerModel, derive_runtime_energy, job_power,
    within_corpus_power_sd,
)
from ..stages import NORM_FORMS, STAGES, Stage  # noqa: F401  (re-exported)

StageConfig = Stage  # former name of the stage type


# ── data assembly ────────────────────────────────────────────────────────────

def load_stage_data(stage: Stage, data_csv, energy_csv) -> pd.DataFrame:
    """Runtime jobs with measured energy (kJ) merged in; NaN where unmeasured."""
    df = stage.prepare_jobs(pd.read_csv(data_csv))
    if energy_csv is None:
        df[ENERGY] = np.nan
        return df

    e = stage.prepare_energy(pd.read_csv(energy_csv))
    e = e[stage.job_key + [ENERGY]].drop_duplicates(stage.job_key)
    return df.merge(e, on=stage.job_key, how="left")


def resolve_corpora(requested: list[str] | None, available: list[str], stage: Stage | None = None) -> list[str]:
    """Map user-given corpus names onto the dataset's names, tolerating the
    stage's corpus suffix (filtering: code -> code_str_norm)."""
    if not requested:
        return list(available)
    suffix = stage.corpus_suffix if stage is not None else ""
    out = []
    for name in requested:
        hits = [c for c in available if c == name or (suffix and c == f"{name}{suffix}")]
        if not hits:
            raise ValueError(f"unknown corpus {name!r}; available: {available}")
        out.append(hits[0])
    return out


def experimental_corpora(stages: list[Stage] | None = None) -> list[str]:
    """Union of base corpus names (stage suffixes stripped) across the stages'
    runtime data under paths.DATA; by default every registered stage."""
    names = set()
    for st in stages or STAGES.values():
        names |= {st.base_corpus(c) for c in pd.read_csv(paths.DATA / st.data_csv)[CORPUS].unique()}
    return sorted(names)


def load_meta(meta_csv: str, reference_corpora: list[str],
              log: Callable[[str], None] = print) -> pd.DataFrame:
    """All usable per-corpus metadata features, one row per reference corpus.

    Accepts a wide file (a `corpus` column plus numeric feature columns) or
    the long stats format (dataset, metric, n_docs, mean, std, ...), which is
    pivoted to `{metric}_mean` / `{metric}_std` columns. Rows for corpora
    outside reference_corpora are ignored; a feature missing or NaN for any
    reference corpus is dropped (and logged), so every feature set is
    defined on exactly the same corpora.
    """
    raw = pd.read_csv(meta_csv)
    if {"dataset", "metric"} <= set(raw.columns):
        wide = raw.pivot(index="dataset", columns="metric", values=["mean", "std"])
        wide.columns = [f"{metric}_{stat}" for stat, metric in wide.columns]
        meta = wide[sorted(wide.columns)]
    else:
        meta = raw.set_index(CORPUS).select_dtypes("number")

    absent = sorted(set(reference_corpora) - set(meta.index))
    if absent:
        raise ValueError(f"{meta_csv} has no rows for corpora {absent}")
    meta = meta.loc[reference_corpora].astype(float)
    incomplete = meta.columns[meta.isna().any()].tolist()
    if incomplete:
        log(f"metadata: dropped {len(incomplete)} features missing for some corpus: {incomplete}")
    return meta.drop(columns=incomplete)


def meta_for_stage(meta: pd.DataFrame, cols: list[str], stage_corpora: list[str],
                   stage: Stage | None = None) -> pd.DataFrame:
    """Select feature columns and re-index by the stage's corpus names
    (metadata rows are keyed by base corpus name; filtering adds a suffix)."""
    missing = sorted(set(cols) - set(meta.columns))
    if missing:
        raise ValueError(f"metadata features not available: {missing}")
    base = stage.base_corpus if stage is not None else (lambda c: c)
    return pd.DataFrame({c: meta.loc[base(c), cols] for c in stage_corpora}).T


# ── predictor interface ──────────────────────────────────────────────────────

class Predictor(Protocol):
    """fit(train_df) -> self
    predict(test_df, n, rng) -> (n, rows) samples of log(runtime/char).

    A corpus absent from train_df is an unseen corpus (zero-shot)."""
    name: str

    def fit(self, train_df: pd.DataFrame) -> "Predictor": ...

    def predict(self, test_df: pd.DataFrame, n: int, rng: np.random.Generator) -> np.ndarray: ...
