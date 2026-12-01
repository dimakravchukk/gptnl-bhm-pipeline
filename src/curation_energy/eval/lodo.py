"""Leave-one-corpus-out fold loop and per-(model, corpus, condition) metrics.

For each held-out corpus:
  zero_shot : train on all other corpora, test on every job of the held-out one.
  anchored  : additionally put the held-out corpus's probe rows (from a
              real probe CSV only) into the training set of EVERY model;
              test on the remaining jobs.
  anchored_probe_power / anchored_oracle_power : the anchored runtime draws
              with a different power term (Normal, the training jobs'
              within-corpus SD), centred on the probe's mean EAR power
              (probe_power_w column) or on the held-out corpus's measured
              mean power (an oracle: it uses the test jobs). Runtime
              metrics are identical to anchored; only energy differs.

Point prediction is the median of each job's predictive samples for every
model (rt_mape, e_mape); the predictive mean is kept as rt_mape_mean /
e_mape_mean. Intervals and coverage use the full predictive (incl. noise).
The power model is refit per fold on the training rows only.
"""
from __future__ import annotations

import time
import zlib
from typing import Callable

import numpy as np
import pandas as pd

from ..energy import hdi_94

from .common import (
    ANCHORED, ANCHORED_ORACLE_POWER, ANCHORED_PROBE_POWER, CHARS, CORPUS, ENERGY, PROBE_POWER, RUNTIME,
    ZERO_SHOT, FixedPowerModel, PowerModel, Predictor, Stage, derive_runtime_energy, job_power,
    within_corpus_power_sd,
)


def alt_power_models(train: pd.DataFrame, test: pd.DataFrame, probe_c: pd.DataFrame | None) -> dict:
    """Extra power terms for the anchored fold (condition -> FixedPowerModel)."""
    sd = within_corpus_power_sd(train)
    out = {}
    if probe_c is not None and PROBE_POWER in probe_c and probe_c[PROBE_POWER].notna().any():
        out[ANCHORED_PROBE_POWER] = FixedPowerModel(probe_c[PROBE_POWER].mean(), sd, "probe")
    if test[ENERGY].notna().any():
        out[ANCHORED_ORACLE_POWER] = FixedPowerModel(job_power(test).mean(), sd, "oracle")
    return out


def cell_mape(pred: np.ndarray, meas: np.ndarray, cells: np.ndarray) -> float:
    """MAPE (%) of per-cell predicted mean vs per-cell measured mean."""
    d = pd.DataFrame({"pred": pred, "meas": meas, "cell": cells}).groupby("cell").mean()
    return float((100 * (d["pred"] - d["meas"]).abs() / d["meas"]).mean())


def coverage94(samples: np.ndarray, measured: np.ndarray) -> float:
    """Share of individual jobs whose measurement lies in the row's 94% HDI."""
    inside = [lo <= m <= hi for m, (lo, hi) in
              ((m, hdi_94(samples[:, j])) for j, m in enumerate(measured))]
    return float(np.mean(inside))


def corpus_coverage94(R: np.ndarray, test_df: pd.DataFrame) -> float:
    """1.0 if the corpus-level mean of log(runtime/char) over the test jobs lies
    in the 94% HDI of its predictive distribution, else 0.0 (one event per fold)."""
    chars = test_df[CHARS].to_numpy(float)
    pred = np.log(R / chars[None, :]).mean(axis=1)
    lo, hi = hdi_94(pred)
    return float(lo <= np.log(test_df[RUNTIME].to_numpy(float) / chars).mean() <= hi)


def variance_shares(R: np.ndarray, P: np.ndarray, E: np.ndarray) -> tuple[float, float]:
    """(hw_share, additivity), each summed over rows before taking the ratio.

    hw_share   = Var(P * R_mean) / (Var(P_mean * R) + Var(P * R_mean))
    additivity = Var(E) / (Var(P_mean * R) + Var(P * R_mean))   (~1 if independent)
    """
    var_rt = np.var(P.mean(0) * R, axis=0).sum()
    var_hw = np.var(R.mean(0) * P, axis=0).sum()
    var_e  = np.var(E * 1000.0, axis=0).sum()  # E is kJ; R*P is J
    total = var_rt + var_hw
    return float(var_hw / total), float(var_e / total)


def compute_metrics(test_df: pd.DataFrame, R, P, E, stage: Stage) -> dict:
    cells = test_df[stage.cell_col].to_numpy()
    rt_meas = test_df[RUNTIME].to_numpy(float)
    out = {
        "rt_mape":      cell_mape(np.median(R, 0), rt_meas, cells),
        "rt_mape_mean": cell_mape(R.mean(0), rt_meas, cells),
        "rt_cov94":     coverage94(R, rt_meas),
        "corpus_cov94": corpus_coverage94(R, test_df),
    }
    has_e = test_df[ENERGY].notna().to_numpy()
    if has_e.any():
        e_meas = test_df.loc[has_e, ENERGY].to_numpy(float)
        out["e_mape"]      = cell_mape(np.median(E[:, has_e], 0), e_meas, cells[has_e])
        out["e_mape_mean"] = cell_mape(E[:, has_e].mean(0), e_meas, cells[has_e])
        out["e_cov94"]     = coverage94(E[:, has_e], e_meas)
    else:
        out["e_mape"] = out["e_mape_mean"] = out["e_cov94"] = np.nan
    out["hw_share"], out["additivity"] = variance_shares(R, P, E)
    out["n_energy"] = int(has_e.sum())
    return out


def _drop_jobs(df: pd.DataFrame, jobs: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    m = df.merge(jobs[key].drop_duplicates(), on=key, how="left", indicator=True)
    return df[(m["_merge"] == "left_only").to_numpy()]


def run_lodo(
    df: pd.DataFrame,
    stage: Stage,
    model_factories: dict[str, Callable[[], Predictor]],
    held_out: list[str],
    probes: pd.DataFrame | None,
    n_samples: int = 4000,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> pd.DataFrame:
    records = []
    for corpus in held_out:
        base_train = df[df[CORPUS] != corpus]
        test_all   = df[df[CORPUS] == corpus]

        folds = [(ZERO_SHOT, base_train, test_all)]
        probe_c = probes[probes[CORPUS] == corpus] if probes is not None else None
        if probe_c is not None and len(probe_c):
            train_an = pd.concat([base_train, probe_c[base_train.columns.intersection(probe_c.columns)]],
                                 ignore_index=True)
            test_an = _drop_jobs(test_all, probe_c, stage.job_key)
            folds.append((ANCHORED, train_an, test_an))
        else:
            log(f"[{corpus}] no probe rows — anchored condition skipped")

        for condition, train, test in folds:
            test = test.reset_index(drop=True)
            power = PowerModel(stage, seed=seed).fit(train)
            log(f"[{corpus} | {condition}] power model: {power.to_json()}")
            for name, factory in model_factories.items():
                t0 = time.time()
                rng = np.random.default_rng([seed, zlib.crc32(f"{corpus}|{condition}|{name}".encode())])
                model = factory().fit(train.reset_index(drop=True))
                y = model.predict(test, n_samples, rng)
                rec = {"model": name, "corpus": corpus, "condition": condition,
                       "n_train": len(train), "n_test": len(test)}
                extra = []
                if np.isnan(y).any():
                    rec["note"] = "no prediction for unseen corpus"
                else:
                    R, P, E = derive_runtime_energy(y, test, power, rng)
                    rec.update(compute_metrics(test, R, P, E, stage))
                    if condition == ANCHORED:
                        for cond, pm in alt_power_models(train, test, probe_c).items():
                            prng = np.random.default_rng([seed, zlib.crc32(f"{corpus}|{cond}|{name}".encode())])
                            P2 = pm.sample(test, R.shape[0], prng)
                            extra.append({**rec, "condition": cond, **compute_metrics(test, R, P2, R * P2 / 1000.0, stage),
                                          "power_params": pm.to_json()})
                if hasattr(model, "diagnostics"):
                    rec.update(model.diagnostics())
                rec["power_params"] = power.to_json()
                rec["fit_seconds"] = round(time.time() - t0, 1)
                records.append(rec)
                for r in extra:
                    r.setdefault("fit_seconds", 0.0)
                    records.append(r)
                log(f"[{corpus} | {condition} | {name}] "
                    f"rt_mape={rec.get('rt_mape', np.nan):.1f}%  e_mape={rec.get('e_mape', np.nan):.1f}%  "
                    f"rt_cov94={rec.get('rt_cov94', np.nan):.2f}  ({rec['fit_seconds']}s)")
    return pd.DataFrame(records)
