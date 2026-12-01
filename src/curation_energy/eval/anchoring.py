"""Anchored LODO benchmark on the real probe runs (data/probe_runs.csv).

    curation-energy anchoring                      # both stages, every variant
    curation-energy anchoring --stage hf --only bhm

Variants (one benchmark run each):
  size_<frac>      the central config only (ro_alpha065 / NFC) at one probe size:
                   the error-vs-probe-cost curve
  allcfg_0.016     every config (4 alphas / 3 forms) at 0.016: one-config vs
                   all-config anchoring at a single size

Writes
  results/anchoring/probe_{stage}_{variant}.csv      probe rows in the --data format
  results/anchoring/benchmark_{stage}_{variant}.csv  benchmark output
  results/anchoring/anchoring_{stage}.csv            all variants, with variant,
                                                     probe_frac and probe cost columns

Probe energy is not passed on: the power model is fitted on full-scale jobs
only, so the anchored and zero-shot conditions differ only in the runtime
model's training rows. The probe's mean EAR power per task (probe_power_w,
from ear_p_mean_w: power, not energy, so it carries no start-up cost) feeds
the anchored_probe_power condition; see eval/lodo.py. Held-out corpora are limited to those with probe rows
in the variant.
"""
from __future__ import annotations

import argparse

from curation_energy import paths
import pandas as pd

from curation_energy.eval import benchmark
from curation_energy.stages import STAGES

OUT = paths.RESULTS / "anchoring"
SIZES = [0.001, 0.004, 0.016, 0.064]
CONFIG_SIZE = 0.016
def variants(p: pd.DataFrame, stage: str) -> dict[str, pd.DataFrame]:
    central = STAGES[stage].central_probe_config
    out = {f"size_{f:g}": p[(p["probe_frac"] == f) & (p["config"] == central)] for f in SIZES}
    out[f"allcfg_{CONFIG_SIZE:g}"] = p[p["probe_frac"] == CONFIG_SIZE]
    return {k: v for k, v in out.items() if len(v)}


def run_stage(stage: str, probe_runs: pd.DataFrame, only: list[str] | None) -> pd.DataFrame:
    p = probe_runs[(probe_runs["stage"] == STAGES[stage].collect_name) & (probe_runs["status"] == "ok")]
    results = []
    for name, rows in variants(p, stage).items():
        probe_csv = OUT / f"probe_{stage}_{name}.csv"
        STAGES[stage].probe_to_jobs(rows).to_csv(probe_csv, index=False)
        held_out = sorted(rows["corpus"].unique())
        argv = ["--stage", stage, "--probes", str(probe_csv), "--held-out", *held_out,
                "--out", str(OUT / f"benchmark_{stage}_{name}.csv")]
        if only:
            argv += ["--only", *only]
        print(f"\n=== {stage} {name}: {len(rows)} probe runs, held out {held_out}")
        res = benchmark.main(argv)

        cost = rows.groupby("model_corpus").agg(
            probe_runs=("run_id", "size"), probe_chars=("total_chars", "sum"),
            probe_runtime_s=("runtime_s", "sum"), probe_energy_kj=("energy_kj_measured", "sum"),
            probe_cost_frac=("cost_frac", "sum"))
        res = res.join(cost, on="corpus")
        res.insert(0, "variant", name)
        res.insert(1, "probe_frac", rows["probe_frac"].iloc[0])
        results.append(res)
    df = pd.concat(results, ignore_index=True)
    df.to_csv(OUT / f"anchoring_{stage}.csv", index=False)
    return df


def summary(df: pd.DataFrame, stage: str) -> None:
    """Per variant: median over its held-out corpora of rt/e MAPE, zero-shot vs
    anchored on the same corpora (variants hold out different corpus sets)."""
    for metric in ("rt_mape", "e_mape"):
        cols = {}
        for v, g in df.groupby("variant", sort=False):
            wide = g.pivot_table(index=["model", "corpus"], columns="condition", values=metric)
            med = wide.groupby("model").median()
            cols[(v, "zero_shot")] = med.get("zero_shot")
            cols[(v, "anchored")] = med.get("anchored")
            cols[(v, "n")] = wide.groupby("model").size()
        print(f"\n== {stage}: median {metric} (%) over each variant's held-out corpora")
        print(pd.DataFrame(cols).round(1).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=sorted(STAGES), action="append",
                    help="default: every stage with probe runs (collect_name set)")
    ap.add_argument("--probe-runs", default=str(paths.DATA / "probe_runs.csv"))
    ap.add_argument("--only", nargs="+", help="models, as in `curation-energy benchmark --only`")
    args = ap.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    probe_runs = pd.read_csv(args.probe_runs)
    for stage in args.stage or [s.name for s in STAGES.values() if s.collect_name]:
        summary(run_stage(stage, probe_runs, args.only), stage)


if __name__ == "__main__":
    main()
