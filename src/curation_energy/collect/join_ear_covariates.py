"""Join per-run EAR covariates (curation_energy.collect.collect_ear_covariates) onto the
probe runs and the heuristic-filtering training jobs.

    curation-energy join-ear [--ear data/ear_covariates.csv]

Writes data/probe_runs_ear.csv and data/df_train_hf_ear.csv (input rows
unchanged, ear_* columns appended) and prints coverage plus how much each
covariate varies, so flat columns can be dropped before modelling.

String-normalisation full-scale jobs are not joined: their raw EAR files are
not available, so they carry no covariates.
"""
import argparse
import re
from pathlib import Path

from curation_energy import paths
import pandas as pd

RES = paths.DATA
PROBE_DIR_RE = re.compile(r"^(?P<corpus>.+)_probe(?P<pm>\d{3})$")
PROBE_HW = "8t_8tpj_128c"


def ear_cols(df):
    return [c for c in df.columns if c.startswith("ear_")] + ["nodes", "n_nodes", "job_start_epoch"]


def join_probes(ear, probes):
    e = ear[ear["hw"] == PROBE_HW].copy()
    m = e["corpus_dir"].str.extract(PROBE_DIR_RE)
    e = e[m["corpus"].notna()]
    m = m[m["corpus"].notna()]
    e["run_id"] = ("probe_" + e["stage"] + "_" + m["corpus"] + "_" + e["config"]
                   + "_p" + m["pm"] + "_r" + e["rep"].astype(str))
    cols = ear_cols(e)
    assert not e["run_id"].duplicated().any(), "duplicate probe run_id in EAR covariates"
    return probes.merge(e[["run_id"] + cols], on="run_id", how="left", validate="one_to_one")


def join_hf(ear, train):
    e = ear[(ear["stage"] == "heuristic_filtering") & ear["corpus_dir"].isin(train["corpus_dir"])].copy()
    e["n_tasks"] = e["hw"].str.extract(r"^(\d+)t_")[0].astype(int)
    keys = ["corpus_dir", "config", "rep", "n_tasks"]
    dup = e[e.duplicated(keys, keep=False)]
    if len(dup):
        raise SystemExit(f"ambiguous EAR rows for training keys (several hw layouts):\n{dup[keys + ['hw']]}")
    return train.merge(e[keys + ear_cols(e)], on=keys, how="left", validate="one_to_one")


def report(name, df):
    cov = [c for c in df.columns if c.startswith("ear_")]
    have = df["ear_temp_mean_c"].notna().sum()
    print(f"\n== {name}: {have}/{len(df)} rows with EAR covariates")
    s = df[cov].apply(pd.to_numeric, errors="coerce").agg(["mean", "std", "min", "max"]).T
    s["cv"] = s["std"] / s["mean"].abs()
    s["flat"] = (s["std"].fillna(0) == 0) | (s["cv"] < 0.01)
    print(s.round(4).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ear", default=str(RES / "ear_covariates.csv"))
    ap.add_argument("--out-dir", default=str(RES))
    args = ap.parse_args(argv)

    ear = pd.read_csv(args.ear)
    out = Path(args.out_dir)
    probes = join_probes(ear, pd.read_csv(RES / "probe_runs.csv"))
    hf = join_hf(ear, pd.read_csv(RES / "df_train_hf.csv"))
    probes.to_csv(out / "probe_runs_ear.csv", index=False)
    hf.to_csv(out / "df_train_hf_ear.csv", index=False)
    report("probe runs", probes)
    report("heuristic filtering training jobs", hf)
    print(f"\n-> {out / 'probe_runs_ear.csv'}\n-> {out / 'df_train_hf_ear.csv'}")


if __name__ == "__main__":
    main()
