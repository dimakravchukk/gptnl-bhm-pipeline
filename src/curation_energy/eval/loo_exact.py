"""Exact leave-one-job-out PIT for the jobs where PSIS-LOO is unreliable.

    curation-energy loo-exact

For every BHM job in results/calibration_{stage}.csv with Pareto k > 0.7,
refits the BHM (uniform sampler setting) on all other jobs and computes the
PIT of the left-out job from the refit's predictive, including job noise tau
(the same quantity az.loo_pit estimates). One job with the median Pareto k is
refit as a control, to check that exact and PSIS agree where PSIS is reliable.
Writes results/loo_exact_{stage}.csv; make_paper_assets.py replaces the PSIS
LOO-PIT of the flagged jobs with these values.
"""
from __future__ import annotations

import argparse


import numpy as np
from curation_energy import paths
from curation_energy.models.bhm import use_cpu_devices
import pandas as pd

from curation_energy.models.predictor import MODEL_KWARGS, SAMPLER, BHMPredictor
from curation_energy.eval.common import CORPUS, STAGES, TARGET, load_stage_data

K_MAX = 0.7


def main(argv=None):
    use_cpu_devices()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-samples", type=int, default=8000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    for st_name, stage in STAGES.items():
        df = load_stage_data(stage, paths.DATA / stage.data_csv, paths.DATA / stage.energy_csv).reset_index(drop=True)
        cal = pd.read_csv(paths.RESULTS / f"calibration_{st_name}.csv")
        bhm = cal[cal["model"] == "bhm"].reset_index(drop=True)
        assert len(bhm) == len(df) and (bhm[CORPUS] == df[CORPUS]).all(), "calibration rows out of df order"
        flagged = bhm.index[bhm["pareto_k"] > K_MAX].tolist()
        ok = bhm.index[bhm["pareto_k"] <= K_MAX]
        control = int((bhm.loc[ok, "pareto_k"] - bhm.loc[ok, "pareto_k"].median()).abs().idxmin())
        rows = []
        for j, role in [(j, "flagged") for j in flagged] + [(control, "control")]:
            m = BHMPredictor(stage, seed=args.seed, model_kwargs=MODEL_KWARGS, **SAMPLER).fit(df.drop(index=j))
            y = m.predict(df.iloc[[j]], args.n_samples, np.random.default_rng(args.seed))[:, 0]
            rows.append({"row": j, "role": role, CORPUS: df[CORPUS].iat[j], stage.cell_col: df[stage.cell_col].iat[j],
                         "pareto_k": bhm.at[j, "pareto_k"], "pit_psis": bhm.at[j, "pit_loo"],
                         "pit_exact": float((y <= df[TARGET].iat[j]).mean()),
                         **{f"refit_{k}": v for k, v in m.diagnostics().items() if k in ("divergences", "rhat_max")}})
            print(st_name, rows[-1])
        out = paths.RESULTS / f"loo_exact_{st_name}.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
