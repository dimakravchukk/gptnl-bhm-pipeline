"""Predict runtime and energy of a pipeline stage on a corpus the model has
not seen, from a handful of cheap probe runs (anchoring).

Here the "new" corpus is one of the measured corpora, held out, with a few
of its own jobs standing in for probe runs, so the prediction can be checked
against what was actually measured. With your own data, replace `probes`
with your probe runs and `planned` with the jobs you intend to run.

    python examples/predict_new_corpus.py [--stage sn] [--corpus gov_documents] [--fast]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from curation_energy import paths
from curation_energy.columns import CORPUS, ENERGY, RUNTIME
from curation_energy.eval.common import PowerModel, derive_runtime_energy, load_stage_data
from curation_energy.models.bhm import use_cpu_devices
from curation_energy.models.predictor import MODEL_KWARGS, SAMPLER, BHMPredictor
from curation_energy.stages import STAGES


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=sorted(STAGES), default="sn")
    ap.add_argument("--corpus", default="gov_documents", help="corpus to treat as new")
    ap.add_argument("--fast", action="store_true", help="short MCMC run (a minute instead of several)")
    args = ap.parse_args(argv)
    use_cpu_devices()

    # 1. The stage's measured jobs: one row per job, runtime and (where measured) energy.
    stage = STAGES[args.stage]
    jobs = load_stage_data(stage, paths.DATA / stage.data_csv, paths.DATA / stage.energy_csv)
    new = next(c for c in jobs[CORPUS].unique() if stage.base_corpus(c) == args.corpus)

    # 2. Probe runs on the new corpus: here, the first replicate of each config cell.
    #    Real probes are small slices of the corpus; the model works per character.
    target = jobs[jobs[CORPUS] == new]
    probes = target.groupby(stage.cell_col).head(1)
    planned = target.drop(probes.index).reset_index(drop=True)   # the jobs to predict
    train = jobs[jobs[CORPUS] != new]

    # 3. Fit the stage's BHM on the other corpora plus the probes, and the power model.
    sampler = dict(SAMPLER, num_warmup=500, num_samples=500, num_chains=2) if args.fast else SAMPLER
    model = BHMPredictor(stage, model_kwargs=MODEL_KWARGS, **sampler).fit(
        pd.concat([train, probes], ignore_index=True))
    power = PowerModel(stage).fit(train)

    # 4. Predictive samples of log(runtime/char) -> runtime (s), power (W), energy (kJ).
    rng = np.random.default_rng(0)
    R, P, E = derive_runtime_energy(model.predict(planned, 4000, rng), planned, power, rng)

    print(f"{stage.label}, new corpus {new}: {len(probes)} probe runs, {len(planned)} planned jobs")
    print(f"MCMC: {model.divergences} divergences, max R-hat {model.rhat_max:.3f}")
    total_E = E.sum(axis=1)
    lo, hi = np.percentile(total_E, [3, 97])
    print(f"total energy of planned jobs: {np.median(total_E):,.0f} kJ (94% interval {lo:,.0f}-{hi:,.0f})")
    measured = planned[ENERGY].notna().to_numpy()
    if measured.any():
        print(f"  jobs with measured energy ({measured.sum()}): predicted "
              f"{np.median(E[:, measured].sum(axis=1)):,.0f} kJ, measured {planned.loc[measured, ENERGY].sum():,.0f} kJ")
    print(f"total runtime: predicted {np.median(R.sum(axis=1)) / 3600:,.1f} h, "
          f"measured {planned[RUNTIME].sum() / 3600:,.1f} h (summed over tasks)")


if __name__ == "__main__":
    main()
