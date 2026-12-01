"""LODO benchmark: BHM vs baselines under identical conditions.

    curation-energy benchmark --stage hf
    curation-energy benchmark --stage hf --only bhm --held-out code scientific
    curation-energy benchmark --stage hf --probes results/probe_hf.csv
    curation-energy benchmark --stage sn --meta data/stats_by_dataset.csv --only +meta +meta_all --update

Writes results/benchmark_{stage}.csv (one row per model x corpus x condition).

--probes  probe CSV (real small-scale probe runs, same columns as --data).
          Without it only the zero-shot condition runs. Probe jobs that also
          appear in --data are removed from the anchored test set.

--meta    per-corpus metadata (wide, or the long stats_by_dataset format).
          Features missing for any of the experimental corpora are dropped.
          Each ML baseline then also runs as
            <model>+meta      the stage's feature set (--meta-cols, default
                              stage.default_meta_cols; stage.optional_meta_cols added
                              when present in the file)
            <model>+meta_all  every available feature
          and the BHM as bhm+meta (metadata on the corpus intercept) and, for
          filtering, bhm+meta_slope (intercept and slope); curated set only.
--update  replace matching (model, corpus, condition) rows in an existing
          --out file instead of overwriting it.

The power model (Normal for hf, per-form 2-component GMM for sn) is refit in
every fold from the training rows' energy/runtime; its parameters are logged
and stored in the power_params column.
"""
from __future__ import annotations

import argparse
import inspect
from pathlib import Path


from curation_energy import paths
from curation_energy.models.bhm import use_cpu_devices
import pandas as pd

from curation_energy.models.baselines import BASELINE_NAMES, build_baselines, selected
from curation_energy.models.predictor import MODEL_KWARGS, SAMPLER, BHMPredictor
from curation_energy.eval.common import (
    CORPUS, STAGES, experimental_corpora, load_meta, load_stage_data, meta_for_stage, resolve_corpora,
)
from curation_energy.eval.lodo import run_lodo



def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=sorted(STAGES), required=True)
    p.add_argument("--data", help="runtime jobs CSV (default: the stage's data/df_train_*.csv)")
    p.add_argument("--energy", help="measured energy CSV (default: data/df_energy_*.csv); 'none' to skip")
    p.add_argument("--probes", help="probe CSV enabling the anchored condition")
    p.add_argument("--meta", help="per-corpus metadata CSV (wide or long stats format)")
    p.add_argument("--meta-cols", nargs="+", help="features for the +meta variant (default: per stage)")
    p.add_argument("--held-out", nargs="+", help="corpora to hold out (default: all)")
    p.add_argument("--only", nargs="+",
                   help=f"models to run: bhm {' '.join(BASELINE_NAMES)}, full names like rf+meta, "
                        "or a variant suffix like +meta_all")
    p.add_argument("--n-samples", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-warmup", type=int, default=SAMPLER["num_warmup"])
    p.add_argument("--num-samples", type=int, default=SAMPLER["num_samples"])
    p.add_argument("--num-chains", type=int, default=SAMPLER["num_chains"])
    p.add_argument("--target-accept", type=float, default=SAMPLER["target_accept_prob"])
    p.add_argument("--non-centered", action="store_true",
                   help="use the production (non-centred) parameterisation of the corpus effects")
    p.add_argument("--gamma0-loc", type=float,
                   help="prior mean of gamma0, for BHMs that take it (normalisation; default -16)")
    p.add_argument("--out", help="output CSV (default: results/benchmark_{stage}.csv)")
    p.add_argument("--update", action="store_true", help="upsert rows into an existing --out file")
    return p.parse_args(argv)


def main(argv=None):
    use_cpu_devices()
    args = parse_args(argv)
    stage = STAGES[args.stage]

    data_csv = args.data or paths.DATA / stage.data_csv
    energy_csv = None if args.energy == "none" else (args.energy or paths.DATA / stage.energy_csv)
    df = load_stage_data(stage, data_csv, energy_csv)
    corpora = sorted(df[CORPUS].unique())
    held_out = resolve_corpora(args.held_out, corpora, stage)

    probes = None
    if args.probes:
        probes = pd.read_csv(args.probes)
        probes[CORPUS] = resolve_corpora(probes[CORPUS].tolist(), corpora, stage)

    metas = {}
    if args.meta:
        reference = [STAGES[n] for n in stage.meta_reference] if stage.meta_reference else [stage]
        meta = load_meta(args.meta, experimental_corpora(reference))
        cols = args.meta_cols or (stage.default_meta_cols
                                  + [c for c in stage.optional_meta_cols if c in meta.columns])
        metas = {"meta": meta_for_stage(meta, cols, corpora, stage),
                 "meta_all": meta_for_stage(meta, list(meta.columns), corpora, stage)}
        print(f"+meta features ({len(cols)}): {cols}")
        print(f"+meta_all features ({meta.shape[1]}): {list(meta.columns)}")

    factories = {}
    mcmc_kwargs = dict(num_warmup=args.num_warmup, num_samples=args.num_samples,
                       num_chains=args.num_chains, target_accept_prob=args.target_accept)
    model_kwargs = {**MODEL_KWARGS, "centered": not args.non_centered}
    if args.gamma0_loc is not None:
        if "gamma0_loc" not in inspect.signature(stage.bhm_model).parameters:
            raise SystemExit(f"--gamma0-loc: the {stage.label} BHM has no gamma0_loc prior argument")
        model_kwargs["gamma0_loc"] = args.gamma0_loc
    bhm_variants = {"bhm": {}}
    if "meta" in metas:
        bhm_variants["bhm+meta"] = {"meta": metas["meta"]}
        if stage.has_slope:
            bhm_variants["bhm+meta_slope"] = {"meta": metas["meta"], "meta_on_slope": True}
    for name, kw in bhm_variants.items():
        if selected(name, args.only):
            factories[name] = lambda kw=kw: BHMPredictor(stage, seed=args.seed, model_kwargs=model_kwargs,
                                                         **kw, **mcmc_kwargs)
    print(f"sampler: {mcmc_kwargs}  model_kwargs: {model_kwargs}")
    factories.update(build_baselines(stage, metas=metas, only=args.only, seed=args.seed))
    if not factories:
        raise SystemExit(f"--only {args.only} selected no models")

    print(f"stage={stage.name}  jobs={len(df)}  held_out={held_out}  models={list(factories)}")
    results = run_lodo(df, stage, factories, held_out, probes, n_samples=args.n_samples, seed=args.seed)

    out = Path(args.out) if args.out else paths.RESULTS / f"benchmark_{stage.name}.csv"
    if args.update and out.exists():
        key = ["model", CORPUS, "condition"]
        old = pd.read_csv(out)
        kept = old.merge(results[key], on=key, how="left", indicator=True)["_merge"] == "left_only"
        results = pd.concat([old[kept.to_numpy()], results], ignore_index=True)
    results.to_csv(out, index=False)
    print(f"wrote {out} ({len(results)} rows)")
    return results


if __name__ == "__main__":
    main()
