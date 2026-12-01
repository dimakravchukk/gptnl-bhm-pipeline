"""curation-energy: one entry point for every pipeline step.

    curation-energy <command> [args...]      (or: python -m curation_energy ...)
    curation-energy <command> --help

Each command is a module with a main(argv) function; modules are imported
lazily, so the cluster-side `collect` commands work without JAX installed.
"""
from __future__ import annotations

import importlib
import sys

# command -> (module, one-line description), grouped by workflow step
COMMANDS: dict[str, tuple[str, str]] = {
    # 1. collect: generate and run experiments on the cluster, gather their logs
    "experiments":       ("curation_energy.collect.experiments",
                          "generate / submit / track SLURM experiment grids"),
    "make-probes":       ("curation_energy.collect.make_probes",
                          "build probe shards for anchoring a new corpus"),
    "forecast-balance":  ("curation_energy.collect.forecast_balance",
                          "forecast probe feasibility at full-scale sizes"),
    "build-times":       ("curation_energy.collect.build_times",
                          "per corpus x stage probe build times from a make-probes log"),
    "collect-probe-runs": ("curation_energy.collect.collect_probe_runs",
                           "one CSV row per probe run (-> data/probe_runs.csv)"),
    "collect-ear":       ("curation_energy.collect.collect_ear_covariates",
                          "per-run EAR covariates (-> data/ear_covariates.csv)"),
    "join-ear":          ("curation_energy.collect.join_ear_covariates",
                          "join EAR covariates onto probe and training runs"),
    # 2. evaluate: benchmark the BHM against baselines
    "benchmark":         ("curation_energy.eval.benchmark",
                          "leave-one-corpus-out benchmark, BHM vs baselines"),
    "anchoring":         ("curation_energy.eval.anchoring",
                          "anchored benchmark on the real probe runs"),
    "calibrate":         ("curation_energy.eval.calibration",
                          "in-sample calibration (PIT, HDI coverage)"),
    "loo-exact":         ("curation_energy.eval.loo_exact",
                          "exact leave-one-job-out PIT where PSIS-LOO is unreliable"),
    "hw-share":          ("curation_energy.eval.hw_share",
                          "hardware share of energy variance per stage and corpus"),
}


def usage() -> str:
    width = max(map(len, COMMANDS))
    lines = [__doc__.strip(), "", "commands:"]
    lines += [f"  {name:<{width}}  {desc}" for name, (_, desc) in COMMANDS.items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(usage())
        return 0
    name, rest = argv[0], argv[1:]
    if name not in COMMANDS:
        print(f"unknown command {name!r}\n\n{usage()}", file=sys.stderr)
        return 2
    module = importlib.import_module(COMMANDS[name][0])
    sys.argv = [f"curation-energy {name}", *rest]  # so argparse shows the right prog name
    result = module.main(rest)
    return result if isinstance(result, int) else 0


if __name__ == "__main__":
    sys.exit(main())
