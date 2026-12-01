# curation-energy

This package predicts the runtime and energy of data-curation pipeline stages before you run them. It also reports how much of the uncertainty in the energy prediction comes from the runtime model and how much from hardware power variation.

It fits Bayesian hierarchical models (BHMs, in NumPyro) to measured pipeline jobs, one model per stage. Each model has a per-corpus effect, partially pooled across corpora. That pooling means a corpus the model has never seen still gets a prediction, drawn from the population of measured corpora (the "zero-shot" condition). Adding a few cheap *probe* runs on the new corpus anchors that prediction ("anchored"). Energy is runtime × per-task power, with power modelled from EAR measurements.

The repository holds the code, the measured data, and every result and table in the paper. The measurements come from two stages of a production LLM pre-training data-curation pipeline (heuristic filtering and Unicode string normalisation) on nine corpora.

## Install

```bash
pip install -e .                    # the model, benchmark and CLI
pip install -e ".[collect,dev]"     # + cluster-side collection tools and tests
```

To reproduce the paper's numbers exactly, use the pinned environment (Python 3.11):

```bash
pip install -r requirements.txt && pip install --no-deps -e .
```

## Quickstart: predict a new corpus from probe runs

```bash
python examples/predict_new_corpus.py --fast              # string normalisation, gov_documents held out
python examples/predict_new_corpus.py --fast --stage hf --corpus code
```

The example treats one measured corpus as new and uses one job per config cell as probes. It fits the BHM to the other corpora plus those probes, then predicts the remaining jobs and compares the prediction with the measurements:

```
string normalisation, new corpus gov_documents: 3 probe runs, 15 planned jobs
total energy of planned jobs: 3,359 kJ (94% interval 3,085-3,621)
total runtime: predicted 35.1 h, measured 34.9 h (summed over tasks)
```

The script is about 40 lines and is the template for using the package from Python. For your own data, replace the probe and planned-job tables.

## Command line

```
curation-energy <command> --help          (or python -m curation_energy)

collect (on the cluster)  experiments, make-probes, forecast-balance, build-times,
                          collect-probe-runs, collect-ear, join-ear
evaluate                  benchmark   leave-one-corpus-out benchmark, BHM vs baselines
                          anchoring   anchored benchmark on the real probe runs
                          calibrate   in-sample calibration (PIT, HDI coverage)
                          loo-exact   exact leave-one-job-out PIT where PSIS-LOO is unreliable
                          hw-share    hardware share of energy variance
```

## Reproducing the paper

```bash
make test          # unit tests, ~1 min
make assets        # every table, figure and cited number from the committed results (seconds)
make reproduce     # rerun every analysis from data/, then the assets (hours)
```

The supplementary material (Sections S1–S6) is `paper/supplement_ict4s.pdf`. `paper/assets/numbers.md` lists every number the paper cites, with the file and selection it comes from. `make -n reproduce` prints the exact command behind each results file.

## Your own pipeline stage

Each stage is one `Stage` object, which holds its data files, design matrix, BHM, power model and probe format. The two stages in the paper are `stages/filtering.py` and `stages/normalisation.py`. For a new stage, `GenericStage` needs only configuration:

```python
from curation_energy.stages import GenericStage, register_stage

register_stage(GenericStage(name="dedup", data_csv="df_train_dedup.csv", energy_csv="df_energy_dedup.csv",
                            design_cols=["log_shard_mb"], cell_col="config", job_key=["run_id"]))
```

The stage then works with the benchmark, anchoring and calibration, from Python or from the CLI (via `CURATION_ENERGY_STAGES`). See [docs/adding_a_stage.md](docs/adding_a_stage.md).

## Repository layout

```
src/curation_energy/   the package
  stages/              one Stage per pipeline stage (+ GenericStage)
  models/              BHMs (bhm.py), their predictor, ML/pooling baselines
  energy/              power models, energy Monte Carlo, variance decomposition
  eval/                LODO benchmark, anchoring, calibration, hardware share
  ingest/              parse raw datatrove/EAR logs into job tables
  collect/             cluster side: SLURM experiment grids, probe building, log collection
  cli.py, paths.py     entry point; data/fits/results locations
data/                  measured job tables, energy, probe runs, corpus metadata (inputs)
fits/                  production posterior fits (.nc)
results/               analysis outputs (benchmark, calibration, anchoring, ...)
paper/assets/          tables, figures and numbers.md/.tex built from results/
scripts/paper/         paper-only analyses and the asset builder
configs/               experiment grids, stage filter configs, probe configs
examples/  docs/  tests/
mock_data/             script to build a small local corpus for probe-builder tests
pipeline_patches/      datatrove 0.3.0 SLURM executor patch used for the measurements
```

All paths resolve against the project root. Set `CURATION_ENERGY_ROOT` to use another folder with its own `data/`, `fits/` and `results/`.

## Collecting new measurements

The `collect` commands run on a SLURM cluster, inside the data-curation pipeline's own environment (`pip install --no-deps -e .` there). They need datatrove 0.3.0 with the patch in `pipeline_patches/` and the EAR energy accounting framework. Cluster locations are set through environment variables (see `collect/settings.py`):

| variable | default |
|---|---|
| `CE_CLUSTER_HOME` | `$HOME` |
| `CE_PIPELINE_DIR` | `<home>/projects/data-curation-pipeline` |
| `CE_EXPERIMENTS_DIR` | `<home>/experiments` |
| `CE_EAR_MONITOR_DIR` | `<home>` (location of `ear_monitor.py`, not part of this repo) |
| `CE_PROJECT_DIR` | none; shared storage with the input datasets and probes, used as `${CE_PROJECT_DIR}` in `configs/` |

Dataset paths go in `configs/experiments/datasets.yaml`, which is gitignored; copy `datasets.example.yaml` to start. Probe building is covered in [docs/anchoring.md](docs/anchoring.md).

## License

Code is under the [MIT License](LICENSE). The measurements, results and paper assets (`data/`, `fits/`, `results/`, `paper/`) are under [CC BY 4.0](LICENSE-DATA).
