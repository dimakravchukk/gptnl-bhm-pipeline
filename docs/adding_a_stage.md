# Adding a pipeline stage

The benchmark, anchoring, calibration and energy code don't know about specific stages. They get everything stage-specific from a `Stage` object (`src/curation_energy/stages/`). To model a new data-curation step, you register one such object.

## 1. Measure it

You need one CSV row per pipeline job (the *job table*), with at least these columns:

| column | meaning |
|---|---|
| `corpus` | corpus name |
| `total_chars` | characters processed by the job |
| `runtime_s` | runtime summed over the job's tasks (s) |
| `log_rt_per_char` | `log(runtime_s / total_chars)`, the modelling target |
| your design columns | numeric job settings that change runtime, e.g. a threshold or shard size |
| a cell column | identifies a configuration within a corpus; errors are averaged per cell |
| key column(s) | uniquely identify a job, e.g. `run_id` |

Measured energy goes in a separate CSV: the key column(s) plus `energy_kj_measured`. Leave out the jobs that weren't measured. Put both files in `data/`, or point `CURATION_ENERGY_ROOT` at a folder that has its own `data/`.

The `curation-energy collect-*` commands produce these tables from datatrove logs and EAR energy reports on a SLURM cluster. Any other measurement setup works too, as long as it writes the same columns.

## 2. Describe it

In most cases a `GenericStage` is enough. It fits partially pooled corpus intercepts, population-level slopes on your design columns, and a single Normal distribution for per-task power:

```python
# my_stages.py
from curation_energy.stages import GenericStage, register_stage

register_stage(GenericStage(
    name="dedup", label="deduplication",
    data_csv="df_train_dedup.csv", energy_csv="df_energy_dedup.csv",
    design_cols=["log_shard_mb"],     # centre numeric settings around a sensible default
    cell_col="config", job_key=["run_id"],
))
```

If the stage needs corpus-specific slopes, categorical effects (like the normalisation form) or a different power model, subclass `Stage` instead. `stages/filtering.py` and `stages/normalisation.py` are two complete examples. Each method you override is documented in `stages/base.py`:

- **BHM.** `bhm_model` is a numpyro model, `bhm_args()` builds its positional arguments, and `post_vars` lists the posterior sites the predictor needs. `corpus_mu()` computes the linear predictor for a corpus the model has already seen, or draws one from the population for an unseen corpus (use `unseen_intercept()`). Add the model's variable names to `MODEL_VARS` in `models/bhm.py` if you want to save and reload fits.
- **Power.** `power` is `NormalPower()` or `MixturePerGroupPower(column)`. You can also write your own class with `fit()` and `sample()` methods.
- **Baselines.** `design_matrix()` returns the non-corpus features that the ML baselines use.
- **Optional.** `prepare_jobs()` / `prepare_energy()` add derived columns after loading. `bhm_meta_model` and `has_slope` enable the corpus-metadata variants. `probe_to_jobs()`, `collect_name` and `central_probe_config` are needed for `curation-energy anchoring`.

## 3. Run it

To make the stage visible to the CLI, list its module in `CURATION_ENERGY_STAGES`:

```bash
export CURATION_ENERGY_STAGES=my_stages      # comma-separated; must be importable
curation-energy benchmark --stage dedup                       # zero-shot LODO, BHM vs baselines
curation-energy benchmark --stage dedup --probes probes.csv   # + anchored condition
curation-energy calibrate --stage dedup
```

Or call it from Python, as `examples/predict_new_corpus.py` does. `tests/test_custom_stage.py` runs a `GenericStage` on synthetic data through the full benchmark and the CLI, and is a good template.
