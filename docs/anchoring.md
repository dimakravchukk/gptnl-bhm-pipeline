# Adding a new corpus (anchoring)

A small probe gives a new corpus a usable prediction without a full run. Each stage needs enough probe runs to identify its corpus-specific terms. Filtering needs 4, one per config sweep point, so the slope is identified. String normalisation needs 3, one per form.

## 1. Build and run the probes (cluster)

```bash
curation-energy make-probes --config configs/probes/snellius.yaml --corpus my_corpus
curation-energy experiments generate --grid <probe grid in configs/experiments/grids.yaml>
curation-energy experiments submit --grid <same grid>
curation-energy collect-probe-runs -o data/probe_runs.csv      # one row per probe run
```

## 2. Predict

From Python, fit the stage's BHM on the measured corpora plus the probe rows, then predict the jobs you plan to run. `examples/predict_new_corpus.py` shows this end to end; `stage.probe_to_jobs()` converts rows of `probe_runs.csv` into the stage's job-table format.

```python
from curation_energy.stages import STAGES
from curation_energy.models.predictor import BHMPredictor, MODEL_KWARGS, SAMPLER
from curation_energy.eval.common import PowerModel, derive_runtime_energy

stage = STAGES["sn"]
model = BHMPredictor(stage, model_kwargs=MODEL_KWARGS, **SAMPLER).fit(pd.concat([jobs, probes]))
R, P, E = derive_runtime_energy(model.predict(planned, 4000, rng), planned,
                                PowerModel(stage).fit(jobs), rng)   # runtime s, power W, energy kJ
```

To evaluate anchoring rather than use it, `curation-energy anchoring` runs the anchored LODO benchmark on every probe size and config variant in `data/probe_runs.csv`. It writes the results to `results/anchoring/`.

## Updating the production fits

`models.bhm.fit_anchored(base_csv, probe_csv, model, extra_design_cols, save_to=...)` refits a production model (`fits/*.nc`) with one new corpus added:

```python
from curation_energy.models.bhm import fit_anchored, model_offset_interaction_no_ntasks

dataset, idata = fit_anchored(
    "data/df_train_str_norm.csv", "probe_sn.csv",
    model_offset_interaction_no_ntasks, extra_design_cols=["form_idx"],
    save_to="fits/fit_str_norm_production.nc",
)
```

`save_to` overwrites both the `.nc` fit and the base CSV in place, so copy them first if you want a snapshot. `dataset.corpora` / `dataset.corp2idx` give the new corpus's index for `energy.run_energy_mc_hf` / `run_energy_mc_str_norm`.
