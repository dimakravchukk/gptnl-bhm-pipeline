# Reproduce every result and paper asset from the measured data in data/.
#
#   make install      editable install with all extras (exact paper env: see README)
#   make test         unit tests (~1 min)
#   make assets       paper tables/figures from the committed results (seconds)
#   make reproduce    rerun every analysis, then the assets (hours: full MCMC per fold)
#
# Each analysis target can also be run on its own; `make -n reproduce` lists the commands.

PY     ?= python
CE     ?= curation-energy
META   := data/stats_by_dataset.csv
STAGES := hf sn

.PHONY: install test assets reproduce benchmark noncentered anchoring calibration \
        hw-share sensitivity checks example

install:
	$(PY) -m pip install -e ".[collect,dev]"

test:
	$(PY) -m pytest

assets:
	$(PY) scripts/paper/make_paper_assets.py

reproduce: benchmark noncentered anchoring calibration hw-share sensitivity checks assets

# Zero-shot LODO benchmark, BHM vs baselines, with and without corpus metadata.
benchmark:
	for s in $(STAGES); do $(CE) benchmark --stage $$s --meta $(META) || exit 1; done

# The production (non-centred) parameterisation under the benchmark, for the comparison table.
noncentered:
	for s in $(STAGES); do $(CE) benchmark --stage $$s --meta $(META) --only bhm --non-centered \
	  --num-warmup 2000 --target-accept 0.95 --out results/benchmark_$${s}_noncentered.csv || exit 1; done

# Anchored benchmark on the real probe runs (data/probe_runs.csv).
anchoring:
	$(CE) anchoring

# In-sample calibration, then exact LOO for the jobs PSIS-LOO flags.
calibration:
	for s in $(STAGES); do $(CE) calibrate --stage $$s && $(CE) calibrate --stage $$s --production || exit 1; done
	$(CE) loo-exact

# Hardware share of energy variance (needs benchmark).
hw-share: benchmark
	for s in $(STAGES); do $(CE) hw-share --stage $$s && $(CE) hw-share --stage $$s --production || exit 1; done

# Prior sensitivity of the normalisation BHM (in-sample and zero-shot).
sensitivity:
	$(PY) scripts/paper/prior_sensitivity.py --alt-loc -14
	$(CE) benchmark --stage sn --only bhm --gamma0-loc -14 --out results/prior_sensitivity_sn_lodo.csv

# Paper-only checks: intercept HDIs, production vs refit, the index-0 bug reproduction.
checks: noncentered hw-share
	$(PY) scripts/paper/intercept_hdi.py
	$(PY) scripts/paper/compare_production.py
	$(PY) scripts/paper/index0_check.py

example:
	$(PY) examples/predict_new_corpus.py --fast
