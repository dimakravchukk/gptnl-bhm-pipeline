"""A new pipeline stage, defined from configuration only, runs through the
whole benchmark (BHM + baselines, zero-shot and anchored) and the CLI."""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from curation_energy.eval.common import PowerModel, load_stage_data
from curation_energy.eval.lodo import run_lodo
from curation_energy.models.baselines import build_baselines
from curation_energy.models.predictor import BHMPredictor
from curation_energy.stages import STAGES, GenericStage, register_stage

FAST = dict(num_warmup=200, num_samples=200, num_chains=1)


def make_dedup_jobs(seed=0) -> pd.DataFrame:
    """Synthetic 'deduplication' jobs: runtime/char depends on the corpus and
    on log shard size; energy = runtime x ~25 W."""
    rng = np.random.default_rng(seed)
    rows = []
    for c, a in enumerate([-12.0, -12.4, -11.8, -12.2, -12.6]):
        for cfg, x in [("small", -1.0), ("medium", 0.0), ("large", 1.0)]:
            for rep in (1, 2):
                y = a + 0.25 * x + 0.03 * rng.normal()
                chars = 5e8
                runtime = np.exp(y) * chars
                rows.append({"run_id": f"c{c}_{cfg}_r{rep}", "corpus": f"c{c}", "config": cfg,
                             "log_shard_mb": x, "total_chars": chars, "runtime_s": runtime,
                             "log_rt_per_char": y, "rep": rep})
    jobs = pd.DataFrame(rows)
    energy = jobs[["run_id"]].assign(energy_kj_measured=jobs.runtime_s * rng.normal(25, 1, len(jobs)) / 1000)
    return jobs, energy


@pytest.fixture
def dedup(tmp_path):
    jobs, energy = make_dedup_jobs()
    jobs.to_csv(tmp_path / "df_train_dedup.csv", index=False)
    energy.to_csv(tmp_path / "df_energy_dedup.csv", index=False)
    stage = GenericStage(name="dedup_test", label="deduplication", data_csv="df_train_dedup.csv",
                         energy_csv="df_energy_dedup.csv", design_cols=["log_shard_mb"],
                         cell_col="config", job_key=["run_id"])
    yield stage, tmp_path
    STAGES.pop(stage.name, None)


def test_generic_stage_runs_the_benchmark(dedup):
    stage, data = dedup
    register_stage(stage)
    df = load_stage_data(stage, data / stage.data_csv, data / stage.energy_csv)
    assert df["energy_kj_measured"].notna().all()

    probes = df[(df.corpus == "c4") & (df.config == "medium")]
    factories = {"bhm": lambda: BHMPredictor(stage, model_kwargs={"centered": True}, **FAST)}
    factories.update(build_baselines(stage, only=["complete_pooling", "rf"]))
    res = run_lodo(df, stage, factories, held_out=["c4"], probes=probes, n_samples=300, log=lambda _: None)

    assert set(res.condition) >= {"zero_shot", "anchored"}
    bhm = res[res.model == "bhm"].set_index("condition")
    assert np.isfinite(bhm.loc["zero_shot", "rt_mape"])
    # one anchoring config pins the corpus intercept: anchored beats zero-shot
    assert bhm.loc["anchored", "rt_mape"] < bhm.loc["zero_shot", "rt_mape"]
    assert bhm.loc["anchored", "rt_mape"] < 10
    assert bhm.loc["anchored", "e_mape"] < 15


def test_generic_stage_power_and_unseen_prediction(dedup):
    stage, data = dedup
    df = load_stage_data(stage, data / stage.data_csv, data / stage.energy_csv)
    assert PowerModel(stage).fit(df).params["mean"] == pytest.approx(25, abs=1)
    m = BHMPredictor(stage, **FAST).fit(df[df.corpus != "c0"])
    y = m.predict(df[df.corpus == "c0"].reset_index(drop=True), 100, np.random.default_rng(0))
    assert y.shape == (100, 6) and np.isfinite(y).all()


def test_generic_stage_rejects_unknown_attributes():
    with pytest.raises(TypeError, match="unknown Stage attribute"):
        GenericStage(name="x", data_csv="x.csv", design_cols=[], cell_col="c", job_key=["id"], nonsense=1)


def test_plugin_stage_is_available_to_the_cli(dedup, tmp_path):
    stage, data = dedup
    (tmp_path / "my_stages.py").write_text(
        "from curation_energy.stages import GenericStage, register_stage\n"
        "register_stage(GenericStage(name='dedup', data_csv='df_train_dedup.csv',\n"
        "    energy_csv='df_energy_dedup.csv', design_cols=['log_shard_mb'],\n"
        "    cell_col='config', job_key=['run_id']))\n")
    out = tmp_path / "bench.csv"
    env = {"CURATION_ENERGY_STAGES": "my_stages", "CURATION_ENERGY_ROOT": str(tmp_path),
           "PYTHONPATH": str(tmp_path), "PATH": ""}
    subprocess.run([sys.executable, "-m", "curation_energy", "benchmark", "--stage", "dedup",
                    "--data", str(data / "df_train_dedup.csv"), "--energy", str(data / "df_energy_dedup.csv"),
                    "--held-out", "c1", "--only", "complete_pooling", "--out", str(out)],
                   check=True, env=env, capture_output=True)
    res = pd.read_csv(out)
    assert list(res.model) == ["complete_pooling"] and res.rt_mape.notna().all()
