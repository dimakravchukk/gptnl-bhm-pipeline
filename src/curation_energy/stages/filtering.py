"""Heuristic filtering: runtime depends on the corpus and, linearly, on the
filter threshold alpha_cfg = max_non_alpha_ratio - 0.80, with a corpus-specific
slope. Power is a single Normal across jobs.
"""
from __future__ import annotations

import pandas as pd

from ..columns import ALPHA, CONFIG, CORPUS, FORM
from ..energy.power import NormalPower
from ..models.bhm import model_offset_hf, model_offset_hf_meta
from .base import Stage

ALPHA_DEFAULT = 0.80


class HeuristicFiltering(Stage):
    name = "hf"
    label = "heuristic filtering"

    data_csv = "df_train_hf.csv"
    energy_csv = "df_energy_hf.csv"
    cell_col = CONFIG
    job_key = [CORPUS, CONFIG, "n_tasks", "rep"]
    # filtering ran on the string-normalisation outputs, so its corpora carry this suffix
    corpus_suffix = "_str_norm"

    bhm_model = staticmethod(model_offset_hf)
    bhm_meta_model = staticmethod(model_offset_hf_meta)
    post_vars = ["gamma0", "sigma_alpha", "alpha_c", "beta_alpha", "sigma_beta", "beta_c", "tau"]
    has_slope = True

    power = NormalPower()
    production_fit = "fit_hf_production.nc"

    collect_name = "heuristic_filtering"
    central_probe_config = "ro_alpha065"
    meta_reference = ("hf", "sn")  # the nine experimental corpora
    default_meta_cols = ["length_mean", "non_alpha_digit_ratio_mean", "stop_word_ratio_mean"]

    def prepare_energy(self, e):
        # the energy CSV stores the filtering config in normalization_form and
        # the replicate only as the run_id suffix
        e = e.rename(columns={FORM: CONFIG})
        e["rep"] = e["run_id"].str.extract(r"_r(\d+)$")[0].astype(int)
        return e

    def design_matrix(self, df):
        return df[[ALPHA]].to_numpy(float)

    def bhm_args(self, df, c_idx, J):
        return [c_idx, df[ALPHA].to_numpy(float), J]

    def corpus_mu(self, p, j, sub, rng, x=None, meta_on_slope=False):
        n = p["tau"].shape[0]
        if j is None:
            a = self.unseen_intercept(p, x, n, rng)
            b_mean = p["beta_alpha"]
            if x is not None and meta_on_slope:
                b_mean = b_mean + p["w_beta"] @ x
            b = b_mean + p["sigma_beta"] * rng.standard_normal(n)
        else:
            a, b = p["alpha_c"][:, j], p["beta_c"][:, j]
        return a[:, None] + b[:, None] * sub[ALPHA].to_numpy(float)[None, :]

    def probe_to_jobs(self, p):
        return pd.DataFrame({
            "corpus": p["model_corpus"], "corpus_dir": p["model_corpus"], "config": p["config"],
            "rep": p["rep"], "max_non_alpha_ratio": p["alpha_cfg"] + ALPHA_DEFAULT, "runtime_s": p["runtime_s"],
            "total_docs": p["total_docs"], "total_chars": p["total_chars"], "n_tasks": p["n_tasks"],
            "is_anchor": False, "alpha_cfg": p["alpha_cfg"], "log_rt_per_char": p["log_rt_per_char"],
            "probe_power_w": p["ear_p_mean_w"],
        })
