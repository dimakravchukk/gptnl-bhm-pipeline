"""String normalisation: runtime depends on the corpus and the Unicode
normalisation form (NFC baseline, NFD, NFKC), with a corpus x form interaction.
Power is a two-component Gaussian mixture per form.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..columns import FORM, FORM_IDX
from ..energy.power import MixturePerGroupPower
from ..models.bhm import model_offset_interaction_no_ntasks, model_offset_interaction_no_ntasks_meta
from .base import Stage

NORM_FORMS = ["NFC", "NFD", "NFKC"]  # index 0 is the baseline form


class StringNormalisation(Stage):
    name = "sn"
    label = "string normalisation"

    data_csv = "df_train_str_norm.csv"
    energy_csv = "df_energy_str_norm.csv"
    cell_col = FORM
    job_key = ["run_id"]

    bhm_model = staticmethod(model_offset_interaction_no_ntasks)
    bhm_meta_model = staticmethod(model_offset_interaction_no_ntasks_meta)
    post_vars = ["gamma0", "sigma_alpha", "alpha_c", "delta", "sigma_delta", "delta_corpus", "tau"]

    power = MixturePerGroupPower(FORM_IDX)
    production_fit = "fit_str_norm_production.nc"

    collect_name = "string_normalization"
    central_probe_config = "NFC"
    meta_reference = ("hf", "sn")  # the nine experimental corpora
    default_meta_cols = ["length_mean", "length_std", "avg_word_length_mean"]
    optional_meta_cols = ["nfd_expansion_mean"]

    def prepare_jobs(self, df):
        if FORM_IDX not in df:
            df[FORM_IDX] = df[FORM].map({f: i for i, f in enumerate(NORM_FORMS)})
        return df

    def design_matrix(self, df):
        form = df[FORM_IDX].to_numpy(int)
        return np.stack([form == k for k in range(1, len(NORM_FORMS))], axis=1).astype(float)

    def bhm_args(self, df, c_idx, J):
        return [c_idx, df[FORM_IDX].to_numpy(int), J, len(NORM_FORMS)]

    def corpus_mu(self, p, j, sub, rng, x=None, meta_on_slope=False):
        n = p["tau"].shape[0]
        f = sub[FORM_IDX].to_numpy(int)
        if j is None:
            a = self.unseen_intercept(p, x, n, rng)
            K = p["delta"].shape[1]
            eta = np.concatenate([np.zeros((n, 1)),
                                  p["sigma_delta"][:, None] * rng.standard_normal((n, K - 1))], axis=1)
            d = p["delta"] + eta
        else:
            a, d = p["alpha_c"][:, j], p["delta_corpus"][:, j, :]
        return a[:, None] + d[:, f]

    def probe_to_jobs(self, p):
        return pd.DataFrame({
            "run_id": p["run_id"], "corpus": p["model_corpus"], "normalization_form": p["config"],
            "n_tasks": p["n_tasks"], "runtime_s": p["runtime_s"], "total_chars": p["total_chars"],
            "total_docs": p["total_docs"], "replicate": "r" + p["rep"].astype(str), "is_anchor": False,
            "log_rt_per_char": p["log_rt_per_char"], "log_n_tasks": np.log(p["n_tasks"]),
            "form_idx": p["form_idx"].astype(int), "probe_power_w": p["ear_p_mean_w"],
        })
