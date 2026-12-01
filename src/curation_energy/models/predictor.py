"""The stage's BHM (models/bhm.py) behind the Predictor interface.

Seen corpus  : posterior predictive with that corpus's own parameters.
Unseen corpus: one population-level draw of the corpus parameters per
               posterior sample, shared across all rows of that corpus
               (centred on X_c·w for the metadata variants).
Both include observation noise tau.

Variants (name):
  bhm             production models
  bhm+meta        corpus metadata as group-level predictors on the intercept
  bhm+meta_slope  stages with a varying slope: metadata on intercept and slope
Metadata features are standardised on each fold's training corpora.
"""
from __future__ import annotations

import arviz as az
import jax
import numpy as np
import pandas as pd

from ..columns import CORPUS, TARGET
from ..stages.base import Stage
from .bhm import fit_corpora, fit_mcmc, flatten_posterior

# The one sampler setting used for every benchmark, in-sample and sensitivity fit.
# Centred corpus intercepts: the non-centred production parameterisation left a
# gamma0 <-> z ridge (R-hat up to 2) because tau is tiny and every corpus is
# pinned by its data. Filtering slopes stay non-centred: they are weakly
# identified, and centring them made a sigma_beta funnel (178 divergences in
# one bhm+meta_slope fold). Each model gets only the kwargs it accepts, so
# centered_slope is ignored by stages without a slope.
SAMPLER = dict(num_warmup=4000, num_samples=2000, num_chains=4, target_accept_prob=0.99)
MODEL_KWARGS = {"centered": True, "centered_slope": False}


class BHMPredictor:

    def __init__(self, stage: Stage, seed: int = 0, meta: pd.DataFrame | None = None,
                 meta_on_slope: bool = False, model_kwargs: dict | None = None, **mcmc_kwargs):
        if meta_on_slope and (meta is None or not stage.has_slope):
            raise ValueError("meta_on_slope needs metadata and a stage with a varying slope")
        self.stage = stage
        self.seed = seed
        self.meta = meta
        self.meta_on_slope = meta_on_slope
        self.model_kwargs = model_kwargs or {}
        self.mcmc_kwargs = mcmc_kwargs
        self.name = "bhm" if meta is None else ("bhm+meta_slope" if meta_on_slope else "bhm+meta")

    @classmethod
    def from_posterior(cls, stage: Stage, idata: az.InferenceData, corpora: list[str]) -> "BHMPredictor":
        """Wrap an existing production fit (e.g. load_and_validate_fit of a .nc).

        corpora: the corpora of the data being predicted. If the fit stores its
        own corpus order (save_fit(corpora=...)), that order is used and must
        contain the same corpora; otherwise corpora must be the ordering the
        fit was produced with.
        """
        self = cls(stage)
        stored = fit_corpora(idata)
        if stored is not None and set(stored) != set(corpora):
            raise ValueError(f"fit was produced for corpora {stored}, data has {sorted(corpora)}")
        self.corpora = list(stored if stored is not None else corpora)
        self.corp2idx = {c: i for i, c in enumerate(self.corpora)}
        self.post = {v: flatten_posterior(idata, v) for v in self._post_vars()}
        n_cols = self.post["alpha_c"].shape[1]
        if n_cols != len(self.corpora):
            raise ValueError(f"fit has {n_cols} corpora, got ordering of {len(self.corpora)}")
        return self

    def _post_vars(self) -> list[str]:
        names = list(self.stage.post_vars)
        if self.meta is not None:
            names.append("w_alpha")
        if self.meta_on_slope:
            names.append("w_beta")
        return names

    def _standardised(self, corpora: list[str]) -> np.ndarray:
        return ((self.meta.loc[corpora] - self.x_mean) / self.x_std).to_numpy(float)

    # ── fit ──────────────────────────────────────────────────────────────────
    def fit(self, train_df: pd.DataFrame) -> "BHMPredictor":
        self.corpora = sorted(train_df[CORPUS].unique())
        self.corp2idx = {c: i for i, c in enumerate(self.corpora)}
        c_idx = train_df[CORPUS].map(self.corp2idx).to_numpy()
        y = train_df[TARGET].to_numpy(float)
        J = len(self.corpora)
        key = jax.random.PRNGKey(self.seed)

        args = self.stage.bhm_args(train_df, c_idx, J)
        model = self.stage.bhm_model
        if self.meta is not None:
            if self.stage.bhm_meta_model is None:
                raise ValueError(f"stage {self.stage.name!r} has no metadata BHM")
            model = self.stage.bhm_meta_model
            train_meta = self.meta.loc[self.corpora]
            self.x_mean, self.x_std = train_meta.mean(), train_meta.std(ddof=0)
            args.append(self._standardised(self.corpora))

        kwargs = self.stage.model_kwargs_for(model, {"meta_on_slope": self.meta_on_slope, **self.model_kwargs})
        mcmc, idata = fit_mcmc(model, key, *args, y=y, **kwargs, **self.mcmc_kwargs)
        self._fitted = (mcmc, idata, model, args, kwargs)

        names = self._post_vars()
        self.post = {v: flatten_posterior(idata, v) for v in names}
        self.divergences = int(mcmc.get_extra_fields()["diverging"].sum())
        rhat = az.rhat(idata, var_names=names)
        self.rhat_max = float(max(np.nanmax(rhat[v].values) for v in names))
        return self

    # ── predict ──────────────────────────────────────────────────────────────
    def predict(self, test_df: pd.DataFrame, n: int, rng: np.random.Generator) -> np.ndarray:
        S = self.post["tau"].shape[0]
        draw = rng.choice(S, size=n, replace=n > S)
        p = {k: v[draw] for k, v in self.post.items()}

        mu = np.empty((n, len(test_df)))
        for corpus, rows in test_df.groupby(CORPUS).indices.items():
            sub = test_df.iloc[rows]
            mu[:, rows] = self._corpus_mu(corpus, sub, p, rng)
        return mu + p["tau"][:, None] * rng.standard_normal(mu.shape)

    def _corpus_mu(self, corpus, sub, p, rng) -> np.ndarray:
        """(n, len(sub)) linear predictor for one corpus."""
        j = self.corp2idx.get(corpus)
        x = self._standardised([corpus])[0] if (j is None and self.meta is not None) else None
        return self.stage.corpus_mu(p, j, sub, rng, x=x, meta_on_slope=self.meta_on_slope)

    def loo_pit(self, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """(LOO-PIT, Pareto k) per training job, in training-row order.

        PIT is computed on y = log(runtime/char); runtime is a monotone
        transform of y per job, so the values equal the runtime-scale PIT.
        Pareto k > 0.7 marks jobs where the PSIS-LOO approximation is unreliable.
        """
        from numpyro.infer import Predictive
        import xarray as xr

        mcmc, idata, model, args, kwargs = self._fitted
        obs = Predictive(model, mcmc.get_samples())(jax.random.PRNGKey(seed), *args, **kwargs)["obs"]
        C, D = idata.posterior.sizes["chain"], idata.posterior.sizes["draw"]
        dim = idata.observed_data["obs"].dims[0]
        idata = idata.copy()
        idata.add_groups(posterior_predictive=xr.Dataset(
            {"obs": (("chain", "draw", dim), np.asarray(obs).reshape(C, D, -1))},
            coords={"chain": idata.posterior.chain, "draw": idata.posterior.draw}))
        pit = az.loo_pit(idata, y="obs")
        k = az.loo(idata, pointwise=True).pareto_k.values
        return np.asarray(pit), np.asarray(k)

    def diagnostics(self) -> dict:
        return {"divergences": self.divergences, "rhat_max": self.rhat_max,
                **{f"mcmc_{k}": v for k, v in self.mcmc_kwargs.items()},
                **{f"prior_{k}": v for k, v in self.model_kwargs.items()}}
