"""Build every paper table and figure from the results CSVs.

    python scripts/paper/make_paper_assets.py

Reads results/{benchmark,hw_share,calibration,intercept_hdi}_{hf,sn}.csv,
results/prior_sensitivity_sn*.csv, data/probe_runs.csv and
results/anchoring/anchoring_{hf,sn}.csv; writes paper/assets/:
  tables  : <name>.csv and <name>.tex (booktabs; \\usepackage{booktabs})
  figures : <name>.pdf
  numbers.md : every number the paper cites, with the file it comes from
  numbers.tex: the same numbers as \num{key} definitions, checked against numbers.md
Nothing here fits a model; rerun the producing scripts first.
"""
from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from curation_energy import paths  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

RES = paths.RESULTS
DATA = paths.DATA
from curation_energy.eval.common import STAGES, PowerModel, experimental_corpora, job_power, load_meta, load_stage_data  # noqa: E402
from curation_energy.eval.lodo import cell_mape  # noqa: E402
OUT = paths.ASSETS

STAGE_LABEL = {"hf": "Heuristic filtering", "sn": "String normalisation"}
GROUPS = [
    ("No metadata", ["bhm", "complete_pooling", "no_pooling", "rf", "gbm", "gp", "mlp"]),
    ("Curated metadata", ["bhm+meta", "bhm+meta_slope", "rf+meta", "gbm+meta", "gp+meta", "mlp+meta"]),
    ("All metadata (exploratory)", ["rf+meta_all", "gbm+meta_all", "gp+meta_all", "mlp+meta_all"]),
]
BASE_LABEL = {"bhm": "BHM", "complete_pooling": "Complete pooling", "no_pooling": "No pooling",
              "rf": "Random forest", "gbm": "Gradient boosting", "gp": "Gaussian process", "mlp": "MLP"}
VARIANT_LABEL = {"": "", "meta": " + meta", "meta_slope": " + meta (int.+slope)", "meta_all": " + all meta"}
EXPLORATORY = {m for m in GROUPS[2][1]}
MODEL_ORDER = [m for _, ms in GROUPS for m in ms]
MODEL_GROUP = {m: g for g, ms in GROUPS for m in ms}

# reference palette (dataviz skill): sequential blue ramp + text/neutral tokens
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
BLUE = "#2a78d6"
TEXT, TEXT_2, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#e4e3df", "#9b9a95"


def label(model: str) -> str:
    base, _, variant = model.partition("+")
    return BASE_LABEL[base] + VARIANT_LABEL[variant] + ("$^\\dagger$" if model in EXPLORATORY else "")


def plain_label(model: str) -> str:
    return label(model).replace("$^\\dagger$", "†")


def short_corpus(c: str) -> str:
    """Data name without the filtering suffix; used in keys and joins, never shown."""
    return c.removesuffix("_str_norm")


# Names the paper shows (Table I); keys and CSVs keep the data names
DISPLAY_CORPUS = {
    "stories": "stories", "code": "code", "scientific": "scientific", "books": "books",
    "natural_history": "natural_history", "gov_documents": "gov_documents", "parliament_eu": "parliament_eu",
    "court_rulings": "court_rulings", "parliament_national": "parliament_national",
}
_DISPLAY_RE = re.compile(r"\b(" + "|".join(sorted(DISPLAY_CORPUS, key=len, reverse=True)) + r")(?:_str_norm)?\b")


# Order of corpora in every table and listing (the paper's order), independent of
# how the names happen to sort
CORPUS_ORDER = ["stories", "code", "scientific", "parliament_eu", "books", "natural_history",
                "court_rulings", "parliament_national", "gov_documents"]


def corpus_rank(c) -> int:
    c = short_corpus(str(c))
    return CORPUS_ORDER.index(c) if c in CORPUS_ORDER else len(CORPUS_ORDER)


def by_corpus(s: pd.Series | pd.Index):
    """sort_values / sort_index key: corpus columns in CORPUS_ORDER, others as is."""
    return s.map(corpus_rank) if s.name in ("corpus", "model_corpus") else s


def display_corpus(c: str) -> str:
    return DISPLAY_CORPUS.get(short_corpus(str(c)), str(c))


def display_text(text: str) -> str:
    """Replace data corpus names inside free text with the paper's names."""
    return _DISPLAY_RE.sub(lambda m: DISPLAY_CORPUS[m.group(1)], text)


# ── numbers registry ─────────────────────────────────────────────────────────

NUMBERS: list[dict] = []
SECTIONS = ["Headline numbers", "In-sample error", "Ranges quoted in the text",
            "Per-corpus zero-shot values (corpora named in the text)", "Provenance checks",
            "Probe runs and anchoring", "Curation campaign", "EAR covariates", "Power model and measurement protocol"]
QUOTED_CORPORA = ["code", "gov_documents", "natural_history", "books", "scientific"]


def cite(key: str, value, desc: str, source: str, fmt: str = "{:.1f}", section: str = SECTIONS[0]):
    text = value if isinstance(value, str) else fmt.format(value)
    if text == "100.0":
        text = "100"
    NUMBERS.append({"key": key, "value": text, "description": display_text(desc), "source": source, "section": section})
    return value


# ── LaTeX ────────────────────────────────────────────────────────────────────

def tex_escape(s: str) -> str:
    if "$" in s:  # already LaTeX (e.g. dagger) — escape only outside math
        head, _, tail = s.partition("$")
        math, _, rest = tail.partition("$")
        return tex_escape(head) + f"${math}$" + tex_escape(rest)
    return s.replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def _plain(s) -> str:
    return str(s).replace("$^\\dagger$", "†").replace("$\\tau$", "τ").replace("\\%", "%")


def write_table(df: pd.DataFrame, name: str, caption: str, notes: str = "",
                group_col: str | None = None, index_label: str = "", float_fmt: str | None = None,
                wide: bool = False, placement: str = "t") -> None:
    """CSV (raw values, plain-text labels) + booktabs LaTeX; a group_col becomes
    \\midrule-separated blocks; wide spans both columns (table*)."""
    env = "table*" if wide else "table"
    caption, notes = display_text(caption), display_text(notes)
    csv = df.rename(index=_plain, columns=_plain)
    csv.index.name = csv.index.name or "row"
    csv.to_csv(OUT / f"{name}.csv")
    show = df.drop(columns=[group_col]) if group_col else df
    cols = [index_label] + [str(c) for c in show.columns]
    lines = [
        "% generated by make_paper_assets.py — do not edit",
        f"\\begin{{{env}}}[{placement}]", "\\centering", "\\small", *(["\\setlength{\\tabcolsep}{4pt}"] if wide else []),
        f"\\caption{{{caption}}}", f"\\label{{tab:{name}}}", *(["\\sbox0{%"] if wide else []),
        f"\\begin{{tabular}}{{l{'r' * show.shape[1]}}}", "\\toprule",
        " & ".join(tex_escape(c) for c in cols) + " \\\\", "\\midrule",
    ]
    prev = None
    groups = df[group_col].tolist() if group_col else [None] * len(show)
    for (idx, row), g in zip(show.iterrows(), groups):
        if group_col:
            if g != prev:
                if prev is not None:
                    lines.append("\\midrule")
                lines.append(f"\\multicolumn{{{len(cols)}}}{{l}}{{\\textit{{{tex_escape(g)}}}}} \\\\")
                prev = g
        cells = [tex_escape(display_text(str(idx)))] + [tex_escape(_fmt(v, float_fmt)) for v in row]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if wide:  # shrink to the text width only if the table would overflow it
        lines += ["}%", "\\ifdim\\wd0>\\textwidth\\resizebox{\\textwidth}{!}{\\usebox0}\\else\\usebox0\\fi"]
    if notes:
        lines.append(f"\\par\\smallskip\\footnotesize {tex_escape(notes)}")
    lines.append(f"\\end{{{env}}}")
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


def _fmt(v, float_fmt: str | None = None) -> str:
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if isinstance(v, (int, np.integer)):
        return str(v)
    if float_fmt:
        return float_fmt.format(v)
    text = f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}"
    return "100" if text == "100.0" else text


# ── loading ──────────────────────────────────────────────────────────────────

def load_benchmark(stage: str) -> pd.DataFrame:
    b = pd.read_csv(RES / f"benchmark_{stage}.csv")
    b = b[b["condition"] == "zero_shot"].copy()
    b["corpus"] = b["corpus"].map(short_corpus)
    return b


def ordered_models(models) -> list[str]:
    present = set(models)
    return [m for m in MODEL_ORDER if m in present]


# ── tables ───────────────────────────────────────────────────────────────────

def table_zero_shot(bench: dict[str, pd.DataFrame]) -> None:
    rows = {}
    for st, b in bench.items():
        src = f"results/benchmark_{st}.csv"
        for m, g in b.groupby("model"):
            r = rows.setdefault(m, {"group": MODEL_GROUP[m]})
            ok = g["rt_mape"].notna()
            r[f"{st} RT MAPE median"] = g["rt_mape"].median() if ok.any() else np.nan
            r[f"{st} E MAPE median"] = g["e_mape"].median() if ok.any() else np.nan
            r[f"{st} RT MAPE mean"] = g["rt_mape"].mean() if ok.any() else np.nan
            r[f"{st} corpus cov."] = f"{int(g['corpus_cov94'].sum())}/{int(ok.sum())}" if ok.any() else "--"
            if ok.any():
                for metric in ("rt_mape", "e_mape"):
                    cite(f"zs.{st}.{m}.{metric}_median", g[metric].median(),
                         f"{STAGE_LABEL[st]}, zero-shot, {plain_label(m)}: median {metric} over corpora (%)",
                         f"{src} (condition=zero_shot, model={m}, median of {metric})")
    df = pd.DataFrame.from_dict(rows, orient="index").loc[ordered_models(rows)]
    df.index = [label(m) for m in df.index]
    write_table(df, "zero_shot_benchmark",
                "Zero-shot (leave-one-corpus-out) prediction error. MAPE of the per-job median prediction "
                "against measured means per configuration cell, summarised over held-out corpora; corpus "
                "cov. counts folds whose corpus-level mean log runtime per character lies in the 94\\% "
                "interval.",
                notes=f"$^\\dagger$ exploratory: all {n_meta_all_features()} available corpus features learned from "
                      f"{min(len(b['corpus'].unique()) for b in bench.values()) - 1}–"
                      f"{max(len(b['corpus'].unique()) for b in bench.values()) - 1} training corpora. "
                      "No pooling cannot predict an unseen corpus.",
                group_col="group")


def table_per_corpus(bench: dict[str, pd.DataFrame]) -> None:
    for st, b in bench.items():
        for metric, name in (("rt_mape", "runtime"), ("e_mape", "energy")):
            wide = b.pivot(index="model", columns="corpus", values=metric)
            wide = wide[sorted(wide.columns, key=corpus_rank)]
            wide = wide.loc[[m for m in ordered_models(wide.index) if wide.loc[m].notna().any()]]
            csv = wide.copy()
            csv.insert(0, "group", [MODEL_GROUP[m] for m in csv.index])
            csv.index = [plain_label(m) for m in csv.index]
            csv.index.name = "model"
            csv.to_csv(OUT / f"per_corpus_{st}_{name}.csv")
            write_per_corpus_tex(wide, f"per_corpus_{st}_{name}",
                                 f"{STAGE_LABEL[st]}: zero-shot {name} MAPE (\\%) per held-out corpus.")


SHORT_MODEL = {"bhm": "BHM", "complete_pooling": "CP", "rf": "RF", "gbm": "GBM", "gp": "GP", "mlp": "MLP",
               "bhm+meta_slope": "BHM$^s$"}
SHORT_KEY = ["CP: complete pooling", "GBM: gradient boosting", "GP: Gaussian process"]


def write_per_corpus_tex(wide: pd.DataFrame, name: str, caption: str) -> None:
    """Column-width table: corpora as rows, models as columns, one block per
    metadata group (each block with its own model header)."""
    blocks = [(g, [m for m in ms if m in wide.index]) for g, ms in GROUPS]
    blocks = [(g, ms) for g, ms in blocks if ms]
    ncol = max(len(ms) for _, ms in blocks)
    short = {m: SHORT_MODEL.get(m, SHORT_MODEL.get(m.partition("+")[0])) for _, ms in blocks for m in ms}
    key = "; ".join(SHORT_KEY + (["BHM$^s$: features on intercept and slope"]
                                 if "bhm+meta_slope" in wide.index else [])) + "."
    lines = ["% generated by make_paper_assets.py — do not edit",
             "\\begin{table}[!ht]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{3pt}",
             f"\\caption{{{caption} {tex_escape(key)}}}", f"\\label{{tab:{name}}}", "\\sbox0{%",
             f"\\begin{{tabular}}{{l{'r' * ncol}}}", "\\toprule"]
    for i, (g, ms) in enumerate(blocks):
        if i:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{{ncol + 1}}}{{l}}{{\\textit{{{tex_escape(g)}}}}} \\\\")
        lines.append(" & ".join(["Corpus"] + [tex_escape(short[m]) for m in ms] + [""] * (ncol - len(ms)))
                     + " \\\\")
        lines.append(f"\\cmidrule(l){{2-{len(ms) + 1}}}")
        for corpus in wide.columns:
            cells = [tex_escape(display_corpus(corpus))] + [_fmt(wide.at[m, corpus]) for m in ms] + [""] * (ncol - len(ms))
            lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "}%",
              "\\ifdim\\wd0>\\columnwidth\\resizebox{\\columnwidth}{!}{\\usebox0}\\else\\usebox0\\fi",
              "\\end{table}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


def load_hw_share(st: str) -> pd.DataFrame:
    """results/hw_share_{st}.csv (%), with the anchored regimes taken from the
    every-configuration 1.6% probe arm of the anchoring run (BHM)."""
    hw = pd.read_csv(RES / f"hw_share_{st}.csv", index_col="corpus") * 100
    a = pd.read_csv(RES / f"anchoring/anchoring_{st}.csv")
    a = a[(a["variant"] == "allcfg_0.016") & (a["model"] == "bhm")]
    corpora = hw.index.drop(["median", "pooled"])
    for cond in ("anchored", "anchored_probe_power"):
        col = (a[a["condition"] == cond].set_index("corpus")["hw_share"] * 100).reindex(corpora)
        hw[cond] = pd.concat([col, pd.Series({"median": col.median(), "pooled": np.nan})])
    return hw[["in_sample", "zero_shot", "anchored", "anchored_probe_power", "thesis_style"]]


def table_hw_share() -> None:
    for st in ("hf", "sn"):
        src = f"results/hw_share_{st}.csv"
        hw = load_hw_share(st)
        hw.index = [short_corpus(c) for c in hw.index]
        for regime in hw.columns:
            for row in ("median", "pooled"):
                v = hw.at[row, regime]
                if pd.notna(v):
                    # a share that rounds to 0.0 is reported as <0.1, not as zero
                    cite(f"hw.{st}.{regime}.{row}", "<0.1" if v < 0.05 else v,
                         f"{STAGE_LABEL[st]}: hardware share of energy variance, "
                         f"{regime}, {row} (%)", f"{src} (row={row}, column={regime}); anchored columns from "
                         f"results/anchoring/anchoring_{st}.csv (variant=allcfg_0.016)")
        hw.columns = ["In-sample (with $\\tau$)", "Zero-shot", "Anchored", "Anchored, probe power",
                      "Without $\\tau$"]
        write_table(hw, f"hw_share_{st}",
                    f"{STAGE_LABEL[st]}: hardware (power) share of BHM energy variance, \\%, by regime.",
                    notes="Job-level, summed over a corpus's jobs. Anchored: every-configuration 1.6% probe; "
                          "probe power replaces the pooled power model with the probe's EAR power and the "
                          "within-corpus spread. Without $\\tau$ omits observation noise and is shown only for "
                          "comparison with the original analysis. Pooled sums variances over all jobs (in-sample only).")


def load_calibration(st: str) -> pd.DataFrame:
    """results/calibration_{st}.csv with the BHM's PSIS LOO-PIT replaced by the
    exact leave-one-job-out refit (results/loo_exact_{st}.csv) wherever Pareto
    k > 0.7; the PSIS values stay in pit_loo_psis."""
    c = pd.read_csv(RES / f"calibration_{st}.csv")
    c["pit_loo_psis"] = c["pit_loo"]
    bhm = c.index[c["model"] == "bhm"]
    flagged = set(np.flatnonzero(c.loc[bhm, "pareto_k"].to_numpy() > 0.7))
    if flagged:
        ex = pd.read_csv(RES / f"loo_exact_{st}.csv").query("role == 'flagged'")
        assert set(ex["row"]) == flagged, f"{st}: exact refits {sorted(ex['row'])}, flagged {sorted(flagged)}"
        c.loc[bhm[ex["row"].to_numpy()], "pit_loo"] = ex["pit_exact"].to_numpy()
    return c


def table_calibration() -> pd.DataFrame:
    frames, pit_rows = [], []
    for st in ("hf", "sn"):
        c = load_calibration(st)
        g = c.groupby("model").agg(cov=("in_hdi94", "mean"), n=("pit", "size"))
        for m, r in g.iterrows():
            cite(f"cal.{st}.{m}.cov94", 100 * r["cov"], f"{STAGE_LABEL[st]}, in-sample, {plain_label(m)}: "
                 f"share of jobs in 94% interval (%)", f"results/calibration_{st}.csv (model={m}, mean of in_hdi94)")
        cite(f"cal.{st}.n_jobs", int(g["n"].iloc[0]), f"{STAGE_LABEL[st]}: jobs in calibration",
             f"results/calibration_{st}.csv", fmt="{:d}")
        src = f"results/calibration_{st}.csv"
        variants = ([(m, "pit", "in-sample PIT") for m in g.index]
                    + [("bhm", "pit_loo", "LOO-PIT (PSIS; exact refit where Pareto k > 0.7)")]
                    + [("bhm", "pit_loo_psis", "LOO-PIT, PSIS for every job (before exact refits)")])
        pit_stats = {}
        for m, col, what in variants:
            x = c.loc[c["model"] == m, col].dropna()
            if x.empty:
                continue
            tag = {"pit": "ins", "pit_loo": "loo", "pit_loo_psis": "loo_psis"}[col]
            for stat, v, d in (("lt03", 100 * (x < 0.03).mean(), "share of jobs with PIT < 0.03 (%)"),
                               ("lt10", 100 * (x < 0.1).mean(), "share of jobs with PIT < 0.1 (%)"),
                               ("gt97", 100 * (x > 0.97).mean(), "share of jobs with PIT > 0.97 (%)"),
                               ("mean", x.mean(), "mean PIT (0.5 = unbiased)")):
                pit_stats[(m, tag, stat)] = v
                cite(f"pit.{st}.{m}.{tag}.{stat}", v, f"{STAGE_LABEL[st]}, {plain_label(m)}, {what}: {d}",
                     f"{src} (model={m}, column={col})", fmt="{:.2f}" if stat == "mean" else "{:.1f}")
        for group, ms in (("ml", ["rf", "gbm", "gp", "mlp"]), ("gpmlp", ["gp", "mlp"])):
            for stat in ("lt03", "lt10", "gt97", "mean"):
                v = [pit_stats[(m, "ins", stat)] for m in ms]
                for end, x in (("lo", min(v)), ("hi", max(v))):
                    cite(f"range.pit.{st}.{group}.ins.{stat}.{end}", x,
                         f"{STAGE_LABEL[st]}, in-sample PIT, {stat}: {'min' if end == 'lo' else 'max'} over "
                         f"{', '.join(plain_label(m) for m in ms)}", f"{src} (column=pit)",
                         fmt="{:.2f}" if stat == "mean" else "{:.1f}", section=SECTIONS[2])
        for end, x in (("lo", 100 * g["cov"].min()), ("hi", 100 * g["cov"].max())):
            cite(f"range.cal.{st}.all.cov94.{end}", x,
                 f"{STAGE_LABEL[st]}, in-sample: {'min' if end == 'lo' else 'max'} over all models of the share of "
                 f"jobs in the 94% interval (%)", f"{src} (mean of in_hdi94 per model)", section=SECTIONS[2])
        for m in g.index:
            cm = c[c["model"] == m].groupby("corpus")["pit"].mean()
            for end, x in (("min", cm.min()), ("max", cm.max())):
                cite(f"pit.{st}.{m}.ins.corpus_mean.{end}", x,
                     f"{STAGE_LABEL[st]}, {plain_label(m)}, in-sample PIT: {end} over corpora of the per-corpus "
                     f"mean PIT ({short_corpus(cm.idxmin() if end == 'min' else cm.idxmax())})",
                     f"{src} (model={m}, mean of pit per corpus)", fmt="{:.2f}")
        k = c.loc[c["model"] == "bhm", "pareto_k"].dropna()
        if not k.empty:
            cite(f"pit.{st}.bhm.loo.pareto_k_gt07", int((k > 0.7).sum()),
                 f"{STAGE_LABEL[st]}, BHM LOO-PIT: jobs with Pareto k > 0.7 (PSIS-LOO unreliable), "
                 f"out of {len(k)}", f"{src} (model=bhm, column=pareto_k)", fmt="{:d}")
            cite(f"pit.{st}.bhm.loo.pareto_k_max", k.max(), f"{STAGE_LABEL[st]}, BHM LOO-PIT: max Pareto k",
                 f"{src} (model=bhm, column=pareto_k)", fmt="{:.2f}")
        ex = pd.read_csv(RES / f"loo_exact_{st}.csv")
        for _, r in ex.iterrows():
            cite(f"prov.loo_exact.{st}.row{int(r['row'])}", f"{r['pit_psis']:.3f} → {r['pit_exact']:.3f}",
                 f"{STAGE_LABEL[st]}, BHM LOO-PIT of job {int(r['row'])} ({short_corpus(r['corpus'])}, {r['role']}, "
                 f"Pareto k {r['pareto_k']:.2f}): PSIS → exact leave-one-job-out refit",
                 f"results/loo_exact_{st}.csv", section=SECTIONS[4])
        frames.append((100 * g["cov"]).rename(f"{st} 94\\% cov."))
        for m, tag in [("bhm", "loo")] + [(m, "ins") for m in ordered_models(g.index)]:
            pit_rows.append({"stage": STAGE_LABEL[st],
                             "model": label(m) + (" (LOO)" if tag == "loo" else " (in-sample)" if m == "bhm" else ""),
                             "cov": f"{100 * g.at[m, 'cov']:.1f}".replace("100.0", "100") if tag == "ins" else "--",
                             **{s_: f"{pit_stats[(m, tag, s_)]:.1f}" for s_ in ("lt03", "lt10", "gt97")},
                             "mean": f"{pit_stats[(m, tag, 'mean')]:.2f}"})
    pit = pd.DataFrame(pit_rows).set_index("model").rename(columns={
        "cov": "94%", "lt03": "$<$.03", "lt10": "$<$.1", "gt97": "$>$.97", "mean": "Mean"})
    write_table(pit, "calibration_pit",
                "Runtime calibration per stage and model: share of jobs (\\%) in the 94\\% predictive interval, "
                "with PIT below 0.03, below 0.1 and above 0.97, and the mean PIT; a calibrated model gives "
                "94, 3, 10, 3 and 0.50. BHM (LOO): leave-one-job-out PIT; all other rows in-sample.",
                group_col="stage", placement="h!")
    df = pd.concat(frames, axis=1).loc[ordered_models(frames[0].index)]
    df.index = [label(m) for m in df.index]
    write_table(df, "calibration_in_sample",
                "In-sample calibration: share of jobs (\\%) whose measured runtime lies in the 94\\% "
                "predictive interval (nominal 94).",
                notes="BHM: refit with the uniform sampler setting. Baselines refit on all jobs.")
    return df


def table_convergence(bench: dict[str, pd.DataFrame]) -> None:
    rows = []
    for st, b in bench.items():
        bhm = b[b["model"].str.startswith("bhm")]
        for _, r in bhm.iterrows():
            rows.append({"stage": st, "model": r["model"], "corpus": r["corpus"],
                         "divergences": int(r["divergences"]), "R-hat max": round(r["rhat_max"], 4)})
        settings = {k.removeprefix("mcmc_").removeprefix("prior_"): bhm[k].dropna().iloc[0]
                    for k in bhm.columns if k.startswith(("mcmc_", "prior_")) and bhm[k].notna().any()}
        settings = {k: (int(v) if isinstance(v, float) and v.is_integer() else v) for k, v in settings.items()}
        cite(f"conv.{st}.divergences_total", int(bhm["divergences"].sum()),
             f"{STAGE_LABEL[st]}: total divergent transitions over all BHM zero-shot fits",
             f"results/benchmark_{st}.csv (model=bhm*, sum of divergences)", fmt="{:d}")
        cite(f"conv.{st}.rhat_max", bhm["rhat_max"].max(), f"{STAGE_LABEL[st]}: max R-hat over all BHM fits",
             f"results/benchmark_{st}.csv (model=bhm*, max of rhat_max)", fmt="{:.4f}")
        cite(f"conv.{st}.sampler", ", ".join(f"{k}={v}" for k, v in settings.items()),
             f"{STAGE_LABEL[st]}: NUTS settings used for every fold", f"results/benchmark_{st}.csv (mcmc_* columns)")
    df = pd.DataFrame(rows).set_index("corpus")
    df["model"] = df["model"].map(plain_label)
    df["stage"] = df["stage"].map(STAGE_LABEL)
    write_table(df, "convergence", "NUTS diagnostics for every zero-shot BHM fit.",
                notes="Same sampler settings for every fold (see numbers.md, conv.*.sampler).",
                group_col="stage")


def table_corpus_coverage(bench: dict[str, pd.DataFrame]) -> None:
    allb = pd.concat(bench.values()).dropna(subset=["corpus_cov94"])
    g = allb.groupby("model")["corpus_cov94"].agg(["sum", "count"])
    g = g.loc[ordered_models(g.index)]
    for m, r in g.iterrows():
        cite(f"zs.pooled.{m}.corpus_cov94", int(r["sum"]),
             f"Both stages, zero-shot, {plain_label(m)}: folds with corpus-level mean in 94% interval",
             "results/benchmark_{hf,sn}.csv (sum of corpus_cov94)", fmt="{:d}")
        cite(f"zs.pooled.{m}.corpus_folds", int(r["count"]),
             f"Both stages, zero-shot, {plain_label(m)}: folds scored for corpus-level coverage",
             "results/benchmark_{hf,sn}.csv (count of corpus_cov94)", fmt="{:d}")
    df = pd.DataFrame({"covered": g["sum"].astype(int), "folds": g["count"].astype(int)})
    df.index = [label(m) for m in df.index]
    write_table(df, "corpus_coverage_pooled",
                "Zero-shot corpus-level coverage pooled over both stages: folds whose held-out corpus's mean "
                "log runtime per character lies in the 94\\% predictive interval.",
                notes="One event per fold; cannot rank models.")


def table_prior_sensitivity() -> None:
    path = RES / "prior_sensitivity_sn.csv"
    if not path.exists():
        return
    ps = pd.read_csv(path, index_col="param")
    cite("prior.sn.max_abs_diff", ps["diff"].abs().max(),
         "String normalisation: max |posterior mean change| over parameters, gamma0 prior N(-14,2) vs N(-16,2) "
         "(log units)", "results/prior_sensitivity_sn.csv (max |diff|)", fmt="{:.4f}")
    cite("prior.sn.max_abs_diff_sd", ps["diff_in_sd"].abs().max(),
         "String normalisation: same, in posterior sd units", "results/prior_sensitivity_sn.csv (max |diff_in_sd|)",
         fmt="{:.3f}")
    df = ps[["mean_prod", "mean_alt", "diff", "diff_in_sd"]].rename(columns={
        "mean_prod": "Mean, N(-16,2)", "mean_alt": "Mean, N(-14,2)", "diff": "Change", "diff_in_sd": "Change / sd"})
    write_table(df, "prior_sensitivity",
                "String normalisation: posterior means under the production gamma0 prior and an alternative.",
                float_fmt="{:.3f}")

    lodo = RES / "prior_sensitivity_sn_lodo.csv"
    if lodo.exists():
        alt = pd.read_csv(lodo).set_index("corpus")["rt_mape"]
        base = load_benchmark("sn").query("model == 'bhm'").set_index("corpus")["rt_mape"]
        cmp_ = pd.DataFrame({"N(-16,2)": base, "N(-14,2)": alt.rename(index=short_corpus)})
        cmp_["Change"] = cmp_.iloc[:, 1] - cmp_.iloc[:, 0]
        cite("prior.sn.zs_rt_mape_median_alt", cmp_["N(-14,2)"].median(),
             "String normalisation, zero-shot BHM median runtime MAPE under gamma0 ~ N(-14,2) (%)",
             "results/prior_sensitivity_sn_lodo.csv (median rt_mape)")
        cite("prior.sn.zs_rt_mape_max_change", cmp_["Change"].abs().max(),
             "String normalisation, zero-shot BHM: max per-corpus |change| in runtime MAPE between priors (pp)",
             "results/prior_sensitivity_sn_lodo.csv vs results/benchmark_sn.csv")
        write_table(cmp_, "prior_sensitivity_zero_shot",
                    "String normalisation: zero-shot BHM runtime MAPE (\\%) per corpus under both gamma0 priors.")


def table_insample_mape() -> None:
    """In-sample MAPE, cell-level (benchmark definition) and job-level."""
    cols = {"rt_mape": "RT cell", "e_mape": "E cell", "rt_mape_job": "RT job", "e_mape_job": "E job"}
    frames = []
    for st in ("hf", "sn"):
        src = f"results/insample_mape_{st}.csv"
        d = pd.read_csv(RES / src.removeprefix("results/")).set_index("model")
        for m, r in d.iterrows():
            for c, lab in cols.items():
                cite(f"ins.{st}.{m}.{c}", r[c], f"{STAGE_LABEL[st]}, in-sample, {plain_label(m)}: "
                     f"{'runtime' if c.startswith('rt') else 'energy'} MAPE, "
                     f"{'job-level (each job vs its own prediction)' if c.endswith('job') else 'cell-level (cell means, benchmark definition)'} (%)",
                     f"{src} (model={m}, column={c})", section=SECTIONS[1])
        frames.append(d[list(cols)].rename(columns={c: f"{st} {lab}" for c, lab in cols.items()}))
    df = pd.concat(frames, axis=1).loc[ordered_models(frames[0].index)]
    df.index = [label(m) for m in df.index]
    write_table(df, "insample_mape",
                "In-sample error (\\%): every model fit on all jobs. Cell-level compares the per-job median "
                "prediction with the measured mean per configuration cell (the benchmark definition); job-level "
                "compares each job with its own prediction and so includes job-to-job runtime noise and power "
                "variation.", float_fmt="{:.3g}")


def cite_intercepts() -> None:
    """Overlap of the corpus intercepts' 94% HDIs (results/intercept_hdi_{stage}.csv)."""
    for st in ("hf", "sn"):
        src = f"results/intercept_hdi_{st}.csv"
        h = pd.read_csv(RES / src.removeprefix("results/"))
        for setting, g in h[h["param"] == "alpha_c"].groupby("setting"):
            g = g.sort_values("hdi94_lower")
            lo, hi = g["hdi94_lower"].to_numpy(), g["hdi94_upper"].to_numpy()
            overlaps = sum(lo[j] <= hi[i] for i in range(len(g)) for j in range(i + 1, len(g)))
            suffix = "" if setting == "uniform" else f"_{setting}"
            what = "uniform-setting refit" if setting == "uniform" else f"{setting} fit"
            cite(f"fit.{st}.alpha_c.hdi94_overlaps{suffix}", int(overlaps),
                 f"{STAGE_LABEL[st]}, BHM on all jobs ({what}): pairs of corpus intercepts whose 94% HDIs "
                 f"overlap, out of {len(g) * (len(g) - 1) // 2} (0 = all non-overlapping)",
                 f"{src} (setting={setting})", fmt="{:d}")
            cite(f"fit.{st}.alpha_c.hdi94_min_gap{suffix}", (lo[1:] - hi[:-1]).min(),
                 f"{STAGE_LABEL[st]}, BHM on all jobs ({what}): smallest gap between adjacent corpus-intercept "
                 "94% HDIs (log units; negative = overlap)", f"{src} (setting={setting})", fmt="{:.3f}")
            pairs = [(g["corpus"].iat[i], g["corpus"].iat[j]) for i in range(len(g)) for j in range(i + 1, len(g))
                     if lo[j] <= hi[i]]
            b = h[(h["param"] == "beta_c") & (h["setting"] == setting)].set_index("corpus")
            if b.empty:
                continue
            ratio = b["mean"].abs().max() / b["mean"].abs().min()
            for end, x in (("min", b["mean"].min()), ("max", b["mean"].max())):
                cite(f"fit.{st}.beta_c.{end}{suffix}", x,
                     f"{STAGE_LABEL[st]}, BHM on all jobs ({what}): {end} over corpora of the posterior mean slope "
                     f"({short_corpus(b['mean'].idxmin() if end == 'min' else b['mean'].idxmax())})",
                     f"{src} (setting={setting}, param=beta_c)", fmt="{:.2f}")
            cite(f"fit.{st}.beta_c.abs_ratio{suffix}", ratio,
                 f"{STAGE_LABEL[st]}, BHM on all jobs ({what}): largest / smallest |posterior mean| of the "
                 "corpus slopes (threshold sensitivity)", f"{src} (setting={setting}, param=beta_c)")
            if pairs:
                gaps = [max(b.at[c1, "hdi94_lower"], b.at[c2, "hdi94_lower"])
                        - min(b.at[c1, "hdi94_upper"], b.at[c2, "hdi94_upper"]) for c1, c2 in pairs]
                cite(f"fit.{st}.beta_c.hdi94_gap_alpha_overlap{suffix}", min(gaps),
                     f"{STAGE_LABEL[st]}, BHM on all jobs ({what}): gap between the slope 94% HDIs of the corpus "
                     f"pair(s) whose intercept HDIs overlap ({'; '.join(f'{short_corpus(a)}/{short_corpus(c)}' for a, c in pairs)}; "
                     "positive = disjoint)", f"{src} (setting={setting}, param=beta_c)", fmt="{:.2f}")


def cite_quoted(bench: dict[str, pd.DataFrame]) -> None:
    """Ranges and per-corpus values that the text quotes directly."""
    sec = SECTIONS[2]
    plain = ["bhm", "complete_pooling", "rf", "gbm", "gp", "mlp"]
    for st, b in bench.items():
        med = b[b["model"].isin(plain)].groupby("model")["rt_mape"].median()
        cite(f"range.{st}.no_meta.rt_mape_median", f"{med.min():.1f}–{med.max():.1f}",
             f"{STAGE_LABEL[st]}, zero-shot: range of median runtime MAPE over models without metadata "
             f"({', '.join(plain_label(m) for m in plain)}) (%)",
             f"results/benchmark_{st}.csv (models without metadata, median of rt_mape)", section=sec)
    sn = bench["sn"]
    trees = ["rf+meta", "rf+meta_all", "gbm+meta_all"]
    med = sn[sn["model"].isin(trees)].groupby("model")["rt_mape"].median()
    cite("range.sn.trees_with_features.rt_mape_median", f"{med.min():.1f}–{med.max():.1f}",
         "String normalisation, zero-shot: range of median runtime MAPE for tree models with features "
         f"({', '.join(plain_label(m) for m in trees)}; Gradient boosting + meta is "
         f"{sn.loc[sn.model == 'gbm+meta', 'rt_mape'].median():.1f} and not in this range) (%)",
         "results/benchmark_sn.csv (median of rt_mape)", section=sec)
    hf = bench["hf"]
    gh = hf[(hf["corpus"] == "code") & hf["model"].isin(plain)]["rt_mape"]
    cite("range.hf.code.no_meta.rt_mape", f"{gh.min():.0f}–{gh.max():.0f}",
         "Filtering, zero-shot, code: runtime MAPE range over models without metadata (%)",
         "results/benchmark_hf.csv (corpus=code_str_norm)", section=sec)
    for st in ("hf", "sn"):
        hw = pd.read_csv(RES / f"hw_share_{st}.csv", index_col="corpus").drop(index=["median", "pooled"]) * 100
        spread = hw["in_sample"].max() - hw["in_sample"].min()
        cite(f"range.{st}.hw_in_sample.spread", spread, f"{STAGE_LABEL[st]}: spread (max − min) of in-sample "
             "hardware share across corpora (percentage points)", f"results/hw_share_{st}.csv (column in_sample)",
             fmt="{:.2f}", section=sec)

    sec = SECTIONS[3]
    for st, b in bench.items():
        for corpus in QUOTED_CORPORA:
            g = b[b["corpus"] == corpus]
            for m in ordered_models(g["model"].unique()):
                r = g[g["model"] == m].iloc[0]
                if pd.isna(r["rt_mape"]):
                    continue
                for metric, what in (("rt_mape", "runtime"), ("e_mape", "energy")):
                    cite(f"zs.{st}.{corpus}.{m}.{metric}", _fmt(float(r[metric])),
                         f"{STAGE_LABEL[st]}, zero-shot, {corpus}, {plain_label(m)}: {what} MAPE (%)",
                         f"results/benchmark_{st}.csv (corpus={corpus}{'_str_norm' if st == 'hf' else ''}, "
                         f"model={m}, column={metric})", section=sec)

    sec = SECTIONS[4]
    nc = pd.read_csv(RES / "benchmark_sn_noncentered.csv")
    r = nc[(nc["model"] == "bhm") & (nc["corpus"] == "code")].iloc[0]
    cite("prov.sn.code.production_setting", f"{r['rt_mape']:.1f} (R-hat {r['rhat_max']:.3f})",
         "String normalisation, zero-shot, code, BHM under the production sampler setting (non-centred, "
         "target_accept 0.95): runtime MAPE (%) and R-hat — the unconverged fold behind the earlier 21.4% median",
         "results/benchmark_sn_noncentered.csv (model=bhm, corpus=code)", section=sec)
    i0 = pd.read_csv(RES / "index0_check.csv")
    for held in i0["held_out"].unique():
        r = i0[(i0["held_out"] == held) & (i0["index"] == 0)].iloc[0]
        cite(f"prov.index0.{short_corpus(held)}", f"{r['rt_mape']:.1f} (originally {r['thesis_rt_mape']:.0f})",
             f"Filtering, zero-shot, {short_corpus(held)} scored with corpus index 0 (stories) parameters: "
             "runtime MAPE (%) — test of the suspected unseen-corpus → index 0 bug",
             f"results/index0_check.csv (held_out={held}, index=0)", section=sec)
    prod = pd.read_csv(RES / "production_vs_refit.csv")
    for _, r in prod[prod["flag"] == "<<"].iterrows():
        cite(f"prov.flag.{r['stage']}.{r['item'].replace(' ', '.')}", f"{float(r['production']):.1f} → {float(r['refit']):.1f}",
             f"{STAGE_LABEL[r['stage']]}: {r['block']}, {r['item']} — production setting → uniform refit "
             "(change > 3 points)", "results/production_vs_refit.csv", section=sec)


# ── probe runs and anchoring ─────────────────────────────────────────────────

PROBE_STAGE = {"hf": "heuristic_filtering", "sn": "string_normalization"}
PROBE_CENTRAL = {name: st.central_probe_config for name, st in STAGES.items()}
ANCHOR_VARIANT = {"size_0.001": "p001", "size_0.004": "p004", "size_0.016": "p016",
                  "size_0.064": "p064", "allcfg_0.016": "all"}
ML_MODELS = ["rf", "gbm", "gp", "mlp"]
PROBE_SIZES = [0.001, 0.004, 0.016, 0.064]


def load_probe_runs() -> pd.DataFrame:
    p = pd.read_csv(DATA / "probe_runs.csv")
    assert (p["status"] == "ok").all(), "probe_runs.csv has runs that are not ok"
    assert p["chars_match_manifest"].all(), "probe reader chars differ from the manifest"
    return p


def naive_scale_up(p: pd.DataFrame, st: str, variant: str) -> pd.DataFrame:
    """Per held-out corpus: MAPE of scaling the probe's measured runtime and energy
    per character to every full-scale job (the job's configuration, or the central
    one if it was not probed), scored as in the benchmark (cell_mape). e_power_mape
    combines the scaled runtime with the calibrated power model fitted on the other
    corpora's full-scale jobs, as the benchmark models do."""
    stage = STAGES[st]
    df = load_stage_data(stage, str(paths.DATA / stage.data_csv), str(paths.DATA / stage.energy_csv))
    cfg_col = "config" if st == "hf" else "normalization_form"
    rows = p[(p["stage"] == PROBE_STAGE[st]) & (p["probe_frac"] == float(variant.split("_")[1]))]
    if variant.startswith("size"):
        rows = rows[rows["config"] == PROBE_CENTRAL[st]]
    out = []
    for corpus, g in sorted(rows.groupby("model_corpus"), key=lambda kv: corpus_rank(kv[0])):
        t = df[df["corpus"] == corpus].reset_index(drop=True)
        chars, cells = t["total_chars"].to_numpy(float), t[stage.cell_col].to_numpy()
        has_e = t["energy_kj_measured"].notna().to_numpy()

        def scaled(per_char: dict) -> np.ndarray:
            return np.array([per_char.get(k, per_char[PROBE_CENTRAL[st]]) for k in t[cfg_col]]) * chars

        rt = scaled(dict(zip(g["config"], g["runtime_s"] / g["total_chars"])))
        e = scaled(dict(zip(g["config"], g["energy_kj_measured"] / g["total_chars"])))
        P = PowerModel(stage).fit(df[df["corpus"] != corpus]).sample(t, 4000, np.random.default_rng(0))
        e_power = np.median(P * rt[None, :], axis=0) / 1000   # W x s -> kJ
        e_meas = t["energy_kj_measured"].to_numpy(float)[has_e]
        out.append({"corpus": short_corpus(corpus),
                    "rt_mape": cell_mape(rt, t["runtime_s"].to_numpy(float), cells),
                    "e_mape": cell_mape(e[has_e], e_meas, cells[has_e]),
                    "e_power_mape": cell_mape(e_power[has_e], e_meas, cells[has_e])})
    return pd.DataFrame(out).set_index("corpus")


def cite_probes(p: pd.DataFrame) -> None:
    """Probe design and the probe runs themselves (data/probe_runs.csv)."""
    sec, src = SECTIONS[5], "data/probe_runs.csv"
    cite("probe.n_runs", len(p), "Probe runs, all status ok with reader characters equal to the probe manifest",
         src, fmt="{:d}", section=sec)
    p = p.assign(task_s=p["runtime_s"] / p["n_tasks"],
                 # EAR-accounted time per task: energy over mean power, per EAR row
                 ear_task_s=p["energy_kj_measured"] * 1000 / p["ear_p_mean_w"] / p["n_ear_rows"])
    dev, probe_table, absent_notes = [], [], []
    for st in ("hf", "sn"):
        g = p[p["stage"] == PROBE_STAGE[st]]
        what = STAGE_LABEL[st]
        n_cfg = int(g[g["probe_frac"] == 0.016].groupby("corpus").size().max())
        cite(f"probe.{st}.n_runs", len(g), f"{what}: probe runs", src, fmt="{:d}", section=sec)
        cite(f"probe.{st}.all.cost_pct", 100 * 0.016 * n_cfg,
             f"{what}: characters of the every-configuration probe ({n_cfg} runs at 1.6%), "
             "% of one full-scale run", src, section=sec)
        cite(f"probe.{st}.ear_overhead_s", (g["ear_task_s"] - g["task_s"]).median(),
             f"{what}: median EAR-accounted time per task minus pipeline runtime per task, all probe runs (s)",
             f"{src} (energy_kj_measured, ear_p_mean_w, n_ear_rows, runtime_s)", section=sec)

        full = pd.read_csv(DATA / STAGES[st].data_csv)
        cfg_col = "config" if st == "hf" else "normalization_form"
        full_rate = full.groupby(["corpus", cfg_col])["log_rt_per_char"].mean()
        c = g[g["config"] == PROBE_CENTRAL[st]]
        # realised share of the corpus in its 1.6% probe (whole documents only, so not exactly 1.6);
        # two decimals: at one every value rounds to 1.6
        full_chars = full.groupby("corpus")["total_chars"].max()
        for _, r in c[c["probe_frac"] == 0.016].sort_values("corpus", key=by_corpus).iterrows():
            assert r["full_corpus_chars"] == full_chars[r["model_corpus"]], \
                f"{st} {r['corpus']}: probe full_corpus_chars differs from the full-scale corpus"
            pct = 100 * r["total_chars"] / r["full_corpus_chars"]
            assert 1.4 <= pct <= 1.8, f"{st} {r['corpus']}: 1.6% probe holds {pct:.2f}% of the corpus"
            cite(f"probe.{st}.p016.{r['corpus']}.char_pct", pct,
                 f"{what}, {r['corpus']}: characters in the 1.6% central-config probe, % of the full-scale corpus",
                 f"{src} (probe_frac=0.016, config={PROBE_CENTRAL[st]}, total_chars) / full-scale corpus chars "
                 f"(full_corpus_chars = max total_chars in {STAGES[st].data_csv})", fmt="{:.2f}", section=sec)
        c = c.assign(rate_ratio=np.exp(c["log_rt_per_char"].to_numpy()
                                       - full_rate.loc[list(zip(c["model_corpus"], c["config"]))].to_numpy()))
        probe_table.append(c.assign(stage_label=what, runs=c.apply(
            lambda r: int(((g["corpus"] == r["corpus"]) & (g["probe_frac"] == r["probe_frac"])).sum()), axis=1)))
        absent = [f"{corpus} " + ", ".join(f"{100 * f:g}" for f in PROBE_SIZES if f not in set(cc["probe_frac"]))
                  for corpus, cc in sorted(c.groupby("corpus"), key=lambda kv: corpus_rank(kv[0]))
                  if len(cc) < len(PROBE_SIZES)]
        absent_notes.append(f"{what}: {'; '.join(absent)}")
        for frac, gg in c.groupby("probe_frac"):
            tag, size = f"p{round(frac * 1000):03d}", f"{100 * frac:g}%"
            top = gg.loc[gg["rate_ratio"].idxmax()]
            cite(f"probe.{st}.{tag}.rate_ratio_median", gg["rate_ratio"].median(),
                 f"{what}, {size} central-config probes: median probe / full-scale runtime per character",
                 f"{src} vs {STAGES[st].data_csv} (mean log_rt_per_char per corpus x config)", fmt="{:.2f}",
                 section=sec)
            cite(f"probe.{st}.{tag}.rate_ratio_max", top["rate_ratio"],
                 f"{what}, {size} central-config probes: largest probe / full-scale runtime per character "
                 f"({short_corpus(top['model_corpus'])})", f"{src} vs {STAGES[st].data_csv}", fmt="{:.2f}",
                 section=sec)
            cite(f"probe.{st}.{tag}.rate_ratio_max_task_s", top["task_s"],
                 f"{what}, {size} central-config probes: runtime per task of the probe with the largest "
                 f"rate ratio ({short_corpus(top['model_corpus'])}) (s)", src, section=sec)
            cite(f"probe.{st}.{tag}.ear_ratio_median", (gg["ear_task_s"] / gg["task_s"]).median(),
                 f"{what}, {size} central-config probes: median EAR-accounted time / pipeline runtime",
                 src, section=sec)
            task_s = gg["task_s"].median()
            cite(f"probe.{st}.{tag}.task_s_median", f"{task_s:.1f}" if task_s < 10 else f"{task_s:.0f}",
                 f"{what}, {size} central-config probes: median runtime per task (s)", src, section=sec)
            if frac == 0.016:
                dev.append(100 * abs(gg["rate_ratio"].median() - 1))
    cite("probe.p016.rate_dev_pct_max", max(dev), "1.6% central-config probes: larger of the two stages' "
         "|median probe / full-scale runtime per character − 1| (%)", src, fmt="{:.0f}", section=sec)

    t = pd.concat(probe_table).sort_values(["stage", "corpus", "probe_frac"], key=by_corpus)
    df = pd.DataFrame({
        "stage": t["stage_label"].to_numpy(),
        "Size (%)": [f"{100 * f:g}" for f in t["probe_frac"]],
        "Runs": t["runs"].to_numpy(),
        "Docs": t["total_docs"].to_numpy(),
        "Chars (M)": t["total_chars"].to_numpy() / 1e6,
        "Task (s)": t["task_s"].to_numpy(),
        "Rate ratio": [f"{v:.2f}" for v in t["rate_ratio"]],
        "EAR extra (s)": (t["ear_task_s"] - t["task_s"]).to_numpy(),
        "Power (W)": t["ear_p_mean_w"].to_numpy(),
        "Energy (kJ)": t["energy_kj_measured"].to_numpy(),
    }, index=t["corpus"].to_numpy())
    write_table(df, "probe_runs",
                "Probe runs per corpus and size. Runs: configurations run at that size (all of them at 1.6\\%). "
                "The other columns are for the central configuration (threshold 0.65; NFC): documents and "
                "characters read, pipeline runtime per task, runtime per character relative to the corpus's "
                "full-scale jobs, EAR-accounted time per task beyond the pipeline runtime, mean EAR power per "
                "task and measured energy of the eight-task job.",
                notes="Infeasible probes (shard balance test failed): " + "; ".join(absent_notes) + " (sizes in %).",
                group_col="stage", index_label="Corpus", wide=True, placement="p")


def table_anchor_per_corpus(st: str, a: pd.DataFrame, naive: dict[str, pd.DataFrame]) -> None:
    """Per held-out corpus and probe arm: anchored BHM and naive scale-up error,
    runtime and energy (scale-up energy with the calibrated power model)."""
    arms = {"p001": "0.1", "p004": "0.4", "p016": "1.6", "p064": "6.4", "all": "All"}
    bhm = a[a["model"] == "bhm"]
    zs = bhm[bhm["condition"] == "zero_shot"].groupby("corpus")[["rt_mape", "e_mape"]].first()
    an = bhm[bhm["condition"] == "anchored"].assign(v=lambda d: d["variant"].map(ANCHOR_VARIANT))
    blocks = []
    for metric, naive_col, what in (("rt_mape", "rt_mape", "runtime"), ("e_mape", "e_power_mape", "energy")):
        b = an.pivot_table(index="corpus", columns="v", values=metric).reindex(columns=list(arms))
        b = b.loc[sorted(b.index, key=corpus_rank)]
        n = pd.DataFrame({v: naive[v][naive_col] for v in arms})
        b.insert(0, "zs", zs[metric])
        n.insert(0, "zs", np.nan)
        blocks += [b.assign(group=f"BHM, {what}"), n.reindex(b.index).assign(group=f"Scale-up, {what}")]
    df = pd.concat(blocks).rename(columns={"zs": "ZS", **arms})
    write_table(df[["group", "ZS", *arms.values()]], f"anchoring_per_corpus_{st}",
                f"{STAGE_LABEL[st]}: anchored error (\\%) per held-out corpus and probe arm (fraction of the "
                "corpus in \\%; All: every configuration at 1.6\\%; ZS: zero-shot). Scale-up energy uses the calibrated "
                "power model. "
                "-- : no probe in that arm.",
                group_col="group", index_label="Corpus", placement="p")


def cite_anchoring() -> None:
    """Anchored LODO (results/anchoring/anchoring_{stage}.csv) against zero-shot on the
    same corpora and against naive scale-up of the probe."""
    sec = SECTIONS[5]
    p = load_probe_runs()
    cite_probes(p)
    np_diff = []
    for st in ("hf", "sn"):
        src = f"results/anchoring/anchoring_{st}.csv"
        a = pd.read_csv(RES / src.removeprefix("results/"))
        a["corpus"] = a["corpus"].map(short_corpus)
        naive = {}
        for variant, g in a.groupby("variant", sort=False):
            v, what = ANCHOR_VARIANT[variant], f"{STAGE_LABEL[st]}, probe arm {variant}"
            an, zs = g[g["condition"] == "anchored"], g[g["condition"] == "zero_shot"]
            bhm = an[an["model"] == "bhm"].set_index("corpus")

            def med(d, model, col):
                return d.loc[d["model"] == model, col].median()

            cite(f"anc.{st}.{v}.n", len(bhm), f"{what}: held-out corpora with a probe", src, fmt="{:d}", section=sec)
            for pre, d, cond in (("zs", zs, "zero-shot"), ("bhm", an, "anchored")):
                for metric, short in (("rt_mape", "rt"), ("e_mape", "e")):
                    cite(f"anc.{st}.{v}.{pre}.{short}", _fmt(float(med(d, "bhm", metric))),
                         f"{what}: BHM {cond}, median {metric} over the arm's corpora (%)",
                         f"{src} (model=bhm, condition={cond.replace('-', '_')}, median of {metric})", section=sec)
            ml = [med(an, m, "rt_mape") for m in ML_MODELS]
            cite(f"anc.{st}.{v}.ml.rt", f"{min(ml):.1f}–{max(ml):.1f}",
                 f"{what}: anchored, range over {', '.join(ML_MODELS)} of median rt_mape (%)", src, section=sec)
            cite(f"anc.{st}.{v}.bhm.rt_cov94", 100 * med(an, "bhm", "rt_cov94"),
                 f"{what}: BHM anchored, median over corpora of the share of jobs in the 94% interval (%)",
                 f"{src} (model=bhm, condition=anchored, rt_cov94)", fmt="{:.0f}", section=sec)
            cite(f"anc.{st}.{v}.bhm.hw_share", 100 * med(an, "bhm", "hw_share"),
                 f"{what}: BHM anchored, median hardware share of energy variance (%)",
                 f"{src} (model=bhm, condition=anchored, hw_share)", section=sec)

            cite(f"anc.{st}.{v}.bhm.e_cov94", 100 * med(an, "bhm", "e_cov94"),
                 f"{what}: BHM anchored, median over corpora of the share of energy jobs in the 94% interval (%)",
                 f"{src} (model=bhm, condition=anchored, e_cov94)", fmt="{:.0f}", section=sec)
            for cond, tag, desc in (("anchored_probe_power", "probe_power", "power from the probe's EAR power"),
                                    ("anchored_oracle_power", "oracle_power",
                                     "power from the held-out corpus's measured mean (oracle)")):
                d = g[g["condition"] == cond]
                if d.empty:
                    continue
                c = f"{src} (model=bhm, condition={cond})"
                cite(f"anc.{st}.{v}.bhm_{tag}.e", _fmt(float(med(d, "bhm", "e_mape"))),
                     f"{what}: BHM anchored runtime, {desc}, median e_mape (%)", c, section=sec)
                cite(f"anc.{st}.{v}.bhm_{tag}.e_cov94", 100 * med(d, "bhm", "e_cov94"),
                     f"{what}: BHM anchored runtime, {desc}, median share of energy jobs in the 94% interval (%)",
                     c, fmt="{:.0f}", section=sec)
                cite(f"anc.{st}.{v}.bhm_{tag}.hw_share", 100 * med(d, "bhm", "hw_share"),
                     f"{what}: BHM anchored runtime, {desc}, median hardware share of energy variance (%)",
                     c, section=sec)
                per = d[d["model"] == "bhm"].set_index("corpus")["e_mape"]
                wins = int((per < bhm["e_mape"].reindex(per.index)).sum())
                cite(f"anc.{st}.{v}.bhm_{tag}.e_wins", f"{wins} of {len(per)}",
                     f"{what}: corpora where {desc} gives lower BHM e_mape than the pooled power model",
                     c, section=sec)
                if v == "all":
                    for corpus, e in per.items():
                        cite(f"anc.{st}.all.{corpus}.bhm_{tag}.e", e,
                             f"{what}, {corpus}: BHM anchored runtime, {desc}, e_mape (%)", c, section=sec)
            if v == "all":
                for corpus, r in bhm.iterrows():
                    cite(f"anc.{st}.all.{corpus}.bhm.e", r["e_mape"],
                         f"{what}, {corpus}: BHM anchored e_mape, pooled power model (%)", src, section=sec)

            nv = naive_scale_up(p, st, variant)
            naive[v] = nv
            for metric, short, desc in (("rt_mape", "rt", "runtime per character"),
                                        ("e_mape", "e", "energy per character"),
                                        ("e_power_mape", "e_power",
                                         "runtime per character times the calibrated power model")):
                cite(f"anc.{st}.{v}.naive.{short}", _fmt(float(nv[metric].median())),
                     f"{what}: naive scale-up of the probe's measured {desc}, median {metric} (%)",
                     f"data/probe_runs.csv + {STAGES[st].data_csv} (naive_scale_up)", section=sec)
            wins = int((bhm["rt_mape"] < nv["rt_mape"].reindex(bhm.index)).sum())
            cite(f"anc.{st}.{v}.bhm_beats_naive", f"{wins} of {len(bhm)}",
                 f"{what}: corpora where the anchored BHM has lower rt_mape than naive scale-up", src, section=sec)
            if v == "all":
                for corpus, r in bhm.iterrows():
                    cite(f"anc.{st}.all.{corpus}.bhm.rt", r["rt_mape"],
                         f"{what}, {corpus}: BHM anchored rt_mape (%)", src, section=sec)
                nopool = an[an["model"] == "no_pooling"].set_index("corpus")["rt_mape"]
                np_diff.append((bhm["rt_mape"] - nopool.reindex(bhm.index)).abs().max())

        # the central-configuration arms hold out different corpora; compare sizes on
        # the corpora probed at every size
        bhm_an = a[(a["condition"] == "anchored") & (a["model"] == "bhm") & a["variant"].str.startswith("size")]
        common = sorted(set.intersection(*(set(g["corpus"]) for _, g in bhm_an.groupby("variant"))), key=corpus_rank)
        cite(f"anc.{st}.common.n", len(common), f"{STAGE_LABEL[st]}: corpora probed at every size "
             f"({', '.join(common)})", src, fmt="{:d}", section=sec)
        # zero-shot uses no probe, so one value per corpus whichever arm it was scored in
        zs_c = a[(a["condition"] == "zero_shot") & (a["model"] == "bhm") & a["corpus"].isin(common)]
        zs_per = zs_c.groupby("corpus")["rt_mape"]
        assert (zs_per.max() - zs_per.min()).max() < 1e-6, "zero-shot rt_mape differs between probe arms"
        cite(f"anc.{st}.common.zs.rt", zs_per.first().median(),
             f"{STAGE_LABEL[st]}: BHM zero-shot median rt_mape over the corpora probed at every size (%)",
             f"{src} (model=bhm, condition=zero_shot)", section=sec)
        for variant, g in bhm_an.groupby("variant", sort=False):
            v = ANCHOR_VARIANT[variant]
            cite(f"anc.{st}.common.{v}.bhm.rt", g[g["corpus"].isin(common)]["rt_mape"].median(),
                 f"{STAGE_LABEL[st]}, probe arm {variant}: BHM anchored median rt_mape over the corpora probed at "
                 "every size (%)", src, section=sec)
            cite(f"anc.{st}.common.{v}.naive.rt", naive[v]["rt_mape"].reindex(common).median(),
                 f"{STAGE_LABEL[st]}, probe arm {variant}: naive scale-up median rt_mape over the corpora probed "
                 "at every size (%)", "data/probe_runs.csv (naive_scale_up)", section=sec)
        hw = bhm_an.groupby("variant")["hw_share"].median() * 100
        cite(f"anc.{st}.central.hw_share_range", f"{hw.min():.1f}–{hw.max():.1f}",
             f"{STAGE_LABEL[st]}: range over the central-configuration probe sizes of the BHM's median anchored "
             "hardware share (%)", src, section=sec)
        table_anchor_per_corpus(st, a, naive)
        if st == "sn":
            uses_probe = a[(a["condition"] == "anchored") & (a["variant"] != "size_0.001")
                           & (a["model"] != "complete_pooling")]
            e = uses_probe.groupby(["variant", "model"])["e_mape"].median()
            cite("anc.sn.ge004.e_range", f"{e.min():.1f}–{e.max():.1f}",
                 "String normalisation, anchored at 0.4% and larger: range over arms and models that use the probe "
                 "(all but complete pooling) of median e_mape (%)", src, section=sec)
    cite("anc.all.bhm_vs_no_pooling.max_diff", max(np_diff),
         "Every-configuration probe, both stages: largest per-corpus |BHM − no pooling| anchored rt_mape "
         "(percentage points)", "results/anchoring/anchoring_{hf,sn}.csv (variant=allcfg_0.016)", section=sec)


# ── figures ──────────────────────────────────────────────────────────────────

def _style():
    plt.rcParams.update({
        "pdf.fonttype": 42, "font.size": 8, "axes.edgecolor": NEUTRAL, "axes.labelcolor": TEXT_2,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.titlesize": 9, "axes.titlecolor": TEXT,
        "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
    })


def fig_zero_shot_heatmap(bench: dict[str, pd.DataFrame]) -> None:
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    allv = pd.concat([b["rt_mape"] for b in bench.values()]).dropna()
    norm = LogNorm(vmin=max(allv.min(), 1), vmax=allv.max())
    heights = [len(ordered_models(b["model"].unique())) for b in bench.values()]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 0.22 * sum(heights) + 1.6),
                             gridspec_kw={"height_ratios": heights}, constrained_layout=True)
    for ax, (st, b) in zip(axes, bench.items()):
        wide = b.pivot(index="model", columns="corpus", values="rt_mape")
        wide = wide.loc[[m for m in ordered_models(wide.index) if wide.loc[m].notna().any()]]
        im = ax.imshow(wide.clip(lower=1).to_numpy(float), cmap=cmap, norm=norm, aspect="auto")
        for i in range(wide.shape[0]):
            for j in range(wide.shape[1]):
                v = wide.iat[i, j]
                dark = norm(max(v, 1)) > 0.55
                ax.text(j, i, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="center", fontsize=6.5,
                        color="white" if dark else TEXT)
        groups = [MODEL_GROUP[m] for m in wide.index]
        for i in range(1, len(groups)):
            if groups[i] != groups[i - 1]:
                ax.axhline(i - 0.5, color="white", lw=2.5)
        ax.set_xticks(range(wide.shape[1]), [display_corpus(c) for c in wide.columns], rotation=30, ha="right")
        ax.set_yticks(range(wide.shape[0]), [plain_label(m) for m in wide.index])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{STAGE_LABEL[st]} — zero-shot runtime MAPE (%)", loc="left")
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.01)
    cb.set_label("Runtime MAPE (%), log scale")
    cb.outline.set_visible(False)
    fig.savefig(OUT / "fig_zero_shot_error_per_corpus.pdf")
    plt.close(fig)


def fig_hw_share() -> None:
    regimes = [("in_sample", "In-sample\n(with τ)"), ("zero_shot", "Zero-shot"),
               ("anchored", "Anchored"), ("anchored_probe_power", "Anchored,\nprobe power"),
               ("thesis_style", "Without τ")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True, constrained_layout=True)
    rng = np.random.default_rng(0)
    for ax, st in zip(axes, ("hf", "sn")):
        per = load_hw_share(st).drop(index=["median", "pooled"])
        for x, (col, _) in enumerate(regimes):
            v = per[col].dropna()
            if v.empty:
                ax.text(x, 50, "pending\nprobes", ha="center", va="center", color=TEXT_2, fontsize=7)
                continue
            ax.scatter(x + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color=NEUTRAL,
                       edgecolors="white", linewidths=0.6, zorder=2)
            med = v.median()
            ax.plot([x - 0.25, x + 0.25], [med, med], color=BLUE, lw=2, solid_capstyle="round", zorder=3)
            ax.text(x + 0.28, med, f"{med:.1f}", va="center", fontsize=7, color=TEXT)
        ax.set_xticks(range(len(regimes)), [r for _, r in regimes])
        ax.set_xlim(-0.5, len(regimes) - 0.3)
        ax.set_ylim(-3, 103)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(STAGE_LABEL[st], loc="left")
    axes[0].set_ylabel("Hardware share of energy variance (%)")
    fig.text(0.01, -0.04, "Grey: one corpus. Blue: median across corpora.", fontsize=7, color=TEXT_2)
    fig.savefig(OUT / "fig_hw_share_by_regime.pdf", bbox_inches="tight")
    plt.close(fig)


ORANGE = "#eb6834"  # categorical slot 2 (dataviz palette), validated against BLUE


def fig_probe_size() -> None:
    """Median runtime MAPE against probe fraction, corpora probed at every size; read
    from the anc.*.common.* numbers so the figure and the text cannot disagree."""
    num = {n["key"]: float(n["value"]) for n in NUMBERS if n["key"].startswith("anc.")
           and ".common." in n["key"] and not n["key"].endswith(".n")}
    ns = {n["key"]: n["value"] for n in NUMBERS if n["key"] in ("anc.hf.common.n", "anc.sn.common.n")}
    sizes = [ANCHOR_VARIANT[f"size_{s}"] for s in PROBE_SIZES]
    x = [100 * s for s in PROBE_SIZES]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.0), sharey=True, constrained_layout=True)
    for ax, st in zip(axes, ("hf", "sn")):
        zs = num[f"anc.{st}.common.zs.rt"]
        ax.axhline(zs, color=TEXT_2, lw=1, ls=(0, (4, 2)), zorder=1)
        ax.text(x[-1] * 1.3, zs, f"Zero-shot\n{zs:.1f}", va="center", ha="left", fontsize=6.5, color=TEXT_2,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
        ends = []
        for key, color, marker, name in (("bhm", BLUE, "o", "BHM"), ("naive", ORANGE, "s", "Naive")):
            y = [num[f"anc.{st}.common.{v}.{key}.rt"] for v in sizes]
            ax.plot(x, y, color=color, lw=1.5, marker=marker, ms=4, mec="white", mew=0.6, zorder=3)
            ends.append([np.log10(y[-1]), f"{name} {y[-1]:.1f}"])
        # end labels, pushed apart to at least 0.12 decades
        ends.sort()
        gap = 0.12 - (ends[1][0] - ends[0][0])
        if gap > 0:
            ends[0][0] -= gap / 2
            ends[1][0] += gap / 2
        for ly, text in ends:
            ax.text(x[-1] * 1.3, 10 ** ly, text, va="center", ha="left", fontsize=6.5, color=TEXT)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(x, [f"{v:g}" for v in x])
        ax.minorticks_off()
        ax.set_xlim(x[0] / 1.5, x[-1] * 5)
        ax.spines["bottom"].set_bounds(x[0] / 1.5, x[-1] * 1.3)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(f"{'Filtering' if st == 'hf' else 'Normalisation'}, n = {ns[f'anc.{st}.common.n']}",
                     loc="left", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_yticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
    axes[0].set_ylim(2, 100)
    axes[0].set_ylabel("Median runtime MAPE (%)")
    fig.supxlabel("Probe fraction of the corpus (%), log scale", fontsize=7, color=TEXT_2)
    fig.savefig(OUT / "fig_probe_size.pdf")
    fig.savefig(OUT / "fig_probe_size.svg")
    plt.close(fig)


def fig_pit() -> None:
    cal = {st: load_calibration(st) for st in ("hf", "sn")}
    short = {"bhm": "BHM", "complete_pooling": "Compl. pool.", "no_pooling": "No pool.", "rf": "RF",
             "gbm": "GBM", "gp": "GP", "mlp": "MLP"}
    panels = [("bhm", "pit_loo", "BHM\nLOO-PIT")] + [
        (m, "pit", f"{short[m]}\nin-sample") for m in ordered_models(cal["hf"]["model"].unique())]
    fig, axes = plt.subplots(2, len(panels), figsize=(7.0, 3.0), sharex=True, sharey=True, constrained_layout=True)
    bins = np.linspace(0, 1, 11)
    for r, st in enumerate(("hf", "sn")):
        for c, (m, col, title) in enumerate(panels):
            ax = axes[r, c]
            g = cal[st][cal[st]["model"] == m]
            ax.hist(g[col], bins=bins, density=True, color=BLUE, edgecolor="white", linewidth=1)
            ax.axhline(1, color=TEXT_2, lw=0.8, ls="--")
            if col == "pit":
                ax.text(0.5, 0.97, f"{100 * g['in_hdi94'].mean():.0f}% in 94%", transform=ax.transAxes,
                        ha="center", va="top", fontsize=6.5, color=TEXT_2)
            if r == 0:
                ax.set_title(title, fontsize=7)
            if c == 0:
                ax.set_ylabel(f"{'Filtering' if st == 'hf' else 'Normalisation'}\ndensity")
            ax.set_xticks([0, 0.5, 1])
    fig.supxlabel("PIT of measured runtime (uniform = calibrated)\nFirst column: BHM leave-one-job-out (PSIS-LOO; exact refit where Pareto k > 0.7). "
                  "Other columns: in-sample, model fit on all jobs.", fontsize=7, color=TEXT_2)
    fig.savefig(OUT / "fig_pit_in_sample.pdf")
    plt.close(fig)


# ── main ─────────────────────────────────────────────────────────────────────

def n_meta_all_features() -> int:
    return load_meta(str(DATA / "stats_by_dataset.csv"), experimental_corpora(), log=lambda _: None).shape[1]


# Campaign totals are inputs from the allocation report, not model outputs.
CAMPAIGN_CORE_HOURS = 25_000
CORES_PER_TASK = 16  # each measured task is one 16-core rank (full-node, eight-rank protocol)
GRID_G_CO2E_PER_KWH = 211  # EU-average grid carbon intensity, 2025 (Ember, Global Electricity Review 2026)


def cite_campaign() -> None:
    """Campaign energy estimate: core-hours times the calibrated per-core power.

    Per-core power is each stage's measured per-task power (job_power, the quantity
    PowerModel fits) divided by the cores of one task. Assumes power scales linearly
    with cores; the stage mix of the campaign is unknown, so both stages are cited.
    """
    sec = SECTIONS[6]
    cite("campaign.core_hours", CAMPAIGN_CORE_HOURS, "Curation campaign: allocation used (core-hours)",
         "input constant CAMPAIGN_CORE_HOURS (allocation report)", fmt="{:,d}", section=sec)
    kwh = {}
    for st in ("hf", "sn"):
        stage = STAGES[st]
        df = load_stage_data(stage, str(paths.DATA / stage.data_csv), str(paths.DATA / stage.energy_csv))
        w_core = job_power(df) / CORES_PER_TASK
        kwh[st] = CAMPAIGN_CORE_HOURS * w_core.mean() / 1000
        cite(f"campaign.{st}.w_per_core", w_core.mean(),
             f"{STAGE_LABEL[st]}: mean measured power per core (W), per-task power / {CORES_PER_TASK}",
             f"data/{stage.energy_csv} (job_power / CORES_PER_TASK)", fmt="{:.2f}", section=sec)
        cite(f"campaign.{st}.energy_kwh", kwh[st],
             f"Curation campaign energy if all core-hours ran at {STAGE_LABEL[st].lower()} power (kWh)",
             f"data/{stage.energy_csv} (job_power / CORES_PER_TASK x CAMPAIGN_CORE_HOURS)", section=sec)
    lo, hi = sorted(kwh.values())
    cite("campaign.energy_kwh_range", f"{lo:.1f}–{hi:.1f}",
         "Curation campaign energy estimate, range over the two stages' power (kWh)",
         "campaign.sn.energy_kwh, campaign.hf.energy_kwh", section=sec)
    cite("campaign.grid_g_co2e_per_kwh", GRID_G_CO2E_PER_KWH,
         "Grid carbon intensity used for the campaign estimate: EU average, 2025 (gCO2e/kWh)",
         "input constant GRID_G_CO2E_PER_KWH (Ember, Global Electricity Review 2026)", fmt="{:d}", section=sec)
    clo, chi = (x * GRID_G_CO2E_PER_KWH / 1000 for x in (lo, hi))
    cite("campaign.co2e_kg_range", f"{clo:.1f}–{chi:.1f}",
         "Curation campaign emissions estimate, energy range x grid intensity (kg CO2e)",
         "campaign.energy_kwh_range x GRID_G_CO2E_PER_KWH / 1000", section=sec)


def cite_study_energy() -> float:
    """Energy of this study's own runs: all full-scale jobs plus all probe runs.

    Jobs with measured energy count as measured; jobs without it are estimated as their
    summed task runtime times the stage's mean measured per-task power (job_power).
    """
    sec = SECTIONS[6]
    measured, estimated, n_jobs, n_est = 0.0, 0.0, 0, 0
    for st in ("hf", "sn"):
        stage = STAGES[st]
        df = load_stage_data(stage, str(paths.DATA / stage.data_csv), str(paths.DATA / stage.energy_csv))
        has = df["energy_kj_measured"].notna()
        measured += df.loc[has, "energy_kj_measured"].sum() / 3600
        estimated += (df.loc[~has, "runtime_s"] * job_power(df).mean()).sum() / 3.6e6
        n_jobs += len(df)
        n_est += int((~has).sum())
    p = pd.read_csv(DATA / "probe_runs.csv")
    assert p["energy_kj_measured"].notna().all(), "probe runs without measured energy"
    measured += p["energy_kj_measured"].sum() / 3600
    total = measured + estimated
    cite("study.n_jobs", n_jobs, "This study: full-scale jobs, both stages", "data/df_train_{hf,str_norm}.csv",
         fmt="{:d}", section=sec)
    cite("study.n_jobs_estimated", n_est, "This study: full-scale jobs without measured energy (estimated)",
         "df_train vs df_energy merge (load_stage_data)", fmt="{:d}", section=sec)
    cite("study.measured_kwh", measured, "This study: measured energy of full-scale jobs and all probe runs (kWh)",
         "data/df_energy_{hf,str_norm}.csv + data/probe_runs.csv (energy_kj_measured)", section=sec)
    cite("study.estimated_kwh", estimated,
         "This study: estimated energy of full-scale jobs without measurements, runtime x mean per-task power (kWh)",
         "data/df_train_{hf,str_norm}.csv (runtime_s) x job_power mean", section=sec)
    cite("study.total_kwh", total, "This study: total energy, measured + estimated (kWh)",
         "study.measured_kwh + study.estimated_kwh", section=sec)
    cite("study.co2e_kg", total * GRID_G_CO2E_PER_KWH / 1000,
         "This study: emissions estimate, total energy x grid intensity (kg CO2e)",
         "study.total_kwh x GRID_G_CO2E_PER_KWH / 1000", section=sec)
    return total


def cite_probe_energy() -> dict[str, pd.Series]:
    """Measured energy of full-scale runs and of the every-configuration probe set.

    Full run: median measured energy over all full-scale jobs, and per corpus the median
    over its jobs. Probe set: per probed corpus, summed energy of its 1.6% runs (one per
    configuration). The per-corpus ratio is the probe's cost in energy, not characters.
    """
    sec = SECTIONS[6]
    p = pd.read_csv(DATA / "probe_runs.csv")
    pcts = {}
    for st in ("hf", "sn"):
        stage = STAGES[st]
        e = pd.read_csv(paths.DATA / stage.energy_csv).dropna(subset=["energy_kj_measured"])
        wh = e["energy_kj_measured"] / 3.6   # kJ -> Wh
        cite(f"energy.{st}.full_run_wh_median", wh.median(),
             f"{STAGE_LABEL[st]}: median measured energy of one full-scale run, all jobs (Wh)",
             f"data/{stage.energy_csv} (energy_kj_measured)", section=sec)
        full = (e.groupby("corpus")["energy_kj_measured"].median() / 3.6)
        g = p[(p["stage"] == PROBE_STAGE[st]) & (p["probe_frac"] == 0.016)]
        probe = g.groupby("model_corpus")["energy_kj_measured"].sum() / 3.6
        cite(f"energy.{st}.probe_set_wh_median", probe.median(),
             f"{STAGE_LABEL[st]}: median over probed corpora of the every-configuration probe set's measured energy (Wh)",
             "data/probe_runs.csv (probe_frac=0.016, summed per corpus)", section=sec)
        pct = (100 * probe / full.reindex(probe.index)).dropna()
        assert len(pct) == len(probe), f"{st}: probed corpora without full-scale energy"
        cite(f"energy.{st}.probe_set_pct_range", f"{pct.min():.1f}–{pct.max():.1f}",
             f"{STAGE_LABEL[st]}: probe set energy as % of the same corpus's median full-run energy, range over probed corpora",
             f"data/probe_runs.csv + data/{stage.energy_csv}", section=sec)
        pcts[st] = pct
    return pcts


def write_numbers(bench: dict[str, pd.DataFrame]) -> None:
    for st, b in bench.items():
        cite(f"data.{st}.n_jobs", int(pd.read_csv(DATA / ("df_train_hf.csv" if st == "hf" else
                                                         "df_train_str_norm.csv")).shape[0]),
             f"{STAGE_LABEL[st]}: runtime jobs", "data/df_train_hf.csv" if st == "hf"
             else "data/df_train_str_norm.csv", fmt="{:d}")
        cite(f"data.{st}.n_folds", b["corpus"].nunique(), f"{STAGE_LABEL[st]}: zero-shot folds (corpora)",
             f"results/benchmark_{st}.csv", fmt="{:d}")
        cite(f"data.{st}.n_train_corpora", b["corpus"].nunique() - 1,
             f"{STAGE_LABEL[st]}: training corpora per zero-shot fold (folds − 1)", f"results/benchmark_{st}.csv",
             fmt="{:d}")
    cite("data.n_meta_all_features", n_meta_all_features(),
         "Corpus features available to the +meta_all baselines (complete for all experimental corpora)",
         "data/stats_by_dataset.csv (load_meta)", fmt="{:d}")
    lines = ["# Numbers cited in the paper", "",
             "Generated by `make_paper_assets.py` — regenerate, don't edit. Sources are relative to `model/`."]
    for section in SECTIONS:
        entries = [n for n in NUMBERS if n["section"] == section]
        if not entries:
            continue
        lines += ["", f"## {section}", "", "| key | value | description | source |", "|---|---|---|---|"]
        lines += [f"| `{n['key']}` | {n['value']} | {n['description'].replace('|', '/')} | `{n['source']}` |"
                  for n in entries]
    (OUT / "numbers.md").write_text("\n".join(lines) + "\n")


# numbers.md value text → LaTeX; numbers.tex is checked by inverting this map
TEX_SUBS = [("\\", "\\textbackslash{}"), ("_", "\\_"), ("%", "\\%"), ("&", "\\&"), ("#", "\\#"),
            ("–", "--"), ("→", "$\\rightarrow$"), ("<", "$<$")]
NEG = re.compile(r"(?<![\w.])-(?=\d)")  # a leading minus sign, not a hyphen
TEX_DEF = "\\expandafter\\def\\csname num@{key}\\endcsname{{{value}}}"


def tex_value(text: str) -> str:
    # minus signs first: after "–" becomes "--", the second hyphen of a range
    # like "21.7--29.1" would otherwise read as a minus sign
    text = NEG.sub("$-$", text.replace("−", "-"))
    for a, b in TEX_SUBS:
        text = text.replace(a, b)
    return text


def untex_value(text: str) -> str:
    text = text.replace("$-$", "-")
    for a, b in reversed(TEX_SUBS):
        text = text.replace(b, a)
    return text


def write_numbers_tex() -> None:
    """\\num{key} definitions for main.tex, which defines \\num to look them up."""
    lines = ["% generated by make_paper_assets.py from the same registry as numbers.md — do not edit",
             "% usage in the paper: \\num{key}, keys as in numbers.md"]
    lines += [TEX_DEF.format(key=n["key"], value=tex_value(n["value"])) for n in NUMBERS]
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n")


def check_numbers() -> None:
    """Re-read numbers.md and numbers.tex from disk: same keys, same values, keys safe in \\csname."""
    keys = [n["key"] for n in NUMBERS]
    dup = sorted({k for k in keys if keys.count(k) > 1})
    assert not dup, f"duplicate number keys: {dup}"
    bad = [k for k in keys if not re.fullmatch(r"[A-Za-z0-9_.+\-]+", k)]
    assert not bad, f"keys unusable in \\num: {bad}"
    md = dict(re.findall(r"^\| `([^`]+)` \| (.*?) \| ", (OUT / "numbers.md").read_text(), flags=re.M))
    tex = {k: untex_value(v) for k, v in
           re.findall(r"^\\expandafter\\def\\csname num@(\S+?)\\endcsname\{(.*)\}$",
                      (OUT / "numbers.tex").read_text(), flags=re.M)}
    assert md.keys() == tex.keys(), (f"only in numbers.md: {sorted(md.keys() - tex.keys())}; "
                                     f"only in numbers.tex: {sorted(tex.keys() - md.keys())}")
    diff = {k: (md[k], tex[k]) for k in md if md[k].replace("−", "-") != tex[k]}
    assert not diff, f"numbers.md and numbers.tex disagree: {diff}"
    assert len(md) == len(NUMBERS), f"{len(NUMBERS)} cited, {len(md)} parsed from numbers.md"


def cite_ear_temperature() -> None:
    """CPU socket temperature from EAR (TEMP0/TEMP1), per run the time-weighted mean over its
    EAR app rows (curation_energy.collect.collect_ear_covariates, joined by join_ear_covariates.py).
    Heuristic-filtering training jobs and all probe runs; full-scale string-normalisation jobs
    have no raw EAR files and are not covered."""
    sec = SECTIONS[7]
    probes = pd.read_csv(DATA / "probe_runs_ear.csv")
    sets = [("hf", "data/df_train_hf_ear.csv", "Heuristic filtering training jobs",
             pd.read_csv(DATA / "df_train_hf_ear.csv"))]
    for st in ("hf", "sn"):
        sets.append((f"probe_{st}", "data/probe_runs_ear.csv", f"{STAGE_LABEL[st]} probe runs",
                     probes[probes["stage"] == PROBE_STAGE[st]]))
    for name, src, what, d in sets:
        t = d["ear_temp_mean_c"]
        assert t.notna().all(), f"{src}: runs without EAR temperature"
        cite(f"ear.{name}.n_runs", len(d), f"{what}: runs with EAR temperature", src, fmt="{:d}", section=sec)
        cite(f"ear.{name}.temp_min", t.min(), f"{what}: lowest per-run mean CPU temperature (°C)",
             f"{src} (ear_temp_mean_c)", section=sec)
        cite(f"ear.{name}.temp_max", t.max(), f"{what}: highest per-run mean CPU temperature (°C)",
             f"{src} (ear_temp_mean_c)", section=sec)
        cite(f"ear.{name}.temp_sd", t.std(), f"{what}: SD of per-run mean CPU temperature (°C)",
             f"{src} (ear_temp_mean_c)", fmt="{:.1f}", section=sec)
        nodes = d["nodes"].str.split("|").explode().nunique()
        cite(f"ear.{name}.n_nodes", int(nodes), f"{what}: distinct compute nodes the runs used",
             f"{src} (nodes)", fmt="{:d}", section=sec)
        for col, tag, label in (("ear_dc_power_w", "power", "mean DC node power"),
                                ("log_rt_per_char", "log_rt_per_char", "log runtime per character"),
                                ("ear_mem_gbs", "mem_gbs", "memory bandwidth"),
                                ("ear_cpufreq_khz", "cpufreq", "mean CPU frequency")):
            cite(f"ear.{name}.r_temp_{tag}", t.corr(d[col]),
                 f"{what}: Pearson correlation of per-run mean CPU temperature with {label}",
                 f"{src} (ear_temp_mean_c, {col})", fmt="{:.2f}", section=sec)
        key = "model_corpus" if name.startswith("probe") else "corpus_dir"
        g = d.groupby(key)["ear_temp_mean_c"]
        cite(f"ear.{name}.temp_sd_within", g.std().mean(),
             f"{what}: mean over corpora of the within-corpus SD of per-run CPU temperature (°C)",
             f"{src} (ear_temp_mean_c by {key})", fmt="{:.1f}", section=sec)
        cite(f"ear.{name}.temp_sd_between", g.mean().std(),
             f"{what}: SD over corpora of the corpus-mean CPU temperature (°C)",
             f"{src} (ear_temp_mean_c by {key})", fmt="{:.1f}", section=sec)


def cite_power() -> None:
    """Power model as the benchmark fits it (eval.common.PowerModel on all jobs), and the
    RQ1 protocol comparison.

    One power measurement = one job: E_job / summed task runtime (job_power), i.e. the mean
    per-rank power implied by EAR energy. Jobs without measured energy are left out.
    Protocol comparison: per-run TIME_SEC-weighted mean of EAR's per-rank DC_NODE_POWER_W
    (data/ear_covariates.csv), averaged over runs, for 16-core ranks on half a node
    (16t_4tpj_64c) vs a full node (16t_8tpj_128c), matched on corpus and config.
    """
    sec = SECTIONS[8]
    for st in ("hf", "sn"):
        stage = STAGES[st]
        df = load_stage_data(stage, paths.DATA / stage.data_csv, paths.DATA / stage.energy_csv)
        P = job_power(df)
        src = f"data/{stage.data_csv} + data/{stage.energy_csv} (job_power = E / summed task runtime)"
        what = STAGE_LABEL[st]
        cite(f"power.{st}.n", len(P), f"{what}: power measurements (one per job with measured energy)",
             src, fmt="{:d}", section=sec)
        cite(f"power.{st}.n_jobs", len(df), f"{what}: training jobs, with or without measured energy",
             stage.data_csv, fmt="{:d}", section=sec)
        if st == "hf":
            pm = PowerModel(stage).fit(df).params
            cite("power.hf.mean", pm["mean"], f"{what}: fitted Normal mean of per-task power (W)", src,
                 fmt="{:.2f}", section=sec)
            cite("power.hf.sd", pm["std"], f"{what}: fitted Normal SD of per-task power (W)", src,
                 fmt="{:.2f}", section=sec)
            cite("power.hf.cv", 100 * pm["std"] / pm["mean"], f"{what}: CV of per-task power (%)", src, section=sec)
            pc = P.groupby(df.loc[P.index, "corpus"]).agg(["mean", "std"])
            cite("power.hf.corpus_mean_min", pc["mean"].min(),
                 f"{what}: lowest per-corpus mean power ({short_corpus(pc['mean'].idxmin())}) (W)", src, section=sec)
            cite("power.hf.corpus_mean_max", pc["mean"].max(),
                 f"{what}: highest per-corpus mean power ({short_corpus(pc['mean'].idxmax())}) (W)", src, section=sec)
            others = P[df.loc[P.index, "corpus"] != "code_str_norm"].mean()
            code = pc.at["code_str_norm", "mean"]
            cite("power.hf.code.mean", code, f"{what}: mean per-task power of code (W)", src, section=sec)
            cite("power.hf.code.pooled_gap_pct", 100 * (others - code) / code,
                 f"{what}: power the pooled model assigns code when it is held out (mean of the other "
                 "corpora) relative to its measured mean (%; negative = underestimate)", src, section=sec)
            out = ((pc["mean"] - pm["mean"]).abs() > pm["std"]).sum()
            cite("power.hf.corpus_mean_outside_1sd", int(out),
                 f"{what}: corpora whose mean power lies more than one pooled SD from the pooled mean",
                 src, fmt="{:d}", section=sec)
        else:
            forms = df.loc[P.index, "normalization_form"]
            cv = (100 * P.groupby(forms).std() / P.groupby(forms).mean())
            cite("power.sn.cv_form_min", cv.min(), f"{what}: lowest within-form CV of per-task power ({cv.idxmin()}) (%)",
                 src, section=sec)
            cite("power.sn.cv_form_max", cv.max(), f"{what}: highest within-form CV of per-task power ({cv.idxmax()}) (%)",
                 src, section=sec)
            # probe vs full-scale power per corpus: central config at 1.6%, EAR power (not energy)
            pr = pd.read_csv(DATA / "probe_runs.csv")
            pr = pr[(pr["stage"] == PROBE_STAGE[st]) & (pr["probe_frac"] == 0.016)
                    & (pr["config"] == PROBE_CENTRAL[st])].groupby("model_corpus")["ear_p_mean_w"].mean()
            full = P.groupby(df.loc[P.index, "corpus"]).mean()
            both = pd.DataFrame({"probe": pr, "full": full}).dropna()
            both = both.loc[sorted(both.index, key=corpus_rank)]
            psrc = (f"data/probe_runs.csv (probe_frac=0.016, config={PROBE_CENTRAL[st]}, ear_p_mean_w) vs "
                    f"data/{stage.data_csv} + data/{stage.energy_csv} (job_power, mean per corpus)")
            cite("power.sn.probe_vs_full.n", len(both), f"{what}: corpora with a 1.6% central-config probe and "
                 "full-scale energy", psrc, fmt="{:d}", section=sec)
            cite("power.sn.probe_vs_full.r", both["probe"].corr(both["full"]),
                 f"{what}: Pearson r over corpora between 1.6% probe power and full-scale mean power", psrc,
                 fmt="{:.2f}", section=sec)
            ratio = both["probe"] / both["full"]
            for end, c in (("min", ratio.idxmin()), ("max", ratio.idxmax())):
                cite(f"power.sn.p016.power_ratio_{end}", ratio[c],
                     f"{what}: {end} over corpora of 1.6% probe power / full-scale mean power ({c})", psrc,
                     fmt="{:.2f}", section=sec)
            for c, r in both.iterrows():
                cite(f"power.sn.p016.{c}.probe", r["probe"], f"{what}, {c}: 1.6% central-config probe power (W)",
                     psrc, section=sec)
                cite(f"power.sn.p016.{c}.full", r["full"], f"{what}, {c}: full-scale mean power (W)", psrc,
                     section=sec)
            low = ["scientific", "parliament_national", "gov_documents"]
            assert set(low) <= set(both.index), f"low-power corpora without a 1.6% probe: {set(low) - set(both.index)}"
            assert full[low].max() < full.drop(low).min(), "low-power group no longer separates in full-scale power"
            for end, v in (("min", both.loc[low, "probe"].min()), ("max", both.loc[low, "probe"].max())):
                cite(f"power.sn.low_group.probe_{end}", v,
                     f"{what}: {end} 1.6% probe power over the corpora at the lower full-scale power level "
                     f"({', '.join(low)}) (W)", psrc, section=sec)
            for end, v in (("min", full[low].min()), ("max", full[low].max())):
                cite(f"power.sn.low_group.full_{end}", v,
                     f"{what}: {end} full-scale mean power over the same corpora (W)", psrc, section=sec)
            pm = PowerModel(stage).fit(df).params
            lo = [m["means"][0] for m in pm.values()]
            hi = [m["means"][1] for m in pm.values()]
            for tag, v, label in (("low", lo, "lower"), ("high", hi, "upper")):
                cite(f"power.sn.mode_{tag}_min", min(v), f"{what}: {label} GMM mode, lowest over forms (W)",
                     src + " (PowerModel, 2-component GMM per form)", section=sec)
                cite(f"power.sn.mode_{tag}_max", max(v), f"{what}: {label} GMM mode, highest over forms (W)",
                     src + " (PowerModel, 2-component GMM per form)", section=sec)

    src = "data/ear_covariates.csv (heuristic_filtering, ear_dc_power_w)"
    e = pd.read_csv(DATA / "ear_covariates.csv")
    e = e[(e["stage"] == "heuristic_filtering") & e["ear_dc_power_w"].notna()]
    proto = {"half": "16t_4tpj_64c", "full": "16t_8tpj_128c"}
    cells = [set(map(tuple, e.loc[e["hw"] == hw, ["corpus_dir", "config"]].to_numpy())) for hw in proto.values()]
    matched = sorted(cells[0] & cells[1])
    assert matched, "no corpus/config run under both half- and full-node protocols"
    m = e[e[["corpus_dir", "config"]].apply(tuple, axis=1).isin(matched)]
    desc = ", ".join(f"{short_corpus(c)}/{k}" for c, k in matched)
    mean = {}
    for name, hw in proto.items():
        g = m.loc[m["hw"] == hw, "ear_dc_power_w"]
        mean[name] = g.mean()
        cite(f"rq1.power_mean.{name}", g.mean(),
             f"Protocol comparison, {name}-node 16-core ranks ({hw}): mean per-rank power over {len(g)} jobs ({desc}) (W)",
             src, section=sec)
        cite(f"rq1.n_jobs.{name}", len(g), f"Protocol comparison: {name}-node jobs in the matched set", src,
             fmt="{:d}", section=sec)
    cite("rq1.power_ratio_half_full", mean["half"] / mean["full"],
         "Protocol comparison: half-node / full-node mean per-rank power (matched set)", src, fmt="{:.2f}", section=sec)
    h = e[e["hw"] == proto["half"]]
    per = h.groupby("corpus_dir")["ear_dc_power_w"].mean()
    cite("rq1.half_all.n_jobs", len(h), "Protocol comparison: all half-node jobs", src, fmt="{:d}", section=sec)
    cite("rq1.half_all.n_corpora", h["corpus_dir"].nunique(), "Protocol comparison: corpora with half-node jobs",
         src, fmt="{:d}", section=sec)
    cite("rq1.half_all.power_range", f"{per.min():.1f}–{per.max():.1f}",
         "Protocol comparison: range over corpora of mean per-rank power, all half-node jobs (W)", src, section=sec)
    r4 = e[e["hw"] == "32t_32tpj_128c"]["ear_dc_power_w"]
    cite("rq1.power_mean.rank4", r4.mean(),
         f"Protocol comparison: full node split into 32 4-core ranks, mean per-rank power over {len(r4)} jobs (W)",
         src, section=sec)
    for name, v, cores in (("half", mean["half"], 16), ("full", mean["full"], 16), ("rank4", r4.mean(), 4)):
        cite(f"rq1.power_per_core.{name}", v / cores,
             f"Protocol comparison: {name} mean per-rank power / cores per rank (W per core)", src,
             fmt="{:.2f}", section=sec)


EAR_SCREEN = {  # column -> (key, table label); power totals are the outcome, so not screened
    "ear_cpufreq_khz": ("cpufreq", "CPU frequency"),
    "ear_imcfreq_khz": ("imcfreq", "Memory-controller frequency"),
    "ear_cpi": ("cpi", "Cycles per instruction"),
    "ear_ipc": ("ipc", "Instructions per cycle"),
    "ear_tpi": ("tpi", "Memory transactions per instruction"),
    "ear_mem_gbs": ("mem_gbs", "Memory bandwidth"),
    "ear_io_mbs": ("io_mbs", "I/O rate"),
    "ear_cpu_gflops": ("gflops", "CPU GFLOPS"),
    "ear_cpu_util": ("cpu_util", "CPU utilisation"),
    "ear_l1_mpi": ("l1_mpi", "L1 misses per instruction"),
    "ear_l2_mpi": ("l2_mpi", "L2 misses per instruction"),
    "ear_l3_mpi": ("l3_mpi", "L3 misses per instruction"),
    "ear_dram_power_w": ("dram_power", "DRAM power"),
    "ear_temp_mean_c": ("temp", "CPU temperature"),
}


def eta2(y: pd.Series, g: pd.Series) -> float:
    """Share of the variance of y between the groups g (one-way ANOVA eta squared)."""
    m = y.mean()
    return float(((y.groupby(g).transform("mean") - m) ** 2).sum() / ((y - m) ** 2).sum())


def cite_ear_screen() -> None:
    """Every EAR covariate screened the same way on the filtering training jobs: variation,
    correlation with per-task power and with log runtime per character, and the share of its
    variance that lies between corpora. Also the between-corpus share of power itself."""
    sec = SECTIONS[7]
    stage = STAGES["hf"]
    src = "data/df_train_hf_ear.csv + data/df_energy_hf.csv"
    d = load_stage_data(stage, DATA / "df_train_hf_ear.csv", paths.DATA / stage.energy_csv)
    d["power"] = job_power(d)
    rows, flat = [], []
    for col, (key, lab) in EAR_SCREEN.items():
        x = d[col]
        cv = x.std() / abs(x.mean()) if x.mean() else 0.0
        if x.std() == 0 or cv < 0.01:
            flat.append(lab)
            continue
        r_p, r_rt, e2 = x.corr(d["power"]), x.corr(d["log_rt_per_char"]), eta2(x, d["corpus"])
        rows.append({"Covariate": lab, "CV (%)": 100 * cv, "r power": f"{r_p:.2f}", "r runtime": f"{r_rt:.2f}",
                     "Between corpora (%)": 100 * e2})
        k = f"ear.hf.{key}"
        cite(f"{k}.cv", 100 * cv, f"Filtering training jobs: CV of {lab} over jobs (%)", f"{src} ({col})", section=sec)
        cite(f"{k}.r_power", r_p, f"Filtering training jobs: Pearson r of {lab} with per-task power",
             f"{src} ({col}, job_power)", fmt="{:.2f}", section=sec)
        cite(f"{k}.r_rt", r_rt, f"Filtering training jobs: Pearson r of {lab} with log runtime per character",
             f"{src} ({col}, log_rt_per_char)", fmt="{:.2f}", section=sec)
        cite(f"{k}.eta2", 100 * e2, f"Filtering training jobs: share of the variance of {lab} between corpora (%)",
             f"{src} ({col} by corpus)", fmt="{:.0f}", section=sec)
    t = pd.DataFrame(rows).set_index("Covariate")
    cite("ear.hf.n_screened", len(EAR_SCREEN), "EAR covariates screened", src, fmt="{:d}", section=sec)
    cite("ear.hf.n_flat", len(flat), "EAR covariates constant over the filtering jobs (CV < 1%)", src,
         fmt="{:d}", section=sec)
    r_abs = t["r power"].astype(float).abs()
    cite("ear.hf.max_abs_r_power", r_abs.max(),
         f"Filtering training jobs: largest |r| of any EAR covariate with per-task power "
         f"({r_abs.idxmax()})", src, fmt="{:.2f}", section=sec)
    write_table(t, "ear_covariates_hf",
                f"EAR covariates over the {len(d)} full-scale filtering training jobs: variation, Pearson correlation "
                f"with per-task power ({int(d['power'].notna().sum())} jobs with measured energy) and with log "
                "runtime per character, and the share of variance between corpora.",
                notes=("Per-job values are task-time-weighted means over EAR's per-rank records. "
                       f"Constant over these jobs and omitted: {', '.join(flat)}."),
                float_fmt="{:.1f}")
    for st in ("hf", "sn"):
        stg = STAGES[st]
        df = load_stage_data(stg, paths.DATA / stg.data_csv, paths.DATA / stg.energy_csv)
        P = job_power(df)
        cite(f"power.{st}.eta2_corpus", 100 * eta2(P, df.loc[P.index, "corpus"]),
             f"{STAGE_LABEL[st]}: share of per-task power variance between corpora (%)",
             f"data/{stg.data_csv} + data/{stg.energy_csv} (job_power by corpus)", fmt="{:.0f}", section=SECTIONS[8])
        if st == "sn":
            cite("power.sn.eta2_form", 100 * eta2(P, df.loc[P.index, "normalization_form"]),
                 f"{STAGE_LABEL[st]}: share of per-task power variance between normalisation forms (%)",
                 f"data/{stg.data_csv} + data/{stg.energy_csv} (job_power by normalization_form)", fmt="{:.0f}",
                 section=SECTIONS[8])
            pc = P.groupby(df.loc[P.index, "corpus"]).mean()
            cite("power.sn.corpus_mean_min", pc.min(), f"{STAGE_LABEL[st]}: lowest per-corpus mean power "
                 f"({short_corpus(pc.idxmin())}) (W)", f"data/{stg.data_csv} + data/{stg.energy_csv}", section=SECTIONS[8])
            cite("power.sn.corpus_mean_max", pc.max(), f"{STAGE_LABEL[st]}: highest per-corpus mean power "
                 f"({short_corpus(pc.idxmax())}) (W)", f"data/{stg.data_csv} + data/{stg.energy_csv}", section=SECTIONS[8])


DOLMA_TB = 200  # Dolma input size; at 1 byte per character (close for mostly-ASCII English)


def cite_scale(probe_pct_hf: pd.Series, study_kwh: float) -> None:
    """Filtering energy intensity per corpus, scaled to one pass over Dolma.

    Intensity: per job with measured energy, energy (Wh) / the characters that job read
    (total_chars, 10^9), averaged per corpus. The job's own character count is used, not
    Table I: the measured stories jobs read a 4.68e9-character version of the corpus.
    """
    sec = SECTIONS[6]
    stage = STAGES["hf"]
    e = load_stage_data(stage, paths.DATA / stage.data_csv, paths.DATA / stage.energy_csv).dropna(subset=["energy_kj_measured"])
    src = (f"data/{stage.data_csv} + data/{stage.energy_csv} (training jobs with measured energy; energy_kj_measured / 3.6 "
           "/ (total_chars / 1e9), mean per corpus)")
    wh_g = (e["energy_kj_measured"] / 3.6 / (e["total_chars"] / 1e9)).groupby(e["corpus"]).mean()
    wh_g = wh_g.sort_index(key=by_corpus)
    lo, hi, mid = wh_g.min(), wh_g.max(), wh_g.median()
    cite("energy.hf.wh_per_gchar_n_jobs", len(e), "Heuristic filtering: full-scale training jobs with measured "
         "energy", src, fmt="{:d}", section=sec)
    for c, v in wh_g.items():
        cite(f"energy.hf.wh_per_gchar.{short_corpus(c)}", v,
             f"Heuristic filtering, {c}: mean measured energy per 10^9 characters (Wh)", src, section=sec)
    cite("energy.hf.wh_per_gchar_min", lo, f"Heuristic filtering: lowest corpus energy intensity ({wh_g.idxmin()}) "
         "(Wh per 10^9 characters)", src, section=sec)
    cite("energy.hf.wh_per_gchar_min_corpus", display_corpus(wh_g.idxmin()), "Corpus with the lowest filtering "
         "energy intensity", src, section=sec)
    cite("energy.hf.wh_per_gchar_max", hi, f"Heuristic filtering: highest corpus energy intensity ({wh_g.idxmax()}) "
         "(Wh per 10^9 characters)", src, section=sec)
    cite("energy.hf.wh_per_gchar_max_corpus", display_corpus(wh_g.idxmax()), "Corpus with the highest filtering "
         "energy intensity", src, section=sec)
    cite("energy.hf.wh_per_gchar_median", mid, "Heuristic filtering: median corpus energy intensity "
         "(Wh per 10^9 characters)", src, section=sec)

    gchar = DOLMA_TB * 1e12 / 1e9
    cite("scale.dolma.tb", DOLMA_TB, "Dolma input size (TB)", "constant DOLMA_TB", fmt="{:d}", section=sec)
    cite("scale.dolma.gchar", int(gchar), "Dolma input size at 1 byte per character (10^9 characters)",
         "DOLMA_TB x 10^12 / 10^9", fmt="{:d}", section=sec)
    mwh = {k: v * gchar / 1e6 for k, v in (("min", lo), ("max", hi), ("median", mid))}
    for k, v in mwh.items():
        cite(f"scale.dolma.mwh_{k}", v, f"One filtering pass over Dolma at the {k} corpus intensity (MWh)",
             f"energy.hf.wh_per_gchar_{k} x scale.dolma.gchar / 10^6", section=sec)
    for k, v in mwh.items():  # MWh x g/kWh = kg; / 1000 = t
        cite(f"scale.dolma.co2e_t_{k}", v * GRID_G_CO2E_PER_KWH / 1000,
             f"One filtering pass over Dolma at the {k} corpus intensity, emissions at the EU-average grid "
             "intensity (t CO2e)", f"scale.dolma.mwh_{k} x GRID_G_CO2E_PER_KWH / 1000", section=sec)
    pmin, pmax = probe_pct_hf.min() / 100, probe_pct_hf.max() / 100
    cite("scale.dolma.probe_mwh_min", pmin * mwh["min"],
         "Probe set for one Dolma filtering pass, lower end: lowest probe-set energy share x lowest corpus "
         "intensity; with _max the full range of the product (MWh)",
         "min(energy.hf.probe_set_pct_range) x scale.dolma.mwh_min", fmt="{:.2f}", section=sec)
    cite("scale.dolma.probe_mwh_max", pmax * mwh["max"],
         "Probe set for one Dolma filtering pass, upper end: highest probe-set energy share x highest corpus "
         "intensity; with _min the full range of the product (MWh)",
         "max(energy.hf.probe_set_pct_range) x scale.dolma.mwh_max", fmt="{:.2f}", section=sec)
    for k, v in (("min", hi), ("max", lo), ("median", mid)):
        cite(f"scale.breakeven_gchar_{k}", study_kwh * 1000 / v,
             f"Rerun size whose filtering energy equals this study's total energy, {k} "
             f"(at the {'highest' if k == 'min' else 'lowest' if k == 'max' else 'median'} corpus intensity) "
             "(10^9 characters)", "study.total_kwh x 1000 / energy.hf.wh_per_gchar_*", fmt="{:.0f}", section=sec)


# RQ1 protocol pilot: within-rank CV of EAR loop power. Raw EAR loop samples were not
# retained; the per-run values are read off the figure "Within-rank CV of loop power (avg
# across ranks)" produced from the pilot runs (paper/sources/rq1_pilot_within_rank_cv.png).
# One point per pilot run
# (three per protocol) = that run's within-rank CV averaged over its ranks.
RQ1_PILOT_SOURCE = ("input constant: RQ1 protocol pilot, read off the pilot figure "
                    "(paper/sources/rq1_pilot_within_rank_cv.png); raw samples not retained")
RQ1_PILOT_CV = {  # protocol -> (label, per-run mean within-rank CV, read from the figure)
    "one_rank": ("one 16-core rank per job", [0.117, 0.219, 0.395]),
    "half": ("half node, 4 x 16-core ranks", [0.054, 0.055, 0.066]),
    "full": ("full node, 8 x 16-core ranks", [0.071, 0.090, 0.091]),
    "rank4": ("full node, 32 x 4-core ranks", [0.121, 0.179, 0.270]),
}


def cite_rq1_pilot() -> None:
    sec = SECTIONS[8]
    for key, (label, runs) in RQ1_PILOT_CV.items():
        lo, hi = 100 * min(runs), 100 * max(runs)
        cite(f"rq1.cv.{key}", f"{lo:.0f}–{hi:.0f}",
             f"Protocol pilot, {label}: within-rank CV of EAR loop power (SD / mean of a rank's periodic power "
             f"samples over its run), averaged over the run's ranks; range over the {len(runs)} pilot runs (%)",
             RQ1_PILOT_SOURCE, section=sec)
        cite(f"rq1.cv.{key}_n_runs", len(runs), f"Protocol pilot, {label}: runs", RQ1_PILOT_SOURCE,
             fmt="{:d}", section=sec)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _style()
    bench = {st: load_benchmark(st) for st in ("hf", "sn")}
    table_zero_shot(bench)
    table_per_corpus(bench)
    table_corpus_coverage(bench)
    table_hw_share()
    table_calibration()
    table_convergence(bench)
    table_prior_sensitivity()
    table_insample_mape()
    cite_intercepts()
    cite_quoted(bench)
    cite_anchoring()
    cite_campaign()
    probe_pct = cite_probe_energy()
    study_kwh = cite_study_energy()
    cite_scale(probe_pct["hf"], study_kwh)
    cite_ear_temperature()
    cite_power()
    cite_rq1_pilot()
    cite_ear_screen()
    fig_zero_shot_heatmap(bench)
    fig_hw_share()
    fig_pit()
    fig_probe_size()
    write_numbers(bench)
    write_numbers_tex()
    check_numbers()
    print(f"wrote {len(list(OUT.iterdir()))} files to {OUT} ({len(NUMBERS)} cited numbers)")


if __name__ == "__main__":
    main()
