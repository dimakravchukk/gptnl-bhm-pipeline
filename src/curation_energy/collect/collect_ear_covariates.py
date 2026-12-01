"""Collect EAR covariates into one CSV row per run (probe and full-scale).

Runs on Snellius with plain Python (standard library only):

    curation-energy collect-ear --experiments ~/experiments -o ear_covariates.csv

Walks <experiments>/<stage>/<corpus_dir>/<config>__<hw>__r<rep>/output/logs/emission/
ear_db_*_apps.csv with fixed-depth globs (no recursive crawl of output shards).

Rows below MIN_TASK_POWER_W are dropped, as in the energy loaders. Each covariate
is the TIME_SEC-weighted mean over the remaining EAR app rows (one per task); temperatures
also get a max. Join keys: stage, corpus_dir, config, hw, rep.
"""

import argparse
import csv
import glob
import os
import re

from curation_energy.collect.settings import EXPERIMENTS_DIR

MIN_TASK_POWER_W = 50.0 / 8
RUN_RE = re.compile(r"^(?P<config>.+)__(?P<hw>[^_]+_[^_]+_[^_]+)__r(?P<rep>\d+)$")

# Time-weighted means of these EAR app columns
MEAN_COLS = {
    "AVG_CPUFREQ_KHZ": "cpufreq_khz",
    "AVG_IMCFREQ_KHZ": "imcfreq_khz",
    "CPI": "cpi",
    "TPI": "tpi",
    "MEM_GBS": "mem_gbs",
    "IO_MBS": "io_mbs",
    "DC_NODE_POWER_W": "dc_power_w",
    "PCK_POWER_W": "pck_power_w",
    "DRAM_POWER_W": "dram_power_w",
    "CPU_GFLOPS": "cpu_gflops",
    "CPU_UTIL": "cpu_util",
    "NODEMGR_DC_NODE_POWER_W": "nodemgr_dc_power_w",
}
TEMP_COLS = ["TEMP0", "TEMP1", "TEMP2", "TEMP3"]  # 0 = no sensor on that socket

FIELDS = (["stage", "corpus_dir", "config", "hw", "rep", "run_path",
           "n_ear_rows", "n_ear_dropped", "ear_time_s", "nodes", "n_nodes",
           "job_start_epoch", "job_end_epoch"]
          + [f"ear_{v}" for v in MEAN_COLS.values()]
          + ["ear_temp_mean_c", "ear_temp_max_c", "ear_temp_spread_c",
             "ear_l1_mpi", "ear_l2_mpi", "ear_l3_mpi", "ear_ipc"])


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def wmean(rows, col):
    num = den = 0.0
    for r in rows:
        v, w = f(r.get(col)), f(r["TIME_SEC"])
        if v is None or w is None:
            continue
        num += v * w
        den += w
    return num / den if den else ""


def summarise(rows):
    valid = [r for r in rows if (f(r.get("DC_NODE_POWER_W")) or 0) >= MIN_TASK_POWER_W
             and f(r.get("TIME_SEC"))]
    out = {"n_ear_rows": len(valid), "n_ear_dropped": len(rows) - len(valid)}
    if not valid:
        return out
    nodes = sorted({r.get("NODENAME", "") for r in valid})
    starts = [f(r.get("JOB_START_TIME")) for r in valid]
    ends = [f(r.get("JOB_END_TIME")) for r in valid]
    out.update({
        "ear_time_s": sum(f(r["TIME_SEC"]) for r in valid),
        "nodes": "|".join(nodes),
        "n_nodes": len(nodes),
        "job_start_epoch": min((s for s in starts if s), default=""),
        "job_end_epoch": max((e for e in ends if e), default=""),
    })
    for col, name in MEAN_COLS.items():
        out[f"ear_{name}"] = wmean(valid, col)

    # Per-row socket temperature: mean and spread over sockets with a reading
    t_num = t_den = 0.0
    t_max, spreads = None, []
    for r in valid:
        ts = [t for t in (f(r.get(c)) for c in TEMP_COLS) if t]
        if not ts:
            continue
        w = f(r["TIME_SEC"])
        t_num += sum(ts) / len(ts) * w
        t_den += w
        t_max = max(ts) if t_max is None else max(t_max, *ts)
        spreads.append(max(ts) - min(ts))
    out["ear_temp_mean_c"] = t_num / t_den if t_den else ""
    out["ear_temp_max_c"] = t_max if t_max is not None else ""
    out["ear_temp_spread_c"] = sum(spreads) / len(spreads) if spreads else ""

    # Rates from summed counters (ratio of sums, not mean of ratios)
    def total(col):
        return sum(f(r.get(col)) or 0 for r in valid)
    ins, cyc = total("INSTRUCTIONS"), total("CYCLES")
    for lvl in ("L1", "L2", "L3"):
        out[f"ear_{lvl.lower()}_mpi"] = total(f"{lvl}_MISSES") / ins if ins else ""
    out["ear_ipc"] = ins / cyc if cyc else ""
    return out


def collect(experiments):
    out = []
    for run in sorted(glob.glob(os.path.join(experiments, "*", "*", "*__r[0-9]*"))):
        stage, corpus_dir, name = os.path.relpath(run, experiments).split(os.sep)
        m = RUN_RE.match(name)
        if not m:
            continue
        files = glob.glob(os.path.join(run, "output", "logs", "emission", "ear_db_*_apps.csv"))
        rows = []
        for p in files:
            with open(p, newline="") as fh:
                rows += list(csv.DictReader(fh, delimiter=";"))
        out.append({"stage": stage, "corpus_dir": corpus_dir, "config": m["config"],
                    "hw": m["hw"], "rep": int(m["rep"]), "run_path": os.path.relpath(run, experiments),
                    **summarise(rows)})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", default=str(EXPERIMENTS_DIR))
    ap.add_argument("-o", "--out", required=True)
    args = ap.parse_args(argv)

    rows = collect(args.experiments)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    by = {}
    for r in rows:
        k = (r["stage"], "ok" if r.get("n_ear_rows") else "no_ear")
        by[k] = by.get(k, 0) + 1
    for (stage, st), n in sorted(by.items()):
        print(f"{stage:22s} {st:7s} {n}")
    n_temp = sum(1 for r in rows if r.get("ear_temp_mean_c") not in ("", None))
    print(f"{len(rows)} runs ({n_temp} with temperature) -> {args.out}")


if __name__ == "__main__":
    main()
