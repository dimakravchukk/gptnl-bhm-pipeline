"""Progress of `curation-energy anchoring` from its log.

    python scripts/anchoring_progress.py [results/anchoring/run_all.log]
    watch -n 20 python scripts/anchoring_progress.py      # refresh every 20 s
"""
import ast
import os
import re
import sys
import time

from curation_energy import paths

LOG = sys.argv[1] if len(sys.argv) > 1 else str(paths.RESULTS / "anchoring/run_all.log")
N_VARIANTS = 10                       # 5 per stage x 2 stages
VARIANT_RE = re.compile(r"^=== (\w+) (\S+): (\d+) probe runs, held out (\[.*\])")
MODELS_RE = re.compile(r"models=(\[.*\])")
STEP_RE = re.compile(r"^\[(.+?) \| (\w+) \| (.+?)\] rt_mape=")

variants = []                         # [stage, variant, n_held, models, steps_done]
for line in open(LOG, errors="ignore"):
    if m := VARIANT_RE.match(line):
        variants.append([m[1], m[2], len(ast.literal_eval(m[4])), None, 0, None])
    elif variants and (m := MODELS_RE.search(line)):
        variants[-1][3] = len(ast.literal_eval(m[1]))
    elif variants and (m := STEP_RE.match(line)):
        variants[-1][4] += 1
        variants[-1][5] = f"{m[1]} | {m[2]} | {m[3]}"

finished = sum(1 for _ in re.finditer(r"^wrote ", open(LOG).read(), re.M))
print(f"log: {LOG}  (last write {time.time() - os.path.getmtime(LOG):.0f} s ago)\n")
for i, (stage, name, n_held, n_models, done, last) in enumerate(variants):
    # each held-out corpus: zero-shot + anchored, every model
    total = n_held * 2 * (n_models or 0)
    state = "done" if i < finished else "running"
    bar = "#" * int(20 * done / total) if total else ""
    print(f"  {stage} {name:13s} {done:3d}/{total:<3d} [{bar:20s}] {state}")
    if state == "running" and last:
        print(f"      now: {last}")

print(f"\nbenchmark runs finished: {finished}/{N_VARIANTS}")
if "Traceback" in open(LOG, errors="ignore").read():
    print("!! the log contains a Traceback: open it to see the error")
elif finished == N_VARIANTS:
    print("all done: results in results/anchoring/anchoring_hf.csv and anchoring_sn.csv")
