"""Column names shared by every stage, and the benchmark's condition labels.

A job table (one row per pipeline job) needs at least CORPUS, CHARS, RUNTIME
and TARGET = log(RUNTIME / CHARS); ENERGY is optional (NaN where unmeasured).
Stage-specific design columns (ALPHA, FORM_IDX, ...) are declared by the stage.
"""

CORPUS   = "corpus"
TARGET   = "log_rt_per_char"
CHARS    = "total_chars"
RUNTIME  = "runtime_s"
ENERGY   = "energy_kj_measured"
FORM     = "normalization_form"
FORM_IDX = "form_idx"
ALPHA    = "alpha_cfg"
CONFIG   = "config"

ZERO_SHOT = "zero_shot"
ANCHORED  = "anchored"
# Energy-only variants of the anchored fold: same runtime draws, different power term
ANCHORED_PROBE_POWER  = "anchored_probe_power"   # held-out corpus's probe EAR power
ANCHORED_ORACLE_POWER = "anchored_oracle_power"  # held-out corpus's measured power (oracle)
PROBE_POWER = "probe_power_w"
