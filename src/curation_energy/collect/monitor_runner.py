"""
Background entry point launched by `curation-energy experiments submit` after each sbatch submission.

Invoked as:
    python -m curation_energy.collect.monitor_runner EXP_PATH DB_PATH USERNAME
"""

import logging
import sys
from pathlib import Path


def main():
    if len(sys.argv) != 4:
        print("usage: monitor_runner.py EXP_PATH DB_PATH USERNAME", file=sys.stderr)
        sys.exit(1)

    exp_path, db_path, username = sys.argv[1], sys.argv[2], sys.argv[3]

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        filename=str(Path(exp_path) / "ear_monitor.log"),
        filemode="a",
    )

    # ear_monitor.py is not part of this repo; see CE_EAR_MONITOR_DIR in collect/settings.py
    from curation_energy.collect.settings import EAR_MONITOR_DIR
    sys.path.insert(0, str(EAR_MONITOR_DIR))

    try:
        from ear_monitor import ExperimentMonitor  # noqa: E402

        ExperimentMonitor(
            experiment_path=exp_path,
            username=username,
            db_path=db_path,
        ).start()
    except Exception:
        logging.exception("monitor crashed")


if __name__ == "__main__":
    main()
