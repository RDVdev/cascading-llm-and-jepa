"""GSM8K implementation: thin, dataset-specific entry point.

All modelling choices live in ``src/experiment_config.py``. This folder exists
so each benchmark has its own runnable implementation and notebook.
"""
from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.runner import run_one
from experiment_config import CONFIG, apply_overrides

DATASET_KEY = "gsm8k"

# Task-specific defaults; anything here can be overridden by the notebook cell
# or by --overrides in run_all.py.
DEFAULT_OVERRIDES = {
    "active_dataset": DATASET_KEY,
}


def run(overrides: dict | None = None, n: int | None = None):
    cfg = apply_overrides(deepcopy(CONFIG), {**DEFAULT_OVERRIDES, **(overrides or {})})
    return run_one(cfg, DATASET_KEY, n=n)


if __name__ == "__main__":
    run()
