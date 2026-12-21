"""HumanEval implementation (exact benchmark, not a proxy task).

The public RouterBench pickle has no ``humaneval`` rows. Supply a
RouterBench-format pickle at ``data/routerbench_humaneval.pkl`` (see README in
this folder), then run this module or ``notebooks/humaneval.ipynb``.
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

DATASET_KEY = "humaneval"
EXPECTED_FILE = "data/routerbench_humaneval.pkl"

DEFAULT_OVERRIDES = {
    "active_dataset": DATASET_KEY,
}


def run(overrides: dict | None = None, n: int | None = None):
    cfg = apply_overrides(deepcopy(CONFIG), {**DEFAULT_OVERRIDES, **(overrides or {})})
    return run_one(cfg, DATASET_KEY, n=n)


if __name__ == "__main__":
    run()
