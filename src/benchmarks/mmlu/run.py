"""MMLU implementation: all ``mmlu-*`` eval_names pooled into one benchmark."""
from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.runner import run_one
from experiment_config import CONFIG, apply_overrides

DATASET_KEY = "mmlu"

DEFAULT_OVERRIDES = {
    "active_dataset": DATASET_KEY,
    # Pool all subjects. Change this in the notebook config cell to restrict it.
    "datasets.mmlu.eval_prefixes": ("mmlu-",),
}


def run(overrides: dict | None = None, n: int | None = None):
    cfg = apply_overrides(deepcopy(CONFIG), {**DEFAULT_OVERRIDES, **(overrides or {})})
    return run_one(cfg, DATASET_KEY, n=n)


if __name__ == "__main__":
    run()
