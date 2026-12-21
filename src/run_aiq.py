"""
run_aiq.py -- backwards-compatible GSM8K entry point.

    python src/run_aiq.py

Now delegates to the same configurable core as every other benchmark. The
canonical artifacts are written to ``results/gsm8k/``; copies are also placed in
``results/`` so older paths keep working. Change any setting in
``src/experiment_config.py`` or pass ``--overrides overrides.json``.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from copy import deepcopy
from pathlib import Path

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.runner import run_one
from experiment_config import ALT_LLM, CONFIG, DATA_DIR, LLM, apply_overrides

KEY = "gsm8k"
FILES = ("aiq_table.csv", "aiq_table.md", "cost_accuracy_pareto.png",
         "setup_notes.txt", "config.json", "jepa_info.json")


def _load_json(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("overrides JSON must be an object of dotted-key -> value")
    return data


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="JEPA cascade vs RouteLLM on RouterBench GSM8K")
    p.add_argument("--data", default=str(DATA_DIR / "routerbench_5shot.pkl"),
                   help="RouterBench-format pickle (default: exact 5-shot file)")
    p.add_argument("--llm", choices=[LLM, ALT_LLM], default=LLM)
    p.add_argument("--router-ckpt", default=None,
                   help="local RouteLLM BERT checkpoint")
    p.add_argument("--out-dir", default=str(SRC.parent / "results"))
    p.add_argument("--epochs", type=int, default=None, help="JEPA stage-1 epochs")
    p.add_argument("--n-folds", type=int, default=None)
    p.add_argument("--n-thresholds", type=int, default=None)
    p.add_argument("--answer-mode", choices=["slm", "none", "llm"], default=None,
                   help="slm=deployable cascade, none=query-only, llm=diagnostic")
    p.add_argument("--overrides", help="JSON file of dotted config overrides")
    p.add_argument("--quick", action="store_true", help="first 600 rows, for a smoke run")
    a = p.parse_args(argv)

    overrides = _load_json(a.overrides) if a.overrides else {}
    overrides.update({
        "active_dataset": KEY,
        "datasets.gsm8k.data_file": a.data,
        "datasets.gsm8k.llm": a.llm,
        "results_dir": a.out_dir,
    })
    if a.router_ckpt:
        overrides["router.checkpoint"] = a.router_ckpt
    if a.epochs is not None:
        overrides["jepa.stage1_epochs"] = a.epochs
    if a.n_folds is not None:
        overrides["jepa.n_folds"] = a.n_folds
    if a.n_thresholds is not None:
        overrides["router.n_thresholds"] = a.n_thresholds
    if a.answer_mode is not None:
        overrides["jepa.answer_mode"] = a.answer_mode

    cfg = apply_overrides(deepcopy(CONFIG), overrides)
    res = run_one(cfg, KEY, n=600 if a.quick else None)

    # Keep the historical results/*.csv|md|png paths valid.
    out_root = Path(a.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        src = Path(res["out"]) / name
        if src.exists():
            shutil.copy2(src, out_root / name)
    print("legacy copies written to", out_root, flush=True)


if __name__ == "__main__":
    main()
