#!/usr/bin/env python3
"""Validate an exact external benchmark pickle before running its notebook.

    python scripts/validate_external_data.py humaneval
    python scripts/validate_external_data.py ifeval --path my_file.pkl

The file must use the RouterBench schema and the exact eval_name selector
configured in src/experiment_config.py.
"""
from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd

from core.routerbench_data import resolve_path
from experiment_config import CONFIG, selector_mask

EXTERNAL = ("humaneval", "ifeval", "creative_writing")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=EXTERNAL)
    p.add_argument("--path", help="override the configured data_file")
    a = p.parse_args()

    cfg = deepcopy(CONFIG)
    spec = cfg.dataset(a.dataset)
    path = Path(a.path).resolve() if a.path else resolve_path(spec, cfg.data_dir)
    if not path.exists():
        raise SystemExit(f"MISSING: {path}\nExpected columns are listed in src/benchmarks/{a.dataset}/README.md")

    df = pd.read_pickle(path)
    if "eval_name" not in df.columns:
        raise SystemExit(f"INVALID: {path} has no 'eval_name' column")
    mask = selector_mask(spec, df["eval_name"].to_numpy())
    g = df[mask]
    if g.empty:
        sample = sorted({str(x) for x in df["eval_name"].astype(str).unique()})[:20]
        raise SystemExit(
            f"INVALID: no rows matched {spec.eval_names} / {spec.eval_prefixes} / "
            f"{spec.eval_regex!r}. Found: {sample}"
        )

    required = [
        "sample_id", "prompt", "oracle_model_to_route_to", spec.slm, spec.llm,
        f"{spec.slm}|model_response", f"{spec.llm}|model_response",
        f"{spec.slm}|total_cost", f"{spec.llm}|total_cost",
    ]
    missing = [c for c in required if c not in g.columns]
    if missing:
        raise SystemExit(f"INVALID: missing columns {missing}")

    for col in (spec.slm, spec.llm):
        vals = pd.to_numeric(g[col], errors="coerce").to_numpy(float)
        if not np.isfinite(vals).all():
            raise SystemExit(f"INVALID: non-finite scores in {col!r}")
        if vals.min() < 0 or vals.max() > 1:
            print(f"WARNING: {col!r} is outside [0, 1]; scores should be mean grader scores")

    print(f"OK: {path}")
    print(f"  matched rows: {len(g)} / {len(df)}")
    print(f"  eval_names: {sorted({str(x) for x in g['eval_name'].astype(str).unique()})[:10]}")
    print(f"  mean scores: {spec.slm}={g[spec.slm].astype(float).mean():.4f}  "
          f"{spec.llm}={g[spec.llm].astype(float).mean():.4f}")
    print(f"Next: python src/benchmarks/{a.dataset}/run.py")


if __name__ == "__main__":
    main()
