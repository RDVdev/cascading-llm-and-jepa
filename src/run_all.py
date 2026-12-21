"""
run_all.py -- run every benchmark from the single CONFIG object.

    python src/run_all.py

GSM8K and MMLU are present in the public RouterBench pickle and run immediately.
HumanEval, IFEval and Creative Writing require exact external pickles (see
src/benchmarks/*/README.md); they are skipped with a message until supplied.

One cell in each notebook applies overrides to the same CONFIG. Equivalent CLI:

    python src/run_all.py --overrides overrides.json
"""
from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.runner import run_all
from experiment_config import CONFIG, apply_overrides


def _load_json(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("overrides JSON must be an object of dotted-key -> value")
    return data


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Run all five benchmarks from src/experiment_config.py")
    p.add_argument("--datasets", nargs="*", default=None, choices=list(CONFIG.dataset_order),
                   help="subset of benchmarks (default: all five)")
    p.add_argument("--overrides", help="JSON file of dotted config overrides")
    p.add_argument("--out-dir", default=None, help="results directory (default: results/)")
    p.add_argument("--quick", action="store_true", help="first 600 rows per dataset")
    p.add_argument("--fail-on-missing", action="store_true",
                   help="error instead of skipping absent external datasets")
    p.add_argument("--print-config", action="store_true",
                   help="print effective config as JSON and exit without training")
    a = p.parse_args(argv)

    overrides = _load_json(a.overrides) if a.overrides else {}
    if a.out_dir:
        overrides["results_dir"] = a.out_dir
    if a.fail_on_missing:
        overrides["skip_missing_datasets"] = False

    cfg = apply_overrides(deepcopy(CONFIG), overrides)
    if a.print_config:
        print(json.dumps(cfg.to_dict(), indent=2))
        return

    results = run_all(cfg, a.datasets, n=600 if a.quick else None)
    print("\nSummary:")
    for key, res in results.items():
        if res is None:
            print(f"  {key}: SKIPPED (external file absent)")
        else:
            aiq = {k: round(v["aiq"], 4) for k, v in res["summary"].items()}
            print(f"  {key}: {aiq} -> {res['out']}")


if __name__ == "__main__":
    main()
