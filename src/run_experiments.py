"""
run_experiments.py -- CLI driver.

    python src/run_experiments.py --quick                 # ~10 min on a laptop CPU
    python src/run_experiments.py --quick --only C1 C7    # selected experiments
    python src/run_experiments.py                         # full presets
    python src/run_experiments.py --quick --figures       # also write figures/
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import experiments as X

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small presets, for a laptop")
    ap.add_argument("--only", nargs="*", default=None,
                    help="subset of C1 C2 C3 C4 C5 C6 C7 C8 C9 C10")
    ap.add_argument("--out", default=str(ROOT / "results"),
                    help="output directory (default: <repo>/results)")
    ap.add_argument("--figures", action="store_true", help="render figures too")
    ap.add_argument("--name", default=None, help="results file stem")
    args = ap.parse_args()

    preset = "quick" if args.quick else "full"
    t0 = time.time()
    res = X.run_all(preset=preset, only=args.only)

    # One concrete, reproducible JEPA embedding for the README walkthrough.
    if args.only is None or "C1" in args.only:
        import embedding_walkthrough as EW
        res["embedding_example"] = EW.build_example(preset=preset)

    os.makedirs(args.out, exist_ok=True)
    stem = args.name or preset
    path = os.path.join(args.out, f"{stem}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(f"\nwrote {path}  ({round(time.time() - t0, 1)} s total)")

    if args.figures:
        import plots
        made = plots.make_all(res, os.path.join(args.out, "figures"))
        print("figures:", *made, sep="\n  ")

    # console summary of the headline
    if "C1" in res:
        t = res["C1"]["table"]
        print("\nC1 utility ranking")
        for k in sorted(t, key=lambda k: -t[k]["utility"]):
            print(f"  {t[k].get('label', k):30s} {t[k]['utility']:.3f}  "
                  f"Q={t[k]['quality']:.3f} C={t[k]['cost']:.2f}")
        d = res["C1"]["paired_diff"]
        print(f"\nJEPA minus {res['C1']['paired_vs']}: {d['mean']:+.3f} "
              f"[{d['lo']:+.3f}, {d['hi']:+.3f}] (95% paired bootstrap)")
    if "C8" in res:
        print("\nC8 win / tie / loss vs published cascades")
        for k, v in res["C8"]["win_tie_loss"].items():
            print(f"  {k:18s} {v['win']:2d} / {v['tie']:2d} / {v['loss']:2d}")
    if "C9" in res:
        print("\nC9 per-category JEPA utility (headline setting)")
        cats = {}
        for r in res["C9"]["rows"]:
            if r["method"] == "jepa_delta" and r["h"] == 1.5 and r["k"] == 0.9:
                cats[r["category"]] = r["utility"]
        for k, v in cats.items():
            print(f"  {k:15s} {v:.3f}")
    if "C10" in res:
        print("\nC10 best VAL-selected configuration per method")
        for r in res["C10"]["rows"]:
            if r.get("is_best"):
                print(f"  {r['method']:20s} {r['config']:20s} test={r['test_utility']:.3f}")


if __name__ == "__main__":
    main()
