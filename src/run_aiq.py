"""
run_aiq.py -- one command: RouterBench GSM8K -> AIQ table + Pareto graph.

    python src/run_aiq.py

Compares exactly two methods: the JEPA cascade and RouteLLM (BERT router).
Writes only the two requested result artifacts:

    results/aiq_table.csv       every threshold/setting, both methods
    results/aiq_table.md        same table, with the AIQ summary
    results/cost_accuracy_pareto.png
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from aiq import method_summary
from jepa_cascade import build_escalation_scores, sweep as jepa_sweep
from routellm_baseline import load_router, strong_win_rates, sweep as routellm_sweep
from routerbench_gsm8k import (
    ALT_LLM, LLM, SLM, DEFAULT_DATA, load_gsm8k, setup_notes,
)


def write_table(rows, summary, path_csv, path_md, header_note):
    cols = ["method", "threshold", "cost_usd", "cost_normalized", "accuracy", "escalated_fraction"]
    with open(path_csv, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) for c in cols) + "\n")

    lines = ["# AIQ table", "", header_note.rstrip(), "", "## AIQ (area under cost-accuracy Pareto frontier)", ""]
    lines.append("| method | AIQ | frontier points |")
    lines.append("|---|---:|---:|")
    for name, s in summary.items():
        lines.append(f"| {name} | {s['aiq']:.4f} | {s['n_frontier']} |")
    lines += ["", "## All thresholds", ""]
    lines.append("| method | threshold | cost $/query | cost (LLM=1) | accuracy | escalated |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        lines.append(
            f"| {r['method']} | {r['threshold']:.3f} | {r['cost_usd']:.6f} | "
            f"{r['cost_normalized']:.4f} | {r['accuracy']:.4f} | {r['escalated_fraction']:.3f} |"
        )
    with open(path_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def make_plot(sweeps, summary, d, path):
    colors = {"RouteLLM": "#1f77b4", "JEPA cascade": "#d95f02"}
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    for name, (cost, acc, _) in sweeps.items():
        fc, fa = summary[name]["frontier_cost"], summary[name]["frontier_acc"]
        ax.plot(fc, fa, "-", color=colors[name], lw=2.2,
                label=f"{name} frontier (AIQ {summary[name]['aiq']:.3f})")
        ax.plot(cost, acc, "o" if name == "RouteLLM" else "s", ms=5.5,
                color=colors[name], alpha=0.75, label=f"{name} thresholds")

    ax.plot([d["cost_slm"].mean()], [d["q_slm"].mean()], "*", ms=16,
            color="#2ca02c", label=f"SLM only ({SLM})")
    ax.plot([d["cost_llm"].mean()], [d["q_llm"].mean()], "*", ms=16,
            color="#d62728", label=f"LLM only ({d['llm']})")

    ax.set_xscale("log")
    ax.set_xlabel("mean cost per query (USD, log scale)")
    ax.set_ylabel("accuracy (mean RouterBench grader score)")
    ax.set_title(f"Cost-accuracy Pareto frontier — RouterBench GSM8K\n"
                 f"SLM {SLM}  vs  LLM {d['llm']}")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description="JEPA cascade vs RouteLLM on RouterBench GSM8K")
    p.add_argument("--data", default=DEFAULT_DATA)
    p.add_argument("--llm", choices=[LLM, ALT_LLM], default=LLM)
    p.add_argument("--router-ckpt", default=None,
                   help="local RouteLLM BERT checkpoint (default: data/bert_gpt4_augmented)")
    p.add_argument("--out-dir", default=os.path.join(HERE, "..", "results"))
    p.add_argument("--epochs", type=int, default=12, help="JEPA stage-1 epochs")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--n-thresholds", type=int, default=21)
    p.add_argument("--quick", action="store_true", help="first 600 rows, for a smoke run")
    a = p.parse_args(argv)

    out = os.path.abspath(a.out_dir)
    os.makedirs(out, exist_ok=True)

    print("Loading RouterBench GSM8K ...", flush=True)
    d = load_gsm8k(a.data, llm=a.llm, n=600 if a.quick else None)
    notes = setup_notes(d)
    print(notes, flush=True)

    th = np.linspace(0.0, 1.0, a.n_thresholds)

    print("Scoring prompts with RouteLLM BERT router ...", flush=True)
    router = load_router(a.router_ckpt) if a.router_ckpt else load_router()
    rl_scores = strong_win_rates(router, d["query_texts"])
    rl = routellm_sweep(rl_scores, d, th)

    print("Fitting JEPA world model + cross-fitted heads ...", flush=True)
    jepa_scores, info = build_escalation_scores(d, epochs=a.epochs,
                                                n_folds=a.n_folds, verbose=True)
    print(f"  JEPA stage-1 loss {info['stage1_loss']:.4f}", flush=True)
    je = jepa_sweep(jepa_scores, d, th)

    sweeps = {"RouteLLM": rl, "JEPA cascade": je}
    cost_hi = float(d["cost_llm"].mean())
    summary = {k: method_summary(v[0], v[1], cost_hi) for k, v in sweeps.items()}

    rows = []
    for name, (cost, acc, rate) in sweeps.items():
        for t, c, q, r in zip(th, cost, acc, rate):
            rows.append(dict(method=name, threshold=float(t), cost_usd=float(c),
                             cost_normalized=float(c / cost_hi), accuracy=float(q),
                             escalated_fraction=float(r)))

    csv = os.path.join(out, "aiq_table.csv")
    md = os.path.join(out, "aiq_table.md")
    png = os.path.join(out, "cost_accuracy_pareto.png")
    write_table(rows, summary, csv, md, notes)
    make_plot(sweeps, summary, d, png)

    with open(os.path.join(out, "setup_notes.txt"), "w", encoding="utf-8") as f:
        f.write(notes)
    print("\nAIQ:", {k: round(v["aiq"], 4) for k, v in summary.items()}, flush=True)
    print("wrote", csv, md, png, flush=True)


if __name__ == "__main__":
    main()
