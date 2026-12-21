"""
runner.py -- run one dataset or all five from the single CONFIG object.

Outputs for each dataset are written to results/<dataset_key>/:
  aiq_table.csv, aiq_table.md, cost_accuracy_pareto.png,
  setup_notes.txt, config.json
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core.aiq import method_summary
from core.jepa_pipeline import build_escalation_scores, sweep as jepa_sweep
from core.routerbench_data import load_dataset, resolve_path, setup_notes
from core.routellm_pipeline import load_router, strong_win_rates, sweep as routellm_sweep
from experiment_config import ExperimentConfig

COLS = ["method", "threshold", "cost_usd", "cost_normalized", "accuracy", "escalated_fraction"]
COLORS = {"RouteLLM": "#1f77b4", "JEPA cascade": "#d95f02"}


def _config_note(config: ExperimentConfig) -> str:
    j = config.jepa
    return (
        "## Config (single source: src/experiment_config.py)\n"
        f"- JEPA query encoder: `{j.query_encoder.kind}` "
        f"(dim={j.query_encoder.n_components}, seed={j.query_encoder.seed})\n"
        f"- JEPA response encoder: `{j.response_encoder.kind}` "
        f"(dim={j.response_encoder.n_components})\n"
        f"- answer_mode: `{j.answer_mode}`; stage1_use_answers={j.stage1_use_answers}\n"
        f"- stage1: epochs={j.stage1_epochs}, bs={j.stage1_bs}, lr={j.stage1_lr}, "
        f"lam_rec={j.lam_rec}, lam_reg={j.lam_reg}\n"
        f"- heads: folds={j.n_folds}, steps={j.head_steps}, lr={j.head_lr}, "
        f"wd={j.head_wd}, val_frac={j.head_val_frac}\n"
        f"- scores: rank/{'n+offset' if j.score_denominator_offset else 'n'}, "
        f"offset={j.score_denominator_offset}, escalate_on_equal={j.escalate_on_equal}\n"
        f"- thresholds: {config.router.n_thresholds} from "
        f"{config.router.threshold_start} to {config.router.threshold_end}\n"
    )


def write_table(rows, summary, notes, config, path_csv, path_md):
    with open(path_csv, "w", encoding="utf-8") as f:
        f.write(",".join(COLS) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) for c in COLS) + "\n")

    lines = [
        f"# AIQ table — {config.dataset().title}", "",
        notes.rstrip(), "",
        _config_note(config).rstrip(), "",
        "## AIQ (area under cost-accuracy Pareto frontier)", "",
        "| method | AIQ | frontier points |", "|---|---:|---:|",
    ]
    for name, s in summary.items():
        lines.append(f"| {name} | {s['aiq']:.4f} | {s['n_frontier']} |")
    lines += ["", "## All thresholds", "",
              "| method | threshold | cost $/query | cost (LLM=1) | accuracy | escalated |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['method']} | {r['threshold']:.3f} | {r['cost_usd']:.6f} | "
            f"{r['cost_normalized']:.4f} | {r['accuracy']:.4f} | {r['escalated_fraction']:.3f} |"
        )
    Path(path_md).write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_plot(sweeps, summary, d, title, path):
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    for name, (cost, acc, _) in sweeps.items():
        fc, fa = summary[name]["frontier_cost"], summary[name]["frontier_acc"]
        ax.plot(fc, fa, "-", color=COLORS[name], lw=2.2,
                label=f"{name} frontier (AIQ {summary[name]['aiq']:.3f})")
        ax.plot(cost, acc, "o" if name == "RouteLLM" else "s", ms=5.5,
                color=COLORS[name], alpha=0.75, label=f"{name} thresholds")
    ax.plot([d["cost_slm"].mean()], [d["q_slm"].mean()], "*", ms=16,
            color="#2ca02c", label=f"SLM only ({d['slm']})")
    ax.plot([d["cost_llm"].mean()], [d["q_llm"].mean()], "*", ms=16,
            color="#d62728", label=f"LLM only ({d['llm']})")
    ax.set_xscale("log")
    ax.set_xlabel("mean cost per query (USD, log scale)")
    ax.set_ylabel("accuracy (mean RouterBench grader score)")
    ax.set_title(f"Cost-accuracy Pareto frontier — {title}\nSLM {d['slm']} vs LLM {d['llm']}")
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def run_one(config: ExperimentConfig, dataset_key: str | None = None, n: int | None = None):
    """Run one dataset with the current CONFIG; write all result artifacts."""
    key = dataset_key or config.active_dataset
    config.active_dataset = key
    spec = config.dataset(key)

    print(f"Loading {spec.title} ...", flush=True)
    d = load_dataset(spec, config.cost, config.data_dir, n=n)
    notes = setup_notes(d, config)
    print(notes, flush=True)
    th = config.thresholds()

    print("Scoring prompts with RouteLLM BERT router ...", flush=True)
    router = load_router(config.router)
    rl_scores = strong_win_rates(router, d["query_texts"], config.router.batch_size)
    rl = routellm_sweep(rl_scores, d, th)

    print("Fitting JEPA world model + cross-fitted heads ...", flush=True)
    jepa_scores, info = build_escalation_scores(d, config.jepa, verbose=True)
    print(f"  JEPA stage-1 loss {info['stage1_loss']:.4f}", flush=True)
    je = jepa_sweep(jepa_scores, d, th, config.jepa)

    sweeps = {"RouteLLM": rl, "JEPA cascade": je}
    cost_hi = float(d["cost_llm"].mean())
    summary = {k: method_summary(v[0], v[1], cost_hi) for k, v in sweeps.items()}
    rows = []
    for name, (cost, acc, rate) in sweeps.items():
        for t, c, q, r in zip(th, cost, acc, rate):
            rows.append(dict(method=name, threshold=float(t), cost_usd=float(c),
                             cost_normalized=float(c / cost_hi), accuracy=float(q),
                             escalated_fraction=float(r)))

    out = Path(config.results_dir) / key
    out.mkdir(parents=True, exist_ok=True)
    csv, md = out / "aiq_table.csv", out / "aiq_table.md"
    png = out / "cost_accuracy_pareto.png"
    write_table(rows, summary, notes, config, csv, md)
    make_plot(sweeps, summary, d, spec.title, png)
    (out / "setup_notes.txt").write_text(notes, encoding="utf-8")
    config.save(out / "config.json")
    (out / "jepa_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    print("\nAIQ:", {k: round(v["aiq"], 4) for k, v in summary.items()}, flush=True)
    print("wrote", csv, md, png, flush=True)
    return dict(key=key, summary=summary, info=info, notes=notes,
                rows=rows, out=str(out), sweeps=sweeps)


def run_all(config: ExperimentConfig, keys=None, n=None):
    """Run every dataset in config.dataset_order (skipping absent externals)."""
    results = {}
    for key in (keys or config.dataset_order):
        spec = config.dataset(key)
        if not resolve_path(spec, config.data_dir).exists() and config.skip_missing_datasets:
            print(f"SKIP {key}: {spec.data_file} missing "
                  f"(external dataset; see README).", flush=True)
            results[key] = None
            continue
        results[key] = run_one(config, key, n=n)
    return results
