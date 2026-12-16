"""plots.py -- figures for the report (matplotlib only, no seaborn)."""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import data as D

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False})

C_JEPA = "#1b6ca8"
C_BASE = "#c0392b"
C_CONS = "#e67e22"
C_ORACLE = "#2c3e50"
C_MUTED = "#95a5a6"


# ---------------------------------------------------------------------------
def fig_pareto(r: dict, path: str):
    curves = r["curves"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    style = {
        "jepa_delta": (C_JEPA, 2.4, "o", "JEPA delta + energy"),
        "jepa_delta_noe": (C_JEPA, 1.2, None, "JEPA delta (no energy)"),
        "jepa_verifier": ("#5dade2", 1.4, None, "JEPA verifier"),
        "mlp_verifier": (C_BASE, 1.4, "s", "MLP verifier"),
        "ridge_verifier": ("#e6b0aa", 1.2, None, "ridge verifier"),
        "mlp_delta": ("#7d3c98", 1.2, None, "MLP delta (raw)"),
        "ridge_delta": ("#d2b4de", 1.2, None, "ridge delta (raw)"),
        "consistency": (C_CONS, 1.6, "^", "self-consistency"),
        "frugalgpt": ("#16a085", 1.6, "D", "FrugalGPT (ridge)"),
        "frugalgpt_mlp": ("#48c9b0", 1.2, None, "FrugalGPT (MLP)"),
        "automix": ("#8e44ad", 1.6, "v", "AutoMix (meta-verifier)"),
        "automix_nolabel": ("#bb8fce", 1.2, None, "AutoMix (dispersion)"),
        "mot": ("#d35400", 1.6, "P", "Mixture-of-Thoughts"),
        "unified": ("#34495e", 1.4, "X", "Unified cascade routing"),
        "random": (C_MUTED, 1.0, None, "random"),
    }
    for name, rows in curves.items():
        arr = np.asarray(rows)
        if len(arr) == 0:
            continue
        c, q = arr[:, 0], arr[:, 1]
        col, lw, mk, lab = style.get(name, (C_MUTED, 1, None, name))
        ax.plot(c, q, lw=lw, color=col, marker=mk, ms=3, label=lab, alpha=0.95)

    t = r["table"]
    for key, mk in (("always-cheap", "x"), ("always-frontier", "x"),
                    ("oracle-cascade", "D"), ("oracle-router", "P")):
        if key in t:
            ax.scatter(t[key]["cost"], t[key]["quality"], marker=mk, s=60,
                       color=C_ORACLE, zorder=6)
            ax.annotate(key.replace("always-", "").replace("oracle-", "oracle "),
                        (t[key]["cost"], t[key]["quality"]),
                        textcoords="offset points", xytext=(5, 5), fontsize=7.5,
                        color=C_ORACLE)
    ax.set_xlabel("average cost per query (relative $)")
    ax.set_ylabel("mean answer quality")
    ax.set_title(f"Cost-quality frontier  (h={r['setting']['h']}, "
                 f"κ={r['setting']['k']}, {r['setting']['n_queries']} labelled queries)")
    ax.legend(fontsize=7, loc="lower right", ncol=2, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_phase(r: dict, path: str):
    hs, ks, cells = r["hs"], r["ks"], r["cells"]
    M = np.zeros((len(ks), len(hs)))
    U = np.zeros_like(M)
    for c in cells:
        i, j = ks.index(c["k"]), hs.index(c["h"])
        M[i, j] = c["jepa"] - c["best_baseline"]
        U[i, j] = c["jepa"] - c["cheap"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9),
                             gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    for ax, mat, title in (
            (axes[0], M, "JEPA delta − best baseline"),
            (axes[1], U, "JEPA delta − always-cheap")):
        vmax = max(abs(mat).max(), 1e-3)
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="RdBu_r",
                       vmin=-vmax, vmax=vmax,
                       extent=[min(hs), max(hs), min(ks), max(ks)])
        ax.set_xlabel("headroom h")
        ax.set_ylabel("detectability κ")
        ax.set_title(title)
        ax.grid(False)
        for c in cells:
            ax.text(c["h"], c["k"], f"{mat[ks.index(c['k']), hs.index(c['h'])]:+.2f}",
                    ha="center", va="center", fontsize=6.5, color="black")
        fig.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[2]
    for k in ks:
        line = [next(c for c in cells if c["h"] == h and c["k"] == k) for h in hs]
        ax.plot(hs, [c["jepa"] for c in line], "-o", ms=3, lw=1.6,
                color=plt.cm.viridis(ks.index(k) / max(len(ks) - 1, 1)),
                label=f"JEPA cascade κ={k}")
    line = [next(c for c in cells if c["h"] == h and c["k"] == ks[0]) for h in hs]
    ax.plot(hs, [c["router_best"] for c in line], "--", color="#7f8c8d",
            label="learned router")
    ax.plot(hs, [c["oracle_cascade"] for c in line], ":", color=C_ORACLE,
            label="oracle cascade")
    ax.plot(hs, [c["cheap"] for c in line], "-", color=C_MUTED, lw=1,
            label="always-cheap")
    ax.set_xlabel("headroom h")
    ax.set_ylabel("utility  $Q-\\lambda c$")
    ax.set_title("who breaks when difficulty is hidden?")
    ax.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_labels(r: dict, path: str):
    budgets = r["budgets"]
    rows = r["rows"]
    keep = [("jepa_delta", C_JEPA, "JEPA delta + energy"),
            ("jepa_delta_noe", "#5dade2", "JEPA delta"),
            ("mlp_delta", "#7d3c98", "MLP delta (raw)"),
            ("ridge_delta", "#d2b4de", "ridge delta (raw)"),
            ("mlp_verifier", C_BASE, "MLP verifier"),
            ("consistency", C_CONS, "self-consistency"),
            ("frugalgpt", "#16a085", "FrugalGPT (ridge)"),
            ("automix", "#8e44ad", "AutoMix (meta-verifier)"),
            ("mot", "#d35400", "Mixture-of-Thoughts"),
            ("unified", "#34495e", "Unified cascade routing")]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.9))
    for name, col, lab in keep:
        mean, std = [], []
        for b in budgets:
            v = [x[name] for x in rows if x["budget"] == b and x["variant"] == "recon"]
            mean.append(np.mean(v))
            std.append(np.std(v))
        axes[0].plot(budgets, mean, "-o", color=col, label=lab, ms=3)
        axes[0].fill_between(budgets, np.array(mean) - np.array(std),
                             np.array(mean) + np.array(std), color=col, alpha=0.12)
    cheap = np.mean([x["cheap"] for x in rows if x["variant"] == "recon"])
    axes[0].axhline(cheap, color=C_MUTED, lw=1, ls="--", label="always-cheap")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("labelled queries")
    axes[0].set_ylabel("test utility")
    axes[0].set_title("label efficiency")
    axes[0].legend(fontsize=7)

    for tag, col, lab, ls in (("recon", C_JEPA, "with sufficiency term", "-"),
                              ("no-recon", "#7d3c98", "without sufficiency term", "--"),
                              ("random-enc", C_MUTED, "random frozen encoder", ":")):
        mean, std = [], []
        for b in budgets:
            v = [x["delta_r2"] for x in rows if x["budget"] == b and x["variant"] == tag]
            mean.append(np.mean(v))
            std.append(np.std(v))
        axes[1].plot(budgets, mean, ls=ls, marker="o", ms=3, color=col, label=lab,
                     alpha=1.0 if tag == "recon" else 0.85)
        axes[1].fill_between(budgets, np.array(mean) - np.array(std),
                             np.array(mean) + np.array(std), color=col, alpha=0.12)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("labelled queries")
    axes[1].set_ylabel("$\\Delta$-head validation $R^2$")
    axes[1].set_title("what the latent has to keep")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_ladder(r: dict, path: str):
    rows = r["rows"]
    labels = ["→".join(str(x) for x in row["ladder"]) for row in rows]
    x = np.arange(len(rows))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.bar(x - w, [row["jepa"] for row in rows], w, color=C_JEPA, label="JEPA cascade")
    ax.bar(x, [row["best_baseline"] for row in rows], w, color=C_BASE, label="best baseline")
    ax.bar(x + w, [row["router"] for row in rows], w, color="#7f8c8d", label="learned router")
    ax.scatter(x, [row["oracle_cascade"] for row in rows], marker="D", s=40,
               color=C_ORACLE, zorder=5, label="oracle cascade")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("utility")
    ax.set_title("ladder design: which rungs are worth having")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_onboarding(r: dict, path: str):
    rows = r["rows"]
    n = [row["n"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8))
    for key, col, lab in (("jepa_embed", C_JEPA, "JEPA: one 16-d embedding"),
                          ("jepa_noadapt", "#5dade2", "JEPA: no adaptation"),
                          ("mlp_delta", "#7d3c98", "MLP delta from scratch"),
                          ("ridge_delta", "#d2b4de", "ridge delta from scratch")):
        axes[0].plot(n, [row["r2"][key] for row in rows], "-o", ms=3, color=col, label=lab)
        axes[1].plot(n, [row["utility"][key] for row in rows], "-o", ms=3, color=col, label=lab)
    axes[1].plot(n, [row["cheap"] for row in rows], "--", color=C_MUTED, lw=1,
                 label="always-cheap")
    for ax, t in zip(axes, ("$\\Delta$ prediction on the new model (test $R^2$)",
                            "cascade utility with the new rung")):
        ax.set_xscale("log")
        ax.set_xlabel("logged queries from the new model")
        ax.set_title(t)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_latency(r: dict, path: str):
    rows = r["rows"]
    mus = r["mus"]
    names = ["jepa_delta", "jepa_verifier", "mlp_verifier", "consistency",
             "frugalgpt", "automix", "mot", "unified", "always-cheap"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.7))
    for nm in names:
        sub = [x for x in rows if x["policy"] == nm]
        if not sub:
            continue
        axes[0].plot([x["mu"] for x in sub], [x["utility"] for x in sub], "-o", ms=3,
                     label=sub[0]["label"])
        axes[1].plot([x["mu"] for x in sub], [x["p95"] for x in sub], "-o", ms=3,
                     label=sub[0]["label"])
    axes[0].set_xlabel("latency weight μ")
    axes[0].set_ylabel("utility")
    axes[0].set_title("utility under latency pressure")
    axes[1].set_xlabel("latency weight μ")
    axes[1].set_ylabel("p95 latency (s)")
    axes[1].set_title("tail latency")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_ablation(r: dict, path: str):
    rows = r["rows"]
    labels = [x["variant"] for x in rows]
    x = np.arange(len(rows))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    ax.bar(x - w / 2, [x["jepa_delta"] for x in rows], w, color=C_JEPA, label="cascade utility")
    ax.bar(x + w / 2, [x["auroc"] for x in rows], w, color="#7f8c8d",
           label="escalation AUROC")
    ax.axhline(np.mean([x["cheap"] for x in rows]), color=C_MUTED, ls="--", lw=1,
               label="always-cheap utility")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title("ablation: is the pretraining objective doing the work?")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_baseline_table(r: dict, path: str):
    """Horizontal bar of test utility per policy, with the oracle band."""
    t = r["table"]
    keep = [k for k in t if k not in ("oracle-cascade", "oracle-router")]
    keep.sort(key=lambda k: t[k]["utility"])
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(keep) + 1.4))
    vals = [t[k]["utility"] for k in keep]
    cols = [C_JEPA if k == "jepa_delta" else (C_CONS if k == "consistency" else
                                              (C_MUTED if k.startswith("always") else "#95a5a6"))
            for k in keep]
    ax.barh(range(len(keep)), vals, color=cols)
    ax.set_yticks(range(len(keep)))
    ax.set_yticklabels([t[k].get("label", k) for k in keep], fontsize=8)
    if "oracle-cascade" in t:
        ax.axvline(t["oracle-cascade"]["utility"], color=C_ORACLE, ls=":", lw=1.2,
                   label="oracle cascade")
        ax.legend(fontsize=7)
    ax.set_xlabel("utility  $Q-\\lambda c-\\mu \\ell$")
    ax.set_title(f"utility at λ={r['setting']['lam']}, μ={r['setting']['mu']}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_benchmarks(r: dict, path: str):
    """C8: JEPA vs published cascades across world settings, and win/tie/loss."""
    settings = r["settings"]
    rows = r["cascade"]
    labels = [f"h={s['h']}\nκ={s['k']}" for s in settings]
    look = {(x["h"], x["k"], x["method"]): x["utility"] for x in rows}
    methods = [("jepa_delta", C_JEPA, "JEPA Δ + energy"),
               ("frugalgpt", "#16a085", "FrugalGPT"),
               ("automix", "#8e44ad", "AutoMix"),
               ("mot", "#d35400", "MoT"),
               ("unified", "#34495e", "Unified"),
               ("mlp_verifier", C_BASE, "MLP verifier")]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.9),
                             gridspec_kw=dict(width_ratios=[1.35, 1]))
    x = np.arange(len(settings))
    w = 0.8 / len(methods)
    for i, (name, col, lab) in enumerate(methods):
        vals = [look.get((s["h"], s["k"], name), np.nan) for s in settings]
        axes[0].bar(x + (i - len(methods) / 2 + 0.5) * w, vals, w, color=col, label=lab)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7)
    axes[0].set_ylabel("utility  $Q-\\lambda c$")
    axes[0].set_title("published benchmarks vs JEPA")
    axes[0].legend(fontsize=6.5, ncol=2)

    ext = [k for k in r["win_tie_loss"]]
    win = [r["win_tie_loss"][k]["win"] for k in ext]
    tie = [r["win_tie_loss"][k]["tie"] for k in ext]
    loss = [r["win_tie_loss"][k]["loss"] for k in ext]
    yy = np.arange(len(ext))
    axes[1].barh(yy, win, color=C_JEPA, label="JEPA wins")
    axes[1].barh(yy, tie, left=win, color=C_MUTED, label="tie")
    axes[1].barh(yy, loss, left=np.array(win) + np.array(tie), color=C_BASE,
                 label="benchmark wins")
    axes[1].set_yticks(yy)
    axes[1].set_yticklabels([k for k in ext], fontsize=7)
    axes[1].set_xlabel("number of settings")
    axes[1].set_title("win / tie / loss (JEPA vs benchmark)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_categories(r: dict, path: str):
    """C9: per-category utility, paired wins, and cost-quality AUC."""
    rows = [x for x in r["rows"] if x["category"] in
            ("Factual QA", "Summarization", "Coding", "Maths", "Creative")]
    cats = [D.TASK_LABELS[c] for c in D.TASKS]
    methods = ["jepa_delta", "automix", "frugalgpt", "mot", "unified",
               "consistency", "always-cheap"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.2),
                             gridspec_kw=dict(width_ratios=[1.3, 1]))
    x = np.arange(len(cats))
    w = 0.8 / len(methods)
    colors = [C_JEPA, "#8e44ad", "#16a085", "#d35400", "#34495e", C_CONS, C_MUTED]
    for i, (name, col) in enumerate(zip(methods, colors)):
        vals = []
        for cat in cats:
            match = [z for z in rows if z["category"] == cat and z["method"] == name
                     and z["h"] == 1.5 and z["k"] == 0.9]
            vals.append(match[0]["utility"] if match else np.nan)
        axes[0].bar(x + (i - len(methods) / 2 + 0.5) * w, vals, w,
                    color=col, label=name)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats, fontsize=8)
    axes[0].set_ylabel("utility  $Q-\\lambda c$")
    axes[0].set_title("per-task-category utility (h=1.5, k=0.9)")
    axes[0].legend(fontsize=6.5, ncol=2)

    sub = [z for z in rows if z["h"] == 1.5 and z["k"] == 0.9
           and z["paired_vs_jepa"] is not None]
    ext = sorted({z["method"] for z in sub if z["method"] not in ("jepa_delta",)})
    wins = [sum(1 for z in sub if z["method"] == m and z["paired_vs_jepa"]["mean"] > 0.005)
            for m in ext]
    losses = [sum(1 for z in sub if z["method"] == m and z["paired_vs_jepa"]["mean"] < -0.005)
              for m in ext]
    ties = [5 - a - b for a, b in zip(wins, losses)]
    yy = np.arange(len(ext))
    axes[1].barh(yy, wins, color=C_JEPA, label="JEPA wins")
    axes[1].barh(yy, ties, left=wins, color=C_MUTED, label="tie")
    axes[1].barh(yy, losses, left=np.array(wins) + np.array(ties), color=C_BASE,
                 label="benchmark wins")
    axes[1].set_yticks(yy)
    axes[1].set_yticklabels(ext, fontsize=7)
    axes[1].set_xlabel("number of task categories")
    axes[1].set_title("JEPA vs method (paired by category)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_configs(r: dict, path: str):
    """C10: default vs best-VAL configuration, test utility."""
    rows = r["rows"]
    methods = []
    for z in rows:
        if z["method"] not in methods:
            methods.append(z["method"])
    x = np.arange(len(methods))
    best = [next((z for z in rows if z["method"] == m and z.get("is_best")), None)
            for m in methods]
    first = [next((z for z in rows if z["method"] == m), None) for m in methods]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    w = 0.38
    ax.bar(x - w / 2, [z["test_utility"] if z else np.nan for z in first], w,
           color=C_MUTED, label="first/default config")
    ax.bar(x + w / 2, [z["test_utility"] if z else np.nan for z in best], w,
           color=C_JEPA, label="best on validation")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=7, rotation=15, ha="right")
    ax.set_ylabel("test utility")
    ax.set_title("model/configuration comparison (selected on validation only)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


ALL = dict(pareto=fig_pareto, phase=fig_phase, labels=fig_labels, ladder=fig_ladder,
           onboarding=fig_onboarding, latency=fig_latency, ablation=fig_ablation,
           benchmark=fig_benchmarks, bars=fig_baseline_table,
           categories=fig_categories, configs=fig_configs)

KEYS = dict(C1="pareto", C2="phase", C3="labels", C4="ladder", C5="onboarding",
            C6="latency", C7="ablation", C8="benchmark", C9="categories",
            C10="configs")


def make_all(results: dict, outdir: str = "figures"):
    import os
    os.makedirs(outdir, exist_ok=True)
    made = []
    for key, fn in KEYS.items():
        if key in results:
            p = os.path.join(outdir, f"{key}_{fn}.png")
            ALL[fn](results[key], p)
            made.append(p)
    if "C1" in results:
        p = os.path.join(outdir, "C1_bars.png")
        fig_baseline_table(results["C1"], p)
        made.append(p)
    return made
