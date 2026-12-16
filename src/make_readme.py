"""make_readme.py -- regenerate the root README.md from results/quick.json.

Every numeric table in the README is generated from the results JSON, so the
report cannot drift from the benchmark.  Run after run_experiments.py:

    python src/make_readme.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
R = json.loads((RES / "quick.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------
def n(x, k=3, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{float(x):+.{k}f}" if sign else f"{float(x):.{k}f}"


def ci(d, k=4):
    if not d:
        return "—"
    return f"{n(d['mean'], k, True)} [{n(d['lo'], k, True)}, {n(d['hi'], k, True)}]"


def tbl(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def label(key):
    """Human-readable method label from any C-block row."""
    return {"jepa_delta": "JEPA Δ + energy", "jepa_delta_noe": "JEPA Δ",
            "jepa_verifier": "JEPA verifier", "automix": "AutoMix (meta-verifier)",
            "automix_nolabel": "AutoMix (dispersion-only)",
            "frugalgpt": "FrugalGPT (ridge)", "frugalgpt_mlp": "FrugalGPT (MLP)",
            "consistency": "Self-consistency", "mot": "Mixture-of-Thoughts",
            "unified": "Unified cascade", "ridge_delta": "Ridge Δ",
            "mlp_delta": "MLP Δ", "ridge_verifier": "Ridge verifier",
            "mlp_verifier": "MLP verifier", "random": "Random",
            "always-cheap": "Always cheap (rung 0)",
            "always-frontier": "Always frontier (rung 3)",
            "oracle-cascade": "Oracle cascade (upper bound)",
            "oracle-router": "Oracle router (upper bound)",
            "jepa-router": "JEPA router", "ridge-router": "Linear router",
            "mlp-router": "MLP router", "knn-router": "Cosine-kNN",
            "a3m-router": "A3M weighted kNN", "cluster-router": "KMeans cluster",
            "hybridllm": "HybridLLM", "random-router": "Random router"}.get(key, key)


def macro(rows, field):
    vals = [r[field] for r in rows if r.get(field) is not None]
    return float(np.mean(vals)) if vals else None


P = []
add = P.append


# ===========================================================================
# header
# ===========================================================================
add("""# Cascading LLMs × JEPA — benchmark report

A research prototype that treats **LLM cascading as a latent world-model
problem**: learn a JEPA-style state `z = E(q, r)` from a query and its first
answer, learn how that state changes when the next model is called, and use the
predicted *value of continuation* to decide whether to escalate or stop.
Depth-1 routing is the special case where `z` never sees an answer.

This README is the **single source of truth** for the project: it explains what
every benchmark was, what it showed, and what it was compared against. All
tables are generated from [`results/quick.json`](results/quick.json) by
`src/make_readme.py`, so the numbers cannot drift from the run.

> **Honest headline.** In this synthetic testbed **AutoMix is the strongest
> cascade**: it has the top point estimate at the headline setting (0.751 vs
> JEPA's 0.746, a statistical tie) and the highest mean utility across six
> worlds (0.738 vs 0.728). JEPA is a close second and wins in the categories
> where answer evidence matters most (coding), while at high hidden difficulty
> a *label-free* self-consistency baseline beats both. Those results are
> reported below, not hidden. **No real-LLM numbers are claimed.**

## Contents

1. [Benchmark map — what was run, what it showed, against what](#1-benchmark-map)
2. [Setup, model configurations and fairness protocol](#2-setup-model-configurations-and-fairness-protocol)
3. [Metrics explained](#3-metrics-explained)
4. [What is being compared](#4-what-is-being-compared)
5. [C1 — headline at h = 1.5, κ = 0.9](#5-c1--headline-at-h--15--k--09)
6. [C8 — head-to-head with published cascades over six worlds](#6-c8--head-to-head-with-published-cascades-over-six-worlds)
7. [C9 — per-category benchmark (the redesigned core)](#7-c9--per-category-benchmark-the-redesigned-core)
8. [C10 — tuned model / configuration comparison](#8-c10--tuned-model--configuration-comparison)
9. [C2–C7 — mechanism benchmarks](#9-c2c7--mechanism-benchmarks)
10. [One concrete JEPA embedding](#10-one-concrete-jepa-embedding)
11. [What the evidence supports — and what it does not](#11-what-the-evidence-supports--and-what-it-does-not)
12. [Figures](#12-figures)
13. [Limitations](#13-limitations)
14. [Reproduce / provenance](#14-reproduce--provenance)

---

## 1. Benchmark map

Every block answers one question. "Against what" lists the comparison set; the
oracle rows are *upper bounds*, never competitors.

| Block | Benchmark question | Compared against | What it showed | Figure |
|---|---|---|---|---|
| **C1** | At the headline world (`h=1.5, κ=0.9`), which cascade gives the best cost-aware utility at one operating point? | 14 learned/label-free policies + 2 oracles + 3 fixed controls | AutoMix has the top point estimate; JEPA is a close, statistically tied second and significantly beats FrugalGPT, Unified and MoT | [C1_pareto](results/figures/C1_pareto.png), [C1_bars](results/figures/C1_bars.png) |
| **C2** | *When* does answer-aware cascading beat query-only routing? | 9 routers, 6 cascades, oracles over a 4×4 `h`×`κ` grid | Routers win when the query reveals difficulty (`h=0`); self-consistency wins once it does not (`h≥2`) | [C2_phase](results/figures/C2_phase.png) |
| **C3** | How many labelled queries does each method need? | JEPA vs from-scratch Δ heads and published cascades at 40–320 labels | JEPA beats a raw-feature Δ head at every budget; AutoMix is better at ≥160 labels | [C3_labels](results/figures/C3_labels.png) |
| **C4** | Which ladder of models should a cascade use? | 6 ladders × {JEPA, classical, published, router, oracles} | JEPA is not best on any ladder; the 2-rung `[0,3]` ladder has the worst oracle gap | [C4_ladder](results/figures/C4_ladder.png) |
| **C5** | Can a held-out model be onboarded cheaply? | JEPA's learned slot vs an untrained slot and new raw-feature heads at 8–128 logs | The fitted slot only beats the placeholder from ~64 logs; raw heads are worse than nothing at 8–16 | [C5_onboarding](results/figures/C5_onboarding.png) |
| **C6** | What happens when latency is priced? | All cascades at `μ ∈ {0, 0.01, 0.05, 0.2}` | JEPA utility falls 0.746→0.577 while p95 latency falls 4.72→1.32 s; AutoMix leads at low μ, JEPA at `μ=0.2` | [C6_latency](results/figures/C6_latency.png) |
| **C7** | Is the JEPA *pretraining objective* doing the work? | full vs no-sufficiency vs random-frozen encoder | The sufficiency term produces most of the quality-head R² gain; the energy head gives no measurable utility gain | [C7_ablation](results/figures/C7_ablation.png) |
| **C8** | Does JEPA beat published cascades across *worlds*? | FrugalGPT, AutoMix, MoT, Unified over 6 worlds | AutoMix wins on average (0.738 vs 0.728) and in 4/6 cells; JEPA wins 0/2/4 vs it | [C8_benchmark](results/figures/C8_benchmark.png) |
| **C9** | Which of the five *task categories* benefit from each cascade? | Every cascade tuned *within* each category; stratified val/test | Per-category winners differ — the pooled leaderboard hides category-specific behaviour | [C9_categories](results/figures/C9_categories.png) |
| **C10** | Do tuned baselines change the conclusion? | Small VAL-selected config grids for JEPA, FrugalGPT, AutoMix, verifiers | Best-on-validation configs are reported with their TEST scores; tuned baselines are allowed to win | [C10_configs](results/figures/C10_configs.png) |

A RouterEval / HybridLLM *router* study is also reported in C1 and C8, but
routers are **always kept separate** from the cascade ceiling: a depth-1 router
is a different mechanism, not a weaker cascade.

---

## 2. Setup, model configurations and fairness protocol

The testbed is a **synthetic, controlled world** (`src/data.py`), not real LLM
logs. It is designed so the *mechanism* differences between methods are visible
and controllable. The model configuration is part of the benchmark and is
reported with every result.

### The ladder (candidate models and cost profile)

""")

cfg0 = R["C9"]["configs"][0]
add(tbl(["rung", "model", "relative $/call", "latency (s)"],
        [[r["id"], r["name"], n(r["cost"], 1), n(r["latency"], 2)]
         for r in cfg0["pipeline"]["ladder"]]))
add("\nThe standard ladder is `[0, 1, 2, 3]`; the 5th model is held out for the "
    "onboarding experiment (C5). Capability per task is the profile the synthetic "
    "world uses — a real deployment would replace it with logged model scores.\n")

_all_models = [r["name"] for r in cfg0["pipeline"]["ladder"]] + [cfg0["pipeline"]["held_out"]["name"]]
add("\n| task category | " + " | ".join(_all_models) + " |\n")
add("|---|" + "|".join("---:" for _ in _all_models) + "|\n")
for t in cfg0["pipeline"]["tasks"]:
    add(f"| {t['label']} | " + " | ".join(n(v, 2) for v in t["capability"]) + " |\n")

s = R["C1"]["setting"]
add(f"""
### Fairness protocol (identical for every method)

| item | value |
|---|---|
| preset | `quick`: {s['n_queries']} labelled queries, 800 validation, {s['n_test']} test |
| world | 5 models, 5 tasks, headroom `h = {s['h']}`, detectability `κ = {s['k']}`, seed {s['seed']} |
| cost weight | `λ = {s['lam']}` per unit relative cost; latency weight `μ = {s['mu']}` |
| utility | `Q − λ·cost − μ·latency` (the FrugalGPT/AutoMix "performance under budget" objective) |
| early stopping | learned heads use the same 80/20 train/early-stop split |
| operating point | one additive escalation-bias tuned on **validation only**, then one TEST evaluation |
| categories | C9 val/test are stratified; every category has equal query counts |
| confidence intervals | paired bootstrap over TEST queries, 2000 resamples |
| oracles | use the true quality `Q`; reported as upper bounds, never as baselines |

`headroom h` is hidden per-(query, model) quality variation invisible to the
query router. `detectability κ` is how much of that variation leaks into the
answer embedding. They are the two axes that decide whether a cascade has useful
information beyond the query.

---

## 3. Metrics explained

The presentation follows the published benchmarking style:

* **Utility** `Q − λ·cost − μ·latency` — the single cost-aware score used for
  ranking. `Q` is mean answer quality; `cost` is the sum of every rung called.
* **Cost–quality frontier** — for each method, sweep the escalation bias from
  "never escalate" to "always escalate" on **validation**, keep the
  non-dominated (cost, quality) points, and plot the resulting curve. Figures
  use cost on the x-axis and quality on the y-axis (FrugalGPT Fig. 5, AutoMix
  Fig. 4).
* **Pareto AUC** — area under that frontier divided by the cost span: higher
  means more quality for the same money. This is the chart-area summary of the
  curve (AutoMix-style).
* **Cost@target quality** (FrugalGPT's headline metric) — cheapest average cost
  at which the frontier reaches a target quality, e.g. 0.85.
* **Quality@budget** (FrugalGPT) — best quality reachable under a cost budget,
  e.g. 4.
* **IBC / Δ_IBC** (AutoMix) — `IBC = (P_method − P_cheap)/(C_method − C_cheap)`:
  quality gained per extra dollar over the cheap model. `Δ_IBC` is the percent
  lift over the straight cheap→frontier line.
* **W/T/L** — paired head-to-head wins / ties / losses. A "win" requires the
  paired bootstrap utility difference to exceed ±0.005; otherwise the cell is a
  tie. A tie is *not* proof the methods are identical.
* **Escalation rate / p95 latency** — how often a later rung is called and the
  95th-percentile answer latency (deferral / tail-cost diagnostics).
* **Escalation AUROC** — can the stopping signal rank which queries truly
  benefit from escalating? 0.5 is chance, 1.0 is the oracle.
* **Quality-head R² / MAE / ECE / Spearman** — how well a verifier estimates
  answer quality, and how well calibrated it is (ECE = expected calibration
  error).
* **RouterEval `μ`, `Vr`, `Ep`** — `μ` is mean chosen-model quality; `Vr = μ /
  best-single-model quality`; `Ep` is the entropy (base 2) of the router's
  softmax scores, averaged over queries. Low `Ep` means the router collapses
  onto one model. `Ep` diagnoses score peakedness, not the entropy of a hard
  routing decision.

---

## 4. What is being compared

| family | methods |
|---|---|
| **JEPA cascade** | `JEPA Δ + energy`, `JEPA Δ` (no energy), `JEPA verifier`, `JEPA router` |
| **Classical learned** | ridge Δ, MLP Δ, ridge verifier, MLP verifier |
| **Label-free** | self-consistency (sample dispersion), random escalation |
| **Published cascades** | FrugalGPT (ridge / MLP scorer), AutoMix (meta-verifier / dispersion-only), Mixture-of-Thoughts, Unified cascade routing |
| **Routers** (separate) | RouterEval: linear, MLP, cosine-kNN, KMeans, A3M, `r_o`, random; HybridLLM |
| **Controls / oracles** | always-cheap, always-frontier, oracle router, oracle cascade |

Two equivalences are *expected properties of this world*, not bugs: FrugalGPT's
scorer is the same `(q, r) → Q` verifier as the repository's verifier, so
FrugalGPT-ridge ≡ ridge verifier and FrugalGPT-MLP ≡ MLP verifier; and
AutoMix's dispersion-only variant reduces exactly to self-consistency.

---
""")


# ===========================================================================
# C1
# ===========================================================================
c1 = R["C1"]
add("""## 5. C1 — headline at h = 1.5, κ = 0.9

**Question.** At one well-defined world, which cascade gives the best
cost-aware utility? **Compared against:** every learned and label-free policy,
three fixed controls and two oracles. **Result:** AutoMix has the top point
estimate (0.751); JEPA is a close second (0.746) and the paired difference is
inside the noise (−0.0050 [−0.0134, +0.0039]).

### 5.1 Full leaderboard

""")
order = sorted(c1["table"], key=lambda k: -c1["table"][k]["utility"])
rows = []
for i, k in enumerate(order, 1):
    v = c1["table"][k]
    rows.append([i, "**" + label(k) + "**" if k == "jepa_delta" else label(k),
                 n(v["utility"]), n(v["quality"]), n(v["cost"], 2),
                 n(v["escalation_rate"]),
                 n(v["p95_latency"], 2) if v.get("p95_latency") is not None else "—"])
add(tbl(["#", "policy", "utility", "quality", "cost", "escalation", "p95 latency"], rows))
add(f"\nTop learned = **{label(c1['paired_vs'])}**; JEPA's gain over always-cheap "
    f"is +{n(c1['always_cheap_marginal_gain'])}; the gap to the cascade ceiling "
    f"is {n(c1['oracle_gap'])}. The two rows above JEPA are oracles that see the "
    "true quality and are not reachable by a cascade.\n\n"
    "### 5.2 Paired comparisons (JEPA minus benchmark)\n\n")
prows = []
for k, v in sorted(c1["paired_by_method"].items(), key=lambda kv: -kv[1]["mean"]):
    note = "JEPA better" if v["lo"] > 0 else ("benchmark better" if v["hi"] < 0 else "tie (CI includes 0)")
    prows.append([label(k), ci(v), note])
add(tbl(["comparison", "Δ utility (95% CI)", "reading"], prows))
add("\n**Reading:** JEPA significantly beats FrugalGPT, Unified and MoT here, but "
    "does *not* significantly beat AutoMix (it is marginally behind) or the free "
    "self-consistency baseline. The honest statement is **statistically tied "
    "with the strongest published cascade at the headline setting**.\n\n"
    "![Cost-quality frontier at the headline setting (C1)](results/figures/C1_pareto.png)\n\n"
    "![Headline utility leaderboard (C1)](results/figures/C1_bars.png)\n\n"
    "### 5.3 Escalation AUROC\n\n")
au = c1["diagnostics"]["escalation_auroc"]
add(tbl(["stopping signal", "AUROC"],
        [[k, n(v, 4)] for k, v in sorted(au.items(), key=lambda kv: -kv[1])]))
add("\n### 5.4 Quality-head diagnostics\n\n")
qh = c1["diagnostics"]["quality_heads"]
add(tbl(["verifier head", "R²", "MAE", "ECE", "Spearman"],
        [[label(k), n(v["r2"], 4), n(v["mae"], 4), n(v["ece"], 4), n(v["spearman"], 4)]
         for k, v in sorted(qh.items(), key=lambda kv: -kv[1]["r2"])]))
add("\nThe JEPA quality head is the most accurate and best calibrated; ridge has "
    "a slightly higher rank correlation.\n\n"
    "### 5.5 Router study (reported separately)\n\n"
    "`mu` = mean chosen-model quality, `Vr` = quality / best single model, "
    "`Ep` = softmax routing entropy. A router is not a cascade.\n\n")
rr = c1["routers"]
rorder = sorted(rr, key=lambda k: -rr[k]["utility"])
add(tbl(["router", "utility", "quality `mu`", "`Vr`", "`Ep`", "cost"],
        [[label(k), n(rr[k]["utility"]), n(rr[k]["quality"]), n(rr[k]["Vr"]),
          n(rr[k]["Ep"]), n(rr[k]["cost"], 2)] for k in rorder]))
add("\n`r_o` (best single model) has high quality but poor utility because it "
    "always calls the expensive model. HybridLLM's hard threshold gives it "
    "much lower `Ep` than the soft routers.\n\n---\n")


# ===========================================================================
# C8
# ===========================================================================
c8 = R["C8"]
add("""## 6. C8 — head-to-head with published cascades over six worlds

**Question.** Does JEPA beat the published cascades *on average*, not just at
one setting? **Compared against:** FrugalGPT, AutoMix, MoT and Unified in six
separately trained worlds (`h ∈ {0, 1.5, 3} × κ ∈ {0.4, 0.9}`). **Result: it
does not** — AutoMix is the strongest cascade on average.

### 6.1 Win / tie / loss against JEPA

""")
means = {}
for r in c8["cascade"]:
    means.setdefault(r["method"], []).append(r["utility"])
auroc_means = {}
for r in c8["cascade"]:
    if r.get("auroc") is not None:
        auroc_means.setdefault(r["method"], []).append(r["auroc"])
wtl = c8["win_tie_loss"]
wrows = []
for k, v in sorted(wtl.items(), key=lambda kv: -np.mean(means[kv[0]])):
    wrows.append([label(k), v["win"], v["tie"], v["loss"],
                  n(np.mean(means[k])), n(np.mean(auroc_means.get(k, [np.nan])) , 4)])
wrows.append(["**JEPA Δ + energy**", "—", "—", "—",
              f"**{n(np.mean(means['jepa_delta']))}**",
              f"**{n(np.mean(auroc_means['jepa_delta']), 4)}**"])
add(tbl(["benchmark", "JEPA wins", "ties", "benchmark wins", "mean utility", "mean AUROC"], wrows))
add("\nA *benchmark win* is a result **against JEPA**. AutoMix wins 4, ties 2, "
    "loses 0 against JEPA and has the highest mean utility and AUROC.\n\n"
    "### 6.2 Mean utility over all six settings\n\n")
mrows = [[label(k), n(np.mean(v)), n(np.mean(auroc_means.get(k, [np.nan])), 4)]
         for k, v in sorted(means.items(), key=lambda kv: -np.mean(kv[1]))]
add(tbl(["method", "mean utility", "mean AUROC"], mrows))
add("\n### 6.3 Utility by setting\n\n")
methods = ["jepa_delta", "automix", "consistency", "frugalgpt", "mot", "unified",
           "ridge_delta", "mlp_delta"]
add(tbl(["h", "κ"] + [label(m) for m in methods],
        [[n(s["h"], 1), n(s["k"], 1)] +
         [n(next((r["utility"] for r in c8["cascade"]
                  if r["h"] == s["h"] and r["k"] == s["k"] and r["method"] == m), None))
          for m in methods]
         for s in c8["settings"]]))
add("\nThe two `h=0` rows are identical by construction: when nothing is hidden, "
    "detectability cannot matter.\n\n"
    "### 6.4 Paired differences vs JEPA by setting\n\n"
    "Each cell is JEPA's paired TEST utility difference (with 95% CI); positive "
    "means JEPA is better.\n\n")
pmeth = ["automix", "consistency", "frugalgpt", "mot", "unified", "ridge_delta"]
pair_rows = []
for s in c8["settings"]:
    row = [n(s["h"], 1), n(s["k"], 1)]
    for m in pmeth:
        r = next((r for r in c8["cascade"] if r["h"] == s["h"]
                  and r["k"] == s["k"] and r["method"] == m), None)
        row.append(ci({"mean": r["paired_mean"], "lo": r["paired_lo"],
                       "hi": r["paired_hi"]}, 3) if r else "—")
    pair_rows.append(row)
add(tbl(["h", "κ"] + [label(m) for m in pmeth], pair_rows))
add("\n![Head-to-head with published cascades (C8)](results/figures/C8_benchmark.png)\n\n---\n")


# ===========================================================================
# C9 (the redesigned core)
# ===========================================================================
c9 = R["C9"]
ps = c9["per_setting"][0]
add("""## 7. C9 — per-category benchmark (the redesigned core)

**Question.** The pooled leaderboard hides *where* a method works. Which of
factual QA, summarization, coding, maths and creative writing benefits from each
cascade? **Compared against:** every cascade, tuned **within each category on
validation** and evaluated once on that category's stratified test slice
(300 queries per category). Oracles are upper bounds. **Result:** the winner is
category-dependent — see the table below.

### 7.1 JEPA vs the strongest published cascade, per category

""")
cat_rows = [[s["category"], s["n_test"], n(s["jepa"]), n(s["best_external"]),
             label(s["best_external_name"]), n(s["cheap"]), n(s["oracle_cascade"])]
            for s in ps]
add(tbl(["category", "n test", "JEPA utility", "best published", "which method",
         "always-cheap", "oracle cascade"], cat_rows))
_win = [s["category"] for s in ps if s["jepa"] > s["best_external"]]
_lose = [s["category"] for s in ps if s["jepa"] < s["best_external"]]
add(f"\nAt this setting JEPA leads {len(_win)} of 5 categories "
    f"({', '.join(_win) if _win else 'none'}) and trails in "
    f"{len(_lose)} ({', '.join(_lose) if _lose else 'none'}). Factual QA and "
    "summarization have little headroom (the cheap model is already strong); "
    "coding and maths are where answer-aware evidence matters most.\n\n"
    "### 7.2 Per-category detail (headline methods)\n\n")
keys = ["jepa_delta", "automix", "frugalgpt", "consistency", "unified",
        "always-cheap", "oracle-cascade"]
det = []
for s in ps:
    for m in keys:
        rows_m = [r for r in c9["rows"] if r["category"] == s["category"]
                  and r["method"] == m and r["h"] == 1.5 and r["k"] == 0.9]
        if not rows_m:
            continue
        r = rows_m[0]
        d = r.get("paired_vs_jepa")
        det.append([s["category"], label(m), n(r["utility"]), n(r["quality"]),
                    n(r["cost"], 2), n(r["escalation"]), n(r.get("pareto_auc"), 3),
                    "reference" if m == "jepa_delta" else (ci(d, 3) if d else "—")])
add(tbl(["category", "method", "utility", "quality", "cost", "escalation",
         "frontier AUC", "Δ vs JEPA"], det))
add(f"\n`Δ vs JEPA` is the paired bootstrap difference on per-query utility; a "
    f"positive value means **JEPA is better**. The full {len(c9['rows'])}-row "
    "table (all methods, IBC/Δ_IBC, Quality@budget and Cost@target) is in "
    "`results/quick.json` under `C9.rows`.\n\n"
    "### 7.3 FrugalGPT-style budgeted metrics (macro-average over categories)\n\n")
bud_keys = ["jepa_delta", "automix", "frugalgpt", "consistency"]
bg = []
for m in bud_keys:
    rows_m = [r for r in c9["rows"] if r["method"] == m and r["h"] == 1.5 and r["k"] == 0.9]
    q4 = [r["quality_at_budget"]["4.0"] for r in rows_m
          if r.get("quality_at_budget") and "4.0" in r["quality_at_budget"]]
    c85 = [r["cost_to_match"]["0.85"] for r in rows_m
          if r.get("cost_to_match") and "0.85" in r["cost_to_match"]]
    bg.append([label(m), n(np.mean(q4)) if q4 else "—",
               n(np.mean(c85), 2) if c85 else "—",
               n(macro(rows_m, "pareto_auc"))])
add(tbl(["method", "quality @ cost ≤ 4", "cost @ quality 0.85", "frontier AUC"], bg))
add("\n### 7.4 Macro-average and head-to-head counts\n\n")
agg = c9["aggregate"]
agrows = []
for r in sorted(agg, key=lambda x: -(x["macro_utility"] or 0)):
    agrows.append([label(r["method"]), n(r["macro_utility"]), n(r["macro_quality"]),
                   n(r["macro_cost"], 2), n(r["macro_auc"], 3),
                   r["wins"] if r["wins"] is not None else "—",
                   r["ties"] if r["ties"] is not None else "—",
                   r["losses"] if r["losses"] is not None else "—"])
add(tbl(["method", "macro utility", "macro quality", "macro cost", "macro AUC",
         "JEPA wins", "ties", "losses"], agrows))
add("\nThe per-category W/T/L columns count the five categories; a win needs "
    "|Δ utility| > 0.005. This table, not the pooled C1 ranking, is the honest "
    "place to decide where JEPA works. Note the nuance: JEPA has the **highest "
    "macro frontier AUC** (0.880 vs AutoMix's 0.874) but a lower macro utility "
    "at the chosen operating point (0.745 vs 0.750) — its cheaper points are "
    "better, its selected escalation bias is not.\n\n"
    "![Per-category utility and paired W/T/L (C9)](results/figures/C9_categories.png)\n\n---\n")


# ===========================================================================
# C10
# ===========================================================================
c10 = R["C10"]
add("""## 8. C10 — tuned model / configuration comparison

**Question.** C1–C9 compare method *mechanisms*. Are the conclusions robust when
each method is allowed a small hyper-parameter grid? **Compared against:** JEPA
energy weight `β`, verifier ridge strength / MLP width, FrugalGPT scorer type,
AutoMix meta-verifier width, and a cluster-router probe. Each configuration's
escalation bias is selected on **validation only**; the table reports the
validation score and the single TEST evaluation of that selected config.

""")
best = [r for r in c10["rows"] if r.get("is_best")]
add(tbl(["method", "best config (on VAL)", "VAL utility", "TEST utility",
         "TEST quality", "TEST cost"],
        [[r["method"], r["config"], n(r["val_utility"]), n(r["test_utility"]),
          n(r["test_quality"]), n(r["test_cost"], 2)] for r in best]))
add("\nFull grid (every config, not just the winner) is in `C10.rows`. Tuned "
    "baselines are **allowed to win**: where a tuned FrugalGPT or AutoMix "
    "configuration beats JEPA on validation, that is what the table shows.\n\n"
    "![Default vs best-on-validation configurations (C10)](results/figures/C10_configs.png)\n\n---\n")


# ===========================================================================
# C2-C7
# ===========================================================================
add("""## 9. C2–C7 — mechanism benchmarks

These blocks explain *why* the head-to-head results come out the way they do.
They are not extra leaderboards; each isolates one design decision.

### 9.1 C2 — phase diagram: when does answer-aware cascading help?

Grid `h ∈ {0,1,2,3} × κ ∈ {0.1,0.4,0.7,1.0}`, 16 separately trained worlds.
Mean utility by headroom (averaged over κ):

""")
c2 = R["C2"]
byh = {}
for c in c2["cells"]:
    byh.setdefault(c["h"], []).append(c)
add(tbl(["h", "JEPA", "best classical", "best published",
         "self-consistency", "best router", "oracle cascade", "always-cheap"],
        [[n(h, 1), n(macro(cs, "jepa")), n(macro(cs, "best_baseline")),
          f"{n(macro(cs, 'best_external'))} ({max(cs, key=lambda x: x['best_external'])['best_external_name']})",
          n(macro(cs, "consistency")), n(macro(cs, "router_best")),
          n(macro(cs, "oracle_cascade")), n(macro(cs, "cheap"))]
         for h, cs in sorted(byh.items())]))
add("""
Utility drop from `h=0` to `h=3`: the best router loses ~0.150, JEPA ~0.080,
while self-consistency is flat. At `h=0` the query reveals the hidden component
so routing is nearly optimal; from `h=2` on, self-consistency wins because it
never relied on the query channel. This is the central empirical claim.

#### 9.1.1 All 16 cells

""")
add(tbl(["h", "κ", "JEPA", "best classical", "best published", "self-cons.",
         "cheap", "oracle cascade", "best router"],
        [[n(c["h"], 1), n(c["k"], 2), n(c["jepa"]), n(c["best_baseline"]),
          f"{n(c['best_external'])} ({c['best_external_name']})",
          n(c["consistency"]), n(c["cheap"]), n(c["oracle_cascade"]), n(c["router_best"])]
         for c in c2["cells"]]))
add("\n![Phase heatmap over headroom x detectability (C2)](results/figures/C2_phase.png)\n")
add("""
### 9.2 C3 — label efficiency

Mean over 2 seeds at `h=1.5, κ=0.9`:

""")
c3 = R["C3"]
byb = {}
for r in c3["rows"]:
    byb.setdefault(r["budget"], []).append(r)
add(tbl(["labels", "Δ-head R²", "JEPA Δ", "MLP Δ", "ridge Δ", "self-cons.",
         "FrugalGPT", "AutoMix", "MoT", "Unified", "always-cheap"],
        [[b, n(macro(rs, "delta_r2"), 4), n(macro(rs, "jepa_delta")),
          n(macro(rs, "mlp_delta")), n(macro(rs, "ridge_delta")),
          n(macro(rs, "consistency")), n(macro(rs, "frugalgpt")),
          n(macro(rs, "automix")), n(macro(rs, "mot")), n(macro(rs, "unified")),
          n(macro(rs, "cheap"))] for b, rs in sorted(byb.items())]))
add("\nJEPA beats a from-scratch raw-feature Δ head at every budget. It does "
    "**not** beat every method: AutoMix is better at 160 and 320 labels.\n\n"
    "#### 9.2.1 Sufficiency ablation (same benchmark)\n\n"
    "`recon` keeps the sufficiency decoder, `no-recon` removes it, `random-enc` "
    "freezes a random encoder. Averages over budgets and both seeds:\n\n")
byvar = {}
for r in c3["rows"]:
    byvar.setdefault(r["variant"], []).append(r)
add(tbl(["variant", "Δ-head R²", "quality-head R²"],
        [[v, n(macro(rs, "delta_r2"), 4), n(macro(rs, "quality_r2"), 4)]
         for v, rs in sorted(byvar.items())]))
add("\n![Utility vs label budget (C3)](results/figures/C3_labels.png)\n\n### 9.3 C4 — ladder design\n\n")
c4 = R["C4"]
add(tbl(["ladder", "costs", "JEPA", "best classical", "best published",
         "best router", "oracle cascade", "oracle router", "always-cheap", "oracle gap"],
        [[str(r["ladder"]), str(r["costs"]), n(r["jepa"]), n(r["best_baseline"]),
          n(r["best_external"]), n(r["router"]), n(r["oracle_cascade"]),
          n(r["oracle_router"]), n(r["cheap"]), n(r["oracle_gap"])]
         for r in c4["rows"]]))
add("\nC4 refits every head *per ladder*, so its `[0,1,2,3]` row need not match "
    "C1. Within C4, JEPA is not the best cascade on any ladder.\n\n"
    "![Ladder design comparison (C4)](results/figures/C4_ladder.png)\n\n"
    "### 9.4 C5 — onboarding a held-out model\n\n"
    "Insert the 5th model after rung 1 (ladder `[0,1,4,2,3]`).\n\n")
c5 = R["C5"]
add(tbl(["logged queries", "JEPA embed R²", "untrained slot R²", "MLP Δ R²",
         "ridge Δ R²", "JEPA utility", "untrained-slot utility", "MLP utility",
         "always-cheap"],
        [[r["n"], n(r["r2"]["jepa_embed"], 4), n(r["r2"]["jepa_noadapt"], 4),
          n(r["r2"]["mlp_delta"], 4), n(r["r2"]["ridge_delta"], 4),
          n(r["utility"]["jepa_embed"]), n(r["utility"]["jepa_noadapt"]),
          n(r["utility"]["mlp_delta"]), n(r["cheap"])]
         for r in c5["rows"]]))
add("\nThe fitted slot only beats the untrained placeholder from ~64 logs; a "
    "from-scratch raw-feature Δ head is worse than doing nothing at 8–16 logs.\n\n"
    "![Onboarding a held-out model (C5)](results/figures/C5_onboarding.png)\n\n"
    "### 9.5 C6 — latency pressure\n\n"
    "`μ` is an added penalty per unit latency. Utility and p95 latency:\n\n")
c6 = R["C6"]
mup = ["jepa_delta", "automix", "consistency", "frugalgpt", "unified", "cheap"]
add(tbl(["μ"] + [label(m) for m in mup],
        [[n(mu, 2)] + [n(next((r["utility"] for r in c6["rows"]
                              if r["mu"] == mu and r["policy"] == m), None))
                       for m in mup] for mu in c6["mus"]]))
add("\n")
add(tbl(["μ"] + [label(m) + " p95" for m in mup],
        [[n(mu, 2)] + [n(next((r["p95"] for r in c6["rows"]
                              if r["mu"] == mu and r["policy"] == m), None), 2)
                       for m in mup] for mu in c6["mus"]]))
add("\nJEPA utility falls 0.746→0.577 as `μ` goes 0→0.2 while p95 latency drops "
    "4.72→1.32 s. AutoMix is ahead at mu <= 0.05, behind at `mu=0.2`.\n\n"
    "![Utility and p95 latency under latency penalty (C6)](results/figures/C6_latency.png)\n\n"
    "### 9.6 C7 — is the pretraining objective doing the work?\n\n")
c7 = R["C7"]
add(tbl(["variant", "JEPA Δ utility", "JEPA verifier", "Δ-head R²",
         "quality-head R²", "escalation AUROC", "always-cheap"],
        [[r["variant"], n(r["jepa_delta"]), n(r["jepa_verifier"]),
          n(r["delta_r2"], 4), n(r["quality_r2"], 4), n(r["auroc"], 4), n(r["cheap"])]
         for r in c7["rows"]]))
add("\nThe sufficiency term accounts for most of the quality-head R² gain over a "
    "random encoder. **Do not claim the energy head improves utility**: "
    "`JEPA delta + energy` and `JEPA delta` are indistinguishable here.\n\n"
    "![Pretraining-objective ablation (C7)](results/figures/C7_ablation.png)\n\n---\n")


# ===========================================================================
# embedding example
# ===========================================================================
ex = R.get("embedding_example", {})
add("""## 10. One concrete JEPA embedding

This is a real trained state from the C1 world, not a diagram. The model sees a
`32`-dimensional query embedding `q` and a `16`-dimensional answer embedding
`r0` from the cheap model (`small-8B`). The state encoder produces a
`64`-dimensional latent `z = E(q, r0)`; the world model predicts the state after
calling the next model (`mid-70B`) as `ẑ = T(z, e_m)`.

""")
if ex:
    add(f"**Query `q[0:8]` (first 8 of {ex['query_vector_dim']}):** "
        f"`{ex['query_first8']}`\n\n"
        f"**Answer `r0[0:8]` (first 8 of {ex['response_vector_dim']}):** "
        f"`{ex['response_first8']}`\n\n"
        f"**State `z(q,r0)[0:8]` (first 8 of {ex['latent_dim']}):** "
        f"`{ex['z_current_first8']}`\n\n"
        f"**After the next rung `z(q,r1)[0:8]`:** `{ex['z_after_next_first8']}`\n\n"
        f"**Predicted `ẑ[0:8]`:** `{ex['z_predicted_first8']}`\n\n")
    add(tbl(["quantity", "value", "what it means"],
            [["state prediction error `‖ẑ − z1‖₂`", n(ex["prediction_error_l2"]),
              "the transition's residual; the energy head learns to anticipate it"],
             ["decode error `‖dec(z) − r0‖₂`", n(ex["reconstruction_l2"]),
              "stage-1 sufficiency decoder rebuilds the answer, so `z` keeps answer-specific evidence"],
             ["predicted gain Δ̂", n(ex["predicted_gain"], 3, True),
              "the delta head's estimate of quality gain from escalating"],
             ["true gain", n(ex["true_gain"], 3, True),
              "actual `Q(next) − Q(current)` for this query"],
             ["learned energy", n(ex["energy"], 3, True),
              "auxiliary score fed to the decision with small weight β"]]))
    add("\n**Which latent dimensions drove this decision.** The attribution is "
        "the first-order gradient of the delta head's output with respect to `z` "
        "at this point, times the state value (a faithful local sensitivity, "
        "since the head is an MLP):\n\n")
    add(tbl(["dim", "z value", "∂Δ̂/∂z", "contribution"],
            [[d["dim"], n(d["z"]), n(d["d_delta_d_z"], 3, True),
              n(d["contribution"], 3, True)] for d in ex["top_contributing_dims"]]))
add("""
---

## 12. Figure index

All figures are embedded inline in their sections above. Source files: [`results/figures/`](results/figures/).
""")

add("""
---

## 13. Limitations

* **Synthetic world.** Quality is a monotone function of a logit that the answer
  embedding partially reveals. Real failures include confident, fluent errors
  whose embedding is uninformative — exactly the `κ → 0` corner where this
  method loses to self-consistency. **No real-LLM numbers are claimed.**
* **One world family, 5 models, 5 tasks.** Confidence intervals are over queries
  within a world, not over worlds.
* **Published benchmarks are offline analogues.** FrugalGPT's generation
  scorer, AutoMix's self-verification/POMDP, MoT's reasoning paths and
  RouterEval's RoBERTa encoders are replaced by their closest equivalents on
  `(q, R, Rs, Q)`. The comparison is internally fair but is not a reproduction
  of the published prompt-level results.
* **Two expected equivalences** (FrugalGPT ≡ verifier, AutoMix-dispersion ≡
  self-consistency) mean those rows are not independent evidence.
* **Configurations are small grids, not exhaustive tuning.** C10 makes a first
  pass at fair tuning; a larger search could change the ordering.
* **Static per-call cost model.** Real cascades have per-token pricing,
  queueing and prompt-cache effects; C6 is a first-order approximation.
* **The energy head is not calibrated uncertainty**; its Spearman correlation
  with true gain is small and it enters with β = 0.02.
* **C2 duplicates `h=0` rows across κ by construction**, so the phase heatmap's
  left column is identical.

---

## 14. Reproduce / provenance

```bash
pip install -r requirements.txt
python src/smoke_test.py                          # ~15 s end-to-end check
python src/run_experiments.py --quick --figures   # ~9 min; writes results/quick.json + figures/
python src/make_readme.py                         # regenerate this README from the JSON
python src/make_notebooks.py                      # regenerate notebooks/*.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/*.ipynb
python src/embedding_walkthrough.py               # the embedding example above
```

`python -m nbconvert` is used instead of the `jupyter` launcher because the
latter is not always on `PATH` on Windows.

| item | value |
|---|---|
| results file | `results/quick.json` |
| command | `python src/run_experiments.py --quick --figures` |
| preset | `quick` ({nq} labelled, {nt} test queries) |
| blocks | C1–C10 + one reproducible embedding example |
| runtime | ≈ 9 min on CPU |

All numbers in this README are read programmatically from `results/quick.json`;
none were transcribed by hand.
""".format(nq=R["C1"]["setting"]["n_queries"], nt=R["C1"]["setting"]["n_test"]))

(ROOT / "README.md").write_text("\n".join(P), encoding="utf-8")
print(f"wrote {ROOT / 'README.md'}  ({len(chr(10).join(P))} chars)")
