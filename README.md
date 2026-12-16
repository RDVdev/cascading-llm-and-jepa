# Cascading LLMs × JEPA — benchmark report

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


| rung | model | relative $/call | latency (s) |
|---|---|---|---|
| 0 | small-8B | 1.0 | 0.35 |
| 1 | mid-70B | 4.0 | 0.80 |
| 2 | large-70B | 8.0 | 1.40 |
| 3 | frontier-XL | 16.0 | 2.60 |

The standard ladder is `[0, 1, 2, 3]`; the 5th model is held out for the onboarding experiment (C5). Capability per task is the profile the synthetic world uses — a real deployment would replace it with logged model scores.


| task category | small-8B | mid-70B | large-70B | frontier-XL | code-specialist |

|---|---:|---:|---:|---:|---:|

| Factual QA | 0.88 | 0.94 | 0.97 | 0.99 | 0.90 |

| Summarization | 0.78 | 0.88 | 0.93 | 0.97 | 0.85 |

| Coding | 0.25 | 0.58 | 0.85 | 0.94 | 0.92 |

| Maths | 0.15 | 0.48 | 0.80 | 0.93 | 0.55 |

| Creative | 0.58 | 0.78 | 0.88 | 0.95 | 0.50 |


### Fairness protocol (identical for every method)

| item | value |
|---|---|
| preset | `quick`: 250 labelled queries, 800 validation, 1500 test |
| world | 5 models, 5 tasks, headroom `h = 1.5`, detectability `κ = 0.9`, seed 0 |
| cost weight | `λ = 0.02` per unit relative cost; latency weight `μ = 0.0` |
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

## 5. C1 — headline at h = 1.5, κ = 0.9

**Question.** At one well-defined world, which cascade gives the best
cost-aware utility? **Compared against:** every learned and label-free policy,
three fixed controls and two oracles. **Result:** AutoMix has the top point
estimate (0.751); JEPA is a close second (0.746) and the paired difference is
inside the noise (−0.0050 [−0.0134, +0.0039]).

### 5.1 Full leaderboard


| # | policy | utility | quality | cost | escalation | p95 latency |
|---|---|---|---|---|---|---|
| 1 | Oracle router (upper bound) | 0.853 | 0.935 | 4.12 | 0.000 | — |
| 2 | Oracle cascade (upper bound) | 0.821 | 0.918 | 4.87 | 0.561 | — |
| 3 | AutoMix (meta-verifier) | 0.751 | 0.864 | 5.63 | 0.482 | 4.81 |
| 4 | **JEPA Δ + energy** | 0.746 | 0.868 | 6.09 | 0.561 | 4.72 |
| 5 | JEPA Δ | 0.745 | 0.867 | 6.06 | 0.555 | 4.72 |
| 6 | Ridge Δ | 0.743 | 0.860 | 5.85 | 0.484 | 4.89 |
| 7 | Self-consistency | 0.739 | 0.853 | 5.69 | 0.493 | 4.81 |
| 8 | AutoMix (dispersion-only) | 0.739 | 0.853 | 5.69 | 0.493 | 4.81 |
| 9 | Unified cascade | 0.736 | 0.830 | 4.74 | 0.456 | 2.87 |
| 10 | MLP verifier | 0.735 | 0.845 | 5.51 | 0.490 | 4.40 |
| 11 | FrugalGPT (MLP) | 0.735 | 0.845 | 5.51 | 0.490 | 4.40 |
| 12 | JEPA verifier | 0.728 | 0.841 | 5.63 | 0.477 | 4.81 |
| 13 | Ridge verifier | 0.727 | 0.856 | 6.42 | 0.518 | 5.09 |
| 14 | FrugalGPT (ridge) | 0.727 | 0.856 | 6.42 | 0.518 | 5.09 |
| 15 | Mixture-of-Thoughts | 0.719 | 0.837 | 5.90 | 0.522 | 4.92 |
| 16 | MLP Δ | 0.686 | 0.770 | 4.20 | 0.363 | 3.06 |
| 17 | Random | 0.604 | 0.677 | 3.64 | 0.298 | 2.79 |
| 18 | Always frontier (rung 3) | 0.597 | 0.917 | 16.00 | 0.000 | 3.33 |
| 19 | Always cheap (rung 0) | 0.595 | 0.615 | 1.00 | 0.000 | 0.44 |

Top learned = **AutoMix (meta-verifier)**; JEPA's gain over always-cheap is +0.151; the gap to the cascade ceiling is 0.075. The two rows above JEPA are oracles that see the true quality and are not reachable by a cascade.

### 5.2 Paired comparisons (JEPA minus benchmark)


| comparison | Δ utility (95% CI) | reading |
|---|---|---|
| Mixture-of-Thoughts | +0.0269 [+0.0156, +0.0385] | JEPA better |
| FrugalGPT (ridge) | +0.0188 [+0.0097, +0.0282] | JEPA better |
| FrugalGPT (MLP) | +0.0114 [+0.0020, +0.0205] | JEPA better |
| Unified cascade | +0.0104 [+0.0010, +0.0201] | JEPA better |
| AutoMix (dispersion-only) | +0.0067 [-0.0035, +0.0171] | tie (CI includes 0) |
| AutoMix (meta-verifier) | -0.0050 [-0.0134, +0.0039] | tie (CI includes 0) |

**Reading:** JEPA significantly beats FrugalGPT, Unified and MoT here, but does *not* significantly beat AutoMix (it is marginally behind) or the free self-consistency baseline. The honest statement is **statistically tied with the strongest published cascade at the headline setting**.

![Cost-quality frontier at the headline setting (C1)](results/figures/C1_pareto.png)

![Headline utility leaderboard (C1)](results/figures/C1_bars.png)

### 5.3 Escalation AUROC


| stopping signal | AUROC |
|---|---|
| oracle (true gain) | 1.0000 |
| ridge-delta | 0.8176 |
| automix (-P) | 0.8152 |
| jepa-delta | 0.8138 |
| frugalgpt (-Qhat) | 0.7881 |
| mlp-verifier (-Q) | 0.7844 |
| jepa-verifier (-Q) | 0.7812 |
| self-consistency | 0.7594 |
| mot (-agreement) | 0.7226 |
| mlp-delta | 0.6999 |

### 5.4 Quality-head diagnostics


| verifier head | R² | MAE | ECE | Spearman |
|---|---|---|---|---|
| jepa-verifier | 0.5356 | 0.1284 | 0.0214 | 0.6255 |
| mlp-verifier | 0.5112 | 0.1251 | 0.0343 | 0.5619 |
| ridge-verifier | 0.4664 | 0.1617 | 0.0466 | 0.6339 |

The JEPA quality head is the most accurate and best calibrated; ridge has a slightly higher rank correlation.

### 5.5 Router study (reported separately)

`mu` = mean chosen-model quality, `Vr` = quality / best single model, `Ep` = softmax routing entropy. A router is not a cascade.


| router | utility | quality `mu` | `Vr` | `Ep` | cost |
|---|---|---|---|---|---|
| Oracle router (upper bound) | 0.853 | 0.935 | 1.020 | 1.971 | 4.12 |
| JEPA router | 0.755 | 0.867 | 0.945 | 1.986 | 5.56 |
| Linear router | 0.749 | 0.852 | 0.929 | 1.984 | 5.12 |
| MLP router | 0.749 | 0.851 | 0.929 | 1.981 | 5.14 |
| routereval-a3m | 0.740 | 0.841 | 0.917 | 1.982 | 5.04 |
| routereval-knn | 0.738 | 0.839 | 0.915 | 1.982 | 5.03 |
| routereval-cluster | 0.732 | 0.844 | 0.920 | 1.992 | 5.60 |
| HybridLLM | 0.690 | 0.843 | 0.919 | 0.638 | 7.64 |
| routereval-random | 0.659 | 0.751 | 0.819 | 1.955 | 4.59 |
| routereval-r_o | 0.597 | 0.917 | 1.000 | 0.000 | 16.00 |

`r_o` (best single model) has high quality but poor utility because it always calls the expensive model. HybridLLM's hard threshold gives it much lower `Ep` than the soft routers.

---

## 6. C8 — head-to-head with published cascades over six worlds

**Question.** Does JEPA beat the published cascades *on average*, not just at
one setting? **Compared against:** FrugalGPT, AutoMix, MoT and Unified in six
separately trained worlds (`h ∈ {0, 1.5, 3} × κ ∈ {0.4, 0.9}`). **Result: it
does not** — AutoMix is the strongest cascade on average.

### 6.1 Win / tie / loss against JEPA


| benchmark | JEPA wins | ties | benchmark wins | mean utility | mean AUROC |
|---|---|---|---|---|---|
| AutoMix (meta-verifier) | 0 | 2 | 4 | 0.738 | 0.8278 |
| AutoMix (dispersion-only) | 3 | 0 | 3 | 0.734 | 0.7750 |
| Unified cascade | 4 | 0 | 2 | 0.722 | 0.7321 |
| FrugalGPT (MLP) | 5 | 1 | 0 | 0.716 | 0.7893 |
| FrugalGPT (ridge) | 3 | 3 | 0 | 0.715 | 0.7927 |
| Mixture-of-Thoughts | 5 | 0 | 1 | 0.709 | 0.7286 |
| **JEPA Δ + energy** | — | — | — | **0.728** | **0.8060** |

A *benchmark win* is a result **against JEPA**. AutoMix wins 4, ties 2, loses 0 against JEPA and has the highest mean utility and AUROC.

### 6.2 Mean utility over all six settings


| method | mean utility | mean AUROC |
|---|---|---|
| AutoMix (meta-verifier) | 0.738 | 0.8278 |
| Self-consistency | 0.734 | 0.7750 |
| AutoMix (dispersion-only) | 0.734 | 0.7750 |
| JEPA Δ | 0.729 | 0.8066 |
| JEPA Δ + energy | 0.728 | 0.8060 |
| Ridge Δ | 0.726 | 0.8174 |
| Unified cascade | 0.722 | 0.7321 |
| MLP verifier | 0.716 | 0.7893 |
| FrugalGPT (MLP) | 0.716 | 0.7893 |
| Ridge verifier | 0.715 | 0.7927 |
| FrugalGPT (ridge) | 0.715 | 0.7927 |
| Mixture-of-Thoughts | 0.709 | 0.7286 |
| MLP Δ | 0.677 | 0.7173 |
| Random | 0.599 | 0.4829 |

### 6.3 Utility by setting


| h | κ | JEPA Δ + energy | AutoMix (meta-verifier) | Self-consistency | FrugalGPT (ridge) | Mixture-of-Thoughts | Unified cascade | Ridge Δ | MLP Δ |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.4 | 0.755 | 0.762 | 0.731 | 0.750 | 0.704 | 0.772 | 0.753 | 0.733 |
| 0.0 | 0.9 | 0.755 | 0.762 | 0.731 | 0.750 | 0.704 | 0.772 | 0.753 | 0.733 |
| 1.5 | 0.4 | 0.731 | 0.730 | 0.739 | 0.702 | 0.715 | 0.725 | 0.720 | 0.656 |
| 1.5 | 0.9 | 0.746 | 0.751 | 0.739 | 0.727 | 0.719 | 0.736 | 0.743 | 0.686 |
| 3.0 | 0.4 | 0.657 | 0.697 | 0.734 | 0.653 | 0.708 | 0.651 | 0.670 | 0.600 |
| 3.0 | 0.9 | 0.722 | 0.726 | 0.733 | 0.708 | 0.705 | 0.679 | 0.720 | 0.655 |

The two `h=0` rows are identical by construction: when nothing is hidden, detectability cannot matter.

### 6.4 Paired differences vs JEPA by setting

Each cell is JEPA's paired TEST utility difference (with 95% CI); positive means JEPA is better.


| h | κ | AutoMix (meta-verifier) | Self-consistency | FrugalGPT (ridge) | Mixture-of-Thoughts | Unified cascade | Ridge Δ |
|---|---|---|---|---|---|---|---|
| 0.0 | 0.4 | -0.007 [-0.012, -0.002] | +0.024 [+0.018, +0.031] | +0.005 [+0.000, +0.010] | +0.051 [+0.044, +0.059] | -0.017 [-0.022, -0.011] | +0.002 [-0.002, +0.007] |
| 0.0 | 0.9 | -0.007 [-0.012, -0.002] | +0.024 [+0.018, +0.031] | +0.005 [+0.000, +0.010] | +0.051 [+0.044, +0.059] | -0.017 [-0.022, -0.011] | +0.002 [-0.002, +0.007] |
| 1.5 | 0.4 | +0.001 [-0.008, +0.011] | -0.008 [-0.018, +0.002] | +0.029 [+0.018, +0.038] | +0.016 [+0.005, +0.028] | +0.006 [-0.003, +0.015] | +0.011 [+0.002, +0.020] |
| 1.5 | 0.9 | -0.005 [-0.013, +0.004] | +0.007 [-0.003, +0.017] | +0.019 [+0.010, +0.028] | +0.027 [+0.016, +0.039] | +0.010 [+0.001, +0.020] | +0.003 [-0.005, +0.011] |
| 3.0 | 0.4 | -0.041 [-0.056, -0.026] | -0.077 [-0.093, -0.062] | +0.004 [-0.013, +0.020] | -0.051 [-0.068, -0.034] | +0.006 [-0.010, +0.023] | -0.013 [-0.028, +0.001] |
| 3.0 | 0.9 | -0.004 [-0.017, +0.010] | -0.010 [-0.025, +0.004] | +0.014 [+0.001, +0.027] | +0.017 [+0.001, +0.034] | +0.043 [+0.029, +0.058] | +0.002 [-0.009, +0.013] |

![Head-to-head with published cascades (C8)](results/figures/C8_benchmark.png)

---

## 7. C9 — per-category benchmark (the redesigned core)

**Question.** The pooled leaderboard hides *where* a method works. Which of
factual QA, summarization, coding, maths and creative writing benefits from each
cascade? **Compared against:** every cascade, tuned **within each category on
validation** and evaluated once on that category's stratified test slice
(300 queries per category). Oracles are upper bounds. **Result:** the winner is
category-dependent — see the table below.

### 7.1 JEPA vs the strongest published cascade, per category


| category | n test | JEPA utility | best published | which method | always-cheap | oracle cascade |
|---|---|---|---|---|---|---|
| Factual QA | 300 | 0.880 | 0.884 | AutoMix (meta-verifier) | 0.875 | 0.917 |
| Summarization | 300 | 0.827 | 0.842 | AutoMix (meta-verifier) | 0.796 | 0.891 |
| Coding | 300 | 0.655 | 0.639 | AutoMix (meta-verifier) | 0.362 | 0.741 |
| Maths | 300 | 0.594 | 0.635 | Unified cascade | 0.295 | 0.708 |
| Creative | 300 | 0.770 | 0.778 | AutoMix (meta-verifier) | 0.648 | 0.846 |

At this setting JEPA leads 1 of 5 categories (Coding) and trails in 4 (Factual QA, Summarization, Maths, Creative). Factual QA and summarization have little headroom (the cheap model is already strong); coding and maths are where answer-aware evidence matters most.

### 7.2 Per-category detail (headline methods)


| category | method | utility | quality | cost | escalation | frontier AUC | Δ vs JEPA |
|---|---|---|---|---|---|---|---|
| Factual QA | JEPA Δ + energy | 0.880 | 0.917 | 1.88 | 0.167 | 0.948 | reference |
| Factual QA | AutoMix (meta-verifier) | 0.884 | 0.914 | 1.47 | 0.083 | 0.952 | -0.005 [-0.015, +0.006] |
| Factual QA | FrugalGPT (ridge) | 0.881 | 0.910 | 1.45 | 0.107 | 0.948 | -0.001 [-0.010, +0.009] |
| Factual QA | Self-consistency | 0.869 | 0.930 | 3.05 | 0.280 | 0.947 | +0.011 [-0.006, +0.028] |
| Factual QA | Unified cascade | 0.877 | 0.900 | 1.16 | 0.030 | 0.936 | +0.003 [-0.007, +0.014] |
| Factual QA | Always cheap (rung 0) | 0.875 | 0.895 | 1.00 | 0.000 | — | — |
| Factual QA | Oracle cascade (upper bound) | 0.917 | 0.960 | 2.13 | 0.223 | — | — |
| Summarization | JEPA Δ + energy | 0.827 | 0.891 | 3.17 | 0.317 | 0.917 | reference |
| Summarization | AutoMix (meta-verifier) | 0.842 | 0.886 | 2.21 | 0.217 | 0.921 | -0.015 [-0.032, +0.002] |
| Summarization | FrugalGPT (ridge) | 0.830 | 0.873 | 2.13 | 0.197 | 0.914 | -0.003 [-0.019, +0.014] |
| Summarization | Self-consistency | 0.827 | 0.897 | 3.51 | 0.320 | 0.913 | +0.000 [-0.020, +0.019] |
| Summarization | Unified cascade | 0.796 | 0.830 | 1.69 | 0.120 | 0.889 | +0.031 [+0.010, +0.051] |
| Summarization | Always cheap (rung 0) | 0.796 | 0.816 | 1.00 | 0.000 | — | — |
| Summarization | Oracle cascade (upper bound) | 0.891 | 0.946 | 2.77 | 0.343 | — | — |
| Coding | JEPA Δ + energy | 0.655 | 0.838 | 9.15 | 0.810 | 0.837 | reference |
| Coding | AutoMix (meta-verifier) | 0.639 | 0.831 | 9.61 | 0.820 | 0.816 | +0.017 [-0.005, +0.037] |
| Coding | FrugalGPT (ridge) | 0.611 | 0.817 | 10.28 | 0.800 | 0.807 | +0.044 [+0.020, +0.069] |
| Coding | Self-consistency | 0.639 | 0.804 | 8.27 | 0.717 | 0.818 | +0.017 [-0.009, +0.042] |
| Coding | Unified cascade | 0.633 | 0.797 | 8.23 | 0.797 | 0.828 | +0.023 [-0.001, +0.047] |
| Coding | Always cheap (rung 0) | 0.362 | 0.382 | 1.00 | 0.000 | — | — |
| Coding | Oracle cascade (upper bound) | 0.741 | 0.884 | 7.17 | 0.837 | — | — |
| Maths | JEPA Δ + energy | 0.594 | 0.786 | 9.64 | 0.813 | 0.806 | reference |
| Maths | AutoMix (meta-verifier) | 0.608 | 0.824 | 10.80 | 0.857 | 0.794 | -0.015 [-0.041, +0.009] |
| Maths | FrugalGPT (ridge) | 0.571 | 0.771 | 9.97 | 0.797 | 0.777 | +0.022 [-0.004, +0.049] |
| Maths | Self-consistency | 0.595 | 0.788 | 9.64 | 0.760 | 0.786 | -0.001 [-0.030, +0.025] |
| Maths | Unified cascade | 0.635 | 0.812 | 8.83 | 0.787 | 0.776 | -0.041 [-0.070, -0.015] |
| Maths | Always cheap (rung 0) | 0.295 | 0.315 | 1.00 | 0.000 | — | — |
| Maths | Oracle cascade (upper bound) | 0.708 | 0.874 | 8.28 | 0.860 | — | — |
| Creative | JEPA Δ + energy | 0.770 | 0.837 | 3.33 | 0.437 | 0.896 | reference |
| Creative | AutoMix (meta-verifier) | 0.778 | 0.866 | 4.41 | 0.427 | 0.886 | -0.008 [-0.028, +0.014] |
| Creative | FrugalGPT (ridge) | 0.753 | 0.827 | 3.71 | 0.410 | 0.872 | +0.018 [-0.006, +0.040] |
| Creative | Self-consistency | 0.766 | 0.889 | 6.13 | 0.550 | 0.881 | +0.004 [-0.018, +0.027] |
| Creative | Unified cascade | 0.748 | 0.822 | 3.67 | 0.483 | 0.873 | +0.022 [+0.001, +0.042] |
| Creative | Always cheap (rung 0) | 0.648 | 0.668 | 1.00 | 0.000 | — | — |
| Creative | Oracle cascade (upper bound) | 0.846 | 0.925 | 3.99 | 0.540 | — | — |

`Δ vs JEPA` is the paired bootstrap difference on per-query utility; a positive value means **JEPA is better**. The full 95-row table (all methods, IBC/Δ_IBC, Quality@budget and Cost@target) is in `results/quick.json` under `C9.rows`.

### 7.3 FrugalGPT-style budgeted metrics (macro-average over categories)


| method | quality @ cost ≤ 4 | cost @ quality 0.85 | frontier AUC |
|---|---|---|---|
| JEPA Δ + energy | 0.789 | 6.38 | 0.880 |
| AutoMix (meta-verifier) | 0.780 | 7.19 | 0.874 |
| FrugalGPT (ridge) | 0.770 | 7.02 | 0.864 |
| Self-consistency | 0.757 | 8.07 | 0.869 |

### 7.4 Macro-average and head-to-head counts


| method | macro utility | macro quality | macro cost | macro AUC | JEPA wins | ties | losses |
|---|---|---|---|---|---|---|---|
| AutoMix (meta-verifier) | 0.750 | 0.864 | 5.70 | 0.874 | 1 | 1 | 3 |
| JEPA Δ + energy | 0.745 | 0.854 | 5.43 | 0.880 | 0 | 5 | 0 |
| JEPA Δ | 0.745 | 0.853 | 5.41 | 0.881 | 0 | 5 | 0 |
| Ridge Δ | 0.742 | 0.865 | 6.15 | 0.881 | 1 | 2 | 2 |
| AutoMix (dispersion-only) | 0.739 | 0.861 | 6.12 | 0.869 | 2 | 3 | 0 |
| Self-consistency | 0.739 | 0.861 | 6.12 | 0.869 | 2 | 3 | 0 |
| Unified cascade | 0.738 | 0.832 | 4.71 | 0.860 | 3 | 1 | 1 |
| FrugalGPT (MLP) | 0.738 | 0.856 | 5.91 | 0.867 | 3 | 2 | 0 |
| MLP verifier | 0.738 | 0.856 | 5.91 | 0.867 | 3 | 2 | 0 |
| Mixture-of-Thoughts | 0.731 | 0.856 | 6.25 | 0.864 | 4 | 0 | 1 |
| FrugalGPT (ridge) | 0.729 | 0.839 | 5.51 | 0.864 | 3 | 2 | 0 |
| Ridge verifier | 0.729 | 0.839 | 5.51 | 0.864 | 3 | 2 | 0 |
| JEPA verifier | 0.727 | 0.846 | 5.92 | 0.870 | 4 | 1 | 0 |
| MLP Δ | 0.690 | 0.800 | 5.47 | 0.847 | 5 | 0 | 0 |
| Random | 0.632 | 0.715 | 4.15 | 0.791 | 5 | 0 | 0 |

The per-category W/T/L columns count the five categories; a win needs |Δ utility| > 0.005. This table, not the pooled C1 ranking, is the honest place to decide where JEPA works. Note the nuance: JEPA has the **highest macro frontier AUC** (0.880 vs AutoMix's 0.874) but a lower macro utility at the chosen operating point (0.745 vs 0.750) — its cheaper points are better, its selected escalation bias is not.

![Per-category utility and paired W/T/L (C9)](results/figures/C9_categories.png)

---

## 8. C10 — tuned model / configuration comparison

**Question.** C1–C9 compare method *mechanisms*. Are the conclusions robust when
each method is allowed a small hyper-parameter grid? **Compared against:** JEPA
energy weight `β`, verifier ridge strength / MLP width, FrugalGPT scorer type,
AutoMix meta-verifier width, and a cluster-router probe. Each configuration's
escalation bias is selected on **validation only**; the table reports the
validation score and the single TEST evaluation of that selected config.


| method | best config (on VAL) | VAL utility | TEST utility | TEST quality | TEST cost |
|---|---|---|---|---|---|
| JEPA delta + energy | beta=0.00 | 0.744 | 0.745 | 0.867 | 6.06 |
| ridge verifier | alpha=0.3 | 0.736 | 0.734 | 0.834 | 4.99 |
| MLP verifier | hid=128 | 0.741 | 0.741 | 0.871 | 6.49 |
| FrugalGPT | mlp-hid=128 | 0.741 | 0.741 | 0.871 | 6.49 |
| AutoMix | meta-hid=128 | 0.753 | 0.763 | 0.886 | 6.18 |

Full grid (every config, not just the winner) is in `C10.rows`. Tuned baselines are **allowed to win**: where a tuned FrugalGPT or AutoMix configuration beats JEPA on validation, that is what the table shows.

![Default vs best-on-validation configurations (C10)](results/figures/C10_configs.png)

---

## 9. C2–C7 — mechanism benchmarks

These blocks explain *why* the head-to-head results come out the way they do.
They are not extra leaderboards; each isolates one design decision.

### 9.1 C2 — phase diagram: when does answer-aware cascading help?

Grid `h ∈ {0,1,2,3} × κ ∈ {0.1,0.4,0.7,1.0}`, 16 separately trained worlds.
Mean utility by headroom (averaged over κ):


| h | JEPA | best classical | best published | self-consistency | best router | oracle cascade | always-cheap |
|---|---|---|---|---|---|---|---|
| 0.0 | 0.755 | 0.753 | 0.772 (unified) | 0.731 | 0.812 | 0.798 | 0.619 |
| 1.0 | 0.744 | 0.740 | 0.749 (unified) | 0.736 | 0.788 | 0.812 | 0.605 |
| 2.0 | 0.708 | 0.738 | 0.741 (automix) | 0.738 | 0.719 | 0.827 | 0.584 |
| 3.0 | 0.675 | 0.733 | 0.734 (automix) | 0.733 | 0.662 | 0.834 | 0.564 |

Utility drop from `h=0` to `h=3`: the best router loses ~0.150, JEPA ~0.080,
while self-consistency is flat. At `h=0` the query reveals the hidden component
so routing is nearly optimal; from `h=2` on, self-consistency wins because it
never relied on the query channel. This is the central empirical claim.

#### 9.1.1 All 16 cells


| h | κ | JEPA | best classical | best published | self-cons. | cheap | oracle cascade | best router |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.10 | 0.755 | 0.753 | 0.772 (unified) | 0.731 | 0.619 | 0.798 | 0.812 |
| 0.0 | 0.40 | 0.755 | 0.753 | 0.772 (unified) | 0.731 | 0.619 | 0.798 | 0.812 |
| 0.0 | 0.70 | 0.755 | 0.753 | 0.772 (unified) | 0.731 | 0.619 | 0.798 | 0.812 |
| 0.0 | 1.00 | 0.755 | 0.753 | 0.772 (unified) | 0.731 | 0.619 | 0.798 | 0.812 |
| 1.0 | 0.10 | 0.736 | 0.736 | 0.736 (automix_nolabel) | 0.736 | 0.605 | 0.812 | 0.787 |
| 1.0 | 0.40 | 0.745 | 0.736 | 0.746 (unified) | 0.736 | 0.605 | 0.812 | 0.788 |
| 1.0 | 0.70 | 0.745 | 0.743 | 0.757 (unified) | 0.736 | 0.605 | 0.812 | 0.788 |
| 1.0 | 1.00 | 0.748 | 0.746 | 0.758 (unified) | 0.736 | 0.605 | 0.812 | 0.788 |
| 2.0 | 0.10 | 0.671 | 0.738 | 0.738 (automix_nolabel) | 0.738 | 0.584 | 0.827 | 0.719 |
| 2.0 | 0.40 | 0.706 | 0.738 | 0.738 (automix_nolabel) | 0.738 | 0.584 | 0.827 | 0.719 |
| 2.0 | 0.70 | 0.718 | 0.738 | 0.738 (automix) | 0.738 | 0.584 | 0.827 | 0.719 |
| 2.0 | 1.00 | 0.737 | 0.738 | 0.752 (automix) | 0.738 | 0.584 | 0.827 | 0.719 |
| 3.0 | 0.10 | 0.614 | 0.734 | 0.734 (automix_nolabel) | 0.734 | 0.564 | 0.834 | 0.661 |
| 3.0 | 0.40 | 0.657 | 0.734 | 0.734 (automix_nolabel) | 0.734 | 0.564 | 0.834 | 0.662 |
| 3.0 | 0.70 | 0.705 | 0.733 | 0.733 (automix_nolabel) | 0.733 | 0.564 | 0.834 | 0.664 |
| 3.0 | 1.00 | 0.725 | 0.733 | 0.734 (automix) | 0.733 | 0.564 | 0.834 | 0.661 |

![Phase heatmap over headroom x detectability (C2)](results/figures/C2_phase.png)


### 9.2 C3 — label efficiency

Mean over 2 seeds at `h=1.5, κ=0.9`:


| labels | Δ-head R² | JEPA Δ | MLP Δ | ridge Δ | self-cons. | FrugalGPT | AutoMix | MoT | Unified | always-cheap |
|---|---|---|---|---|---|---|---|---|---|---|
| 40 | 0.2079 | 0.709 | 0.682 | 0.674 | 0.734 | 0.676 | 0.695 | 0.713 | 0.704 | 0.604 |
| 80 | 0.3208 | 0.717 | 0.706 | 0.719 | 0.734 | 0.710 | 0.735 | 0.713 | 0.723 | 0.604 |
| 160 | 0.3903 | 0.732 | 0.690 | 0.740 | 0.734 | 0.727 | 0.743 | 0.713 | 0.724 | 0.604 |
| 320 | 0.4056 | 0.719 | 0.696 | 0.746 | 0.734 | 0.733 | 0.752 | 0.713 | 0.737 | 0.604 |

JEPA beats a from-scratch raw-feature Δ head at every budget. It does **not** beat every method: AutoMix is better at 160 and 320 labels.

#### 9.2.1 Sufficiency ablation (same benchmark)

`recon` keeps the sufficiency decoder, `no-recon` removes it, `random-enc` freezes a random encoder. Averages over budgets and both seeds:


| variant | Δ-head R² | quality-head R² |
|---|---|---|
| no-recon | 0.3169 | 0.3419 |
| random-enc | 0.2953 | 0.4066 |
| recon | 0.3813 | 0.3716 |

![Utility vs label budget (C3)](results/figures/C3_labels.png)

### 9.3 C4 — ladder design


| ladder | costs | JEPA | best classical | best published | best router | oracle cascade | oracle router | always-cheap | oracle gap |
|---|---|---|---|---|---|---|---|---|---|
| [0, 1, 2, 3] | [1.0, 4.0, 8.0, 16.0] | 0.741 | 0.743 | 0.751 | 0.764 | 0.821 | 0.853 | 0.595 | 0.080 |
| [0, 1, 3] | [1.0, 4.0, 16.0] | 0.722 | 0.738 | 0.740 | 0.725 | 0.797 | 0.818 | 0.595 | 0.075 |
| [0, 2, 3] | [1.0, 8.0, 16.0] | 0.721 | 0.734 | 0.747 | 0.746 | 0.799 | 0.818 | 0.595 | 0.078 |
| [0, 3] | [1.0, 16.0] | 0.701 | 0.705 | 0.709 | 0.697 | 0.746 | 0.754 | 0.595 | 0.044 |
| [0, 1, 2] | [1.0, 4.0, 8.0] | 0.744 | 0.759 | 0.767 | 0.751 | 0.820 | 0.849 | 0.595 | 0.076 |
| [1, 2, 3] | [4.0, 8.0, 16.0] | 0.745 | 0.749 | 0.742 | 0.743 | 0.792 | 0.820 | 0.713 | 0.047 |

C4 refits every head *per ladder*, so its `[0,1,2,3]` row need not match C1. Within C4, JEPA is not the best cascade on any ladder.

![Ladder design comparison (C4)](results/figures/C4_ladder.png)

### 9.4 C5 — onboarding a held-out model

Insert the 5th model after rung 1 (ladder `[0,1,4,2,3]`).


| logged queries | JEPA embed R² | untrained slot R² | MLP Δ R² | ridge Δ R² | JEPA utility | untrained-slot utility | MLP utility | always-cheap |
|---|---|---|---|---|---|---|---|---|
| 8 | 0.0280 | 0.0944 | -0.6168 | -0.3628 | 0.724 | 0.725 | 0.595 | 0.595 |
| 16 | 0.0704 | 0.0944 | -0.1315 | -0.2843 | 0.724 | 0.725 | 0.600 | 0.595 |
| 32 | 0.1102 | 0.0944 | 0.0878 | -0.1566 | 0.725 | 0.725 | 0.621 | 0.595 |
| 64 | 0.1510 | 0.0944 | 0.0591 | -0.5160 | 0.727 | 0.725 | 0.650 | 0.595 |
| 128 | 0.1483 | 0.0944 | 0.1087 | -0.0837 | 0.726 | 0.725 | 0.663 | 0.595 |

The fitted slot only beats the untrained placeholder from ~64 logs; a from-scratch raw-feature Δ head is worse than doing nothing at 8–16 logs.

![Onboarding a held-out model (C5)](results/figures/C5_onboarding.png)

### 9.5 C6 — latency pressure

`μ` is an added penalty per unit latency. Utility and p95 latency:


| μ | JEPA Δ + energy | AutoMix (meta-verifier) | Self-consistency | FrugalGPT (ridge) | Unified cascade | cheap |
|---|---|---|---|---|---|---|
| 0.00 | 0.746 | 0.751 | 0.739 | 0.727 | 0.736 | — |
| 0.01 | 0.733 | 0.739 | 0.727 | 0.714 | 0.725 | — |
| 0.05 | 0.689 | 0.698 | 0.684 | 0.672 | 0.684 | — |
| 0.20 | 0.577 | 0.567 | 0.550 | 0.557 | 0.557 | — |


| μ | JEPA Δ + energy p95 | AutoMix (meta-verifier) p95 | Self-consistency p95 | FrugalGPT (ridge) p95 | Unified cascade p95 | cheap p95 |
|---|---|---|---|---|---|---|
| 0.00 | 4.72 | 4.81 | 4.81 | 5.09 | 2.87 | — |
| 0.01 | 4.72 | 4.81 | 4.81 | 5.00 | 2.87 | — |
| 0.05 | 2.55 | 2.80 | 3.16 | 3.16 | 2.87 | — |
| 0.20 | 1.32 | 2.53 | 1.41 | 1.91 | 2.10 | — |

JEPA utility falls 0.746→0.577 as `μ` goes 0→0.2 while p95 latency drops 4.72→1.32 s. AutoMix is ahead at mu <= 0.05, behind at `mu=0.2`.

![Utility and p95 latency under latency penalty (C6)](results/figures/C6_latency.png)

### 9.6 C7 — is the pretraining objective doing the work?


| variant | JEPA Δ utility | JEPA verifier | Δ-head R² | quality-head R² | escalation AUROC | always-cheap |
|---|---|---|---|---|---|---|
| full (SSL + sufficiency) | 0.746 | 0.728 | 0.4316 | 0.5132 | 0.8138 | 0.595 |
| no sufficiency term | 0.721 | 0.714 | 0.3047 | 0.4102 | 0.7867 | 0.595 |
| random frozen encoder | 0.735 | 0.715 | 0.3889 | 0.3824 | 0.7844 | 0.595 |

The sufficiency term accounts for most of the quality-head R² gain over a random encoder. **Do not claim the energy head improves utility**: `JEPA delta + energy` and `JEPA delta` are indistinguishable here.

![Pretraining-objective ablation (C7)](results/figures/C7_ablation.png)

---

## 10. One concrete JEPA embedding

This is a real trained state from the C1 world, not a diagram. The model sees a
`32`-dimensional query embedding `q` and a `16`-dimensional answer embedding
`r0` from the cheap model (`small-8B`). The state encoder produces a
`64`-dimensional latent `z = E(q, r0)`; the world model predicts the state after
calling the next model (`mid-70B`) as `ẑ = T(z, e_m)`.


**Query `q[0:8]` (first 8 of 32):** `[-0.256, -0.05, 0.209, -0.11, -1.179, -0.253, 2.036, 0.776]`

**Answer `r0[0:8]` (first 8 of 16):** `[-0.382, -0.82, -0.781, 0.837, -0.636, -0.983, -0.981, 0.774]`

**State `z(q,r0)[0:8]` (first 8 of 64):** `[0.875, 1.009, -1.301, 2.027, 1.066, -0.342, -1.031, -0.222]`

**After the next rung `z(q,r1)[0:8]`:** `[0.562, 0.784, -1.199, 1.612, 1.025, -0.279, -1.21, -0.576]`

**Predicted `ẑ[0:8]`:** `[0.488, 0.766, -1.297, 1.631, 1.082, -0.113, -0.969, -0.42]`


| quantity | value | what it means |
|---|---|---|
| state prediction error `‖ẑ − z1‖₂` | 1.404 | the transition's residual; the energy head learns to anticipate it |
| decode error `‖dec(z) − r0‖₂` | 0.428 | stage-1 sufficiency decoder rebuilds the answer, so `z` keeps answer-specific evidence |
| predicted gain Δ̂ | -0.042 | the delta head's estimate of quality gain from escalating |
| true gain | -0.027 | actual `Q(next) − Q(current)` for this query |
| learned energy | -3.388 | auxiliary score fed to the decision with small weight β |

**Which latent dimensions drove this decision.** The attribution is the first-order gradient of the delta head's output with respect to `z` at this point, times the state value (a faithful local sensitivity, since the head is an MLP):


| dim | z value | ∂Δ̂/∂z | contribution |
|---|---|---|---|
| 37 | 1.457 | -0.075 | -0.109 |
| 39 | 1.846 | +0.046 | +0.085 |
| 21 | -1.443 | +0.045 | -0.065 |
| 58 | -1.500 | -0.035 | +0.052 |
| 2 | -1.301 | +0.032 | -0.042 |
| 47 | -1.497 | -0.028 | +0.042 |
| 3 | 2.027 | +0.020 | +0.041 |
| 23 | 1.354 | +0.030 | +0.040 |

---

## 12. Figure index

All figures are embedded inline in their sections above. Source files: [`results/figures/`](results/figures/).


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
| preset | `quick` (250 labelled, 1500 test queries) |
| blocks | C1–C10 + one reproducible embedding example |
| runtime | ≈ 9 min on CPU |

All numbers in this README are read programmatically from `results/quick.json`;
none were transcribed by hand.
