# Results: Cascading LLMs × JEPA vs published baselines

This document collects every number from the benchmark suite in one place: the
JEPA cascade against classical baselines, the published cascading methods
(FrugalGPT, AutoMix, Mixture-of-Thoughts, Unified cascade routing), the
RouterEval router suite, and HybridLLM. All values come from
`results/quick.json`, produced by:

```bash
python src/run_experiments.py --quick --figures
```

The suite is a **synthetic, controlled testbed**, not a real-LLM evaluation.
Every method sees the same queries, the same labels, the same ladder, and the
same validation/test split. The published methods are faithful **offline
analogues on logged embeddings**, not prompt-level reimplementations — see
[Limitations](#limitations) before citing anything.

---

## 1. What is being compared

| family | methods |
|---|---|
| **JEPA cascade** | `JEPA Δ + energy`, `JEPA Δ` (no energy), `JEPA verifier`, `JEPA router` |
| **Classical learned** | ridge Δ, MLP Δ, ridge verifier, MLP verifier |
| **Label-free** | self-consistency (sample dispersion), random escalation |
| **Published cascades** | FrugalGPT (ridge scorer), FrugalGPT (MLP scorer), AutoMix (meta-verifier), AutoMix (dispersion-only), Mixture-of-Thoughts, Unified cascade routing |
| **Routers** | RouterEval: linear, MLP, cosine-kNN, KMeans-cluster, A3M weighted-kNN, `r_o`, random; HybridLLM |
| **Controls / oracles** | always-cheap, always-frontier, oracle router, oracle cascade (upper bounds) |

### Setup

| item | value |
|---|---|
| preset | `quick`: 1500 train / 800 val / 1500 test, 250 labelled queries, 12 stage-1 epochs |
| world | 5 models, 5 tasks, headroom `h = 1.5`, detectability `κ = 0.9`, seed 0 |
| standard ladder | `[0, 1, 2, 3]`, costs `[1, 4, 8, 16]` |
| cost weight | `λ = 0.02` per unit cost |
| utility | `Q − λ·cost` |
| label budget | 250 queries = 250 × all rungs × outcomes (not 250 rows per method) |
| selection | operating point tuned on validation, evaluated once on test |
| CIs | paired bootstrap over test queries, 2000 resamples |

Each learned policy tunes a single additive bias on its escalation score on the
validation split. Pareto curves keep only validation-non-dominated points. The
JEPA family uses `escalate iff Δ̂ > λ·Δcost (+ β·Ê)`; the published methods use
their own mechanism (scorer threshold, meta-verifier, sample agreement, router +
verifier) under the same label budget (where they learn) and the same
validation-tuned operating point. Label-free methods (self-consistency, AutoMix
dispersion-only, MoT) never see the labels.

---

## 2. C1 — headline at `h = 1.5`, `κ = 0.9`

JEPA is the **top learned cascade** (rank 3 overall; the two rows above it are
oracles that use the true `Q` and are upper bounds, not reachable by a cascade).
But the margin over AutoMix is a statistical tie.

### 2.1 Full leaderboard

| # | policy | utility | quality | cost | escalation | p95 latency |
|---:|---|---:|---:|---:|---:|---:|
| 1 | oracle router | 0.8501 | 0.9314 | 4.063 | 0.000 | — |
| 2 | oracle cascade | 0.8175 | 0.9152 | 4.885 | 0.541 | — |
| 3 | **JEPA delta + energy** | **0.7403** | 0.8564 | 5.805 | 0.520 | 4.89 |
| 4 | JEPA delta | 0.7399 | 0.8556 | 5.787 | 0.518 | 4.88 |
| 5 | AutoMix (meta-verifier) | 0.7394 | 0.8510 | 5.581 | 0.460 | 4.95 |
| 6 | self-consistency | 0.7326 | 0.8486 | 5.797 | 0.489 | 4.90 |
| 7 | AutoMix (dispersion-only) | 0.7326 | 0.8486 | 5.797 | 0.489 | 4.90 |
| 8 | ridge delta (raw) | 0.7305 | 0.8426 | 5.608 | 0.448 | 5.04 |
| 9 | Unified cascade routing | 0.7295 | 0.8233 | 4.693 | 0.447 | 2.95 |
| 10 | MLP verifier | 0.7255 | 0.8069 | 4.069 | 0.409 | 2.72 |
| 11 | FrugalGPT (MLP scorer) | 0.7255 | 0.8069 | 4.069 | 0.409 | 2.72 |
| 12 | JEPA verifier | 0.7234 | 0.8432 | 5.987 | 0.476 | 4.95 |
| 13 | ridge verifier | 0.7227 | 0.8494 | 6.333 | 0.497 | 5.29 |
| 14 | FrugalGPT (ridge scorer) | 0.7227 | 0.8494 | 6.333 | 0.497 | 5.29 |
| 15 | Mixture-of-Thoughts | 0.7109 | 0.8239 | 5.651 | 0.501 | 4.88 |
| 16 | MLP delta (raw) | 0.6891 | 0.7852 | 4.805 | 0.405 | 4.85 |
| 17 | random | 0.6098 | 0.6704 | 3.029 | 0.258 | 2.58 |
| 18 | always stop at rung 0 | 0.6067 | 0.6267 | 1.000 | 0.000 | 0.45 |
| 19 | always call the last rung | 0.5879 | 0.9079 | 16.000 | 0.000 | 3.34 |

Context: 51.7 % of test queries genuinely benefit from escalating 0→1;
JEPA's gain over always-cheap is **+0.134**; the gap to the cascade ceiling is
**0.077**.

### 2.2 Paired comparisons (JEPA minus benchmark)

| comparison | mean Δ utility | 95 % CI | reading |
|---|---:|---|---|
| JEPA − Mixture-of-Thoughts | +0.0294 | [+0.0182, +0.0408] | JEPA better |
| JEPA − FrugalGPT (ridge scorer) | +0.0176 | [+0.0084, +0.0273] | JEPA better |
| JEPA − FrugalGPT (MLP scorer) | +0.0148 | [+0.0054, +0.0239] | JEPA better |
| JEPA − Unified cascade routing | +0.0108 | [+0.0014, +0.0208] | JEPA better |
| JEPA − AutoMix (dispersion-only) | +0.0076 | [−0.0024, +0.0180] | tie (CI includes 0) |
| JEPA − AutoMix (meta-verifier) | +0.0009 | [−0.0078, +0.0098] | tie (CI includes 0) |

**Reading:** JEPA significantly beats FrugalGPT, Unified and MoT at this setting.
It does **not** significantly beat AutoMix or the free self-consistency baseline.
The point estimate is first among learned cascades, but the honest statement is
"ties the strongest published cascade at the headline setting".

Two equivalences are expected, not bugs:

* FrugalGPT's scorer *is* the repository's `(q, r) → Q` verifier, so
  FrugalGPT-ridge ≡ ridge verifier and FrugalGPT-MLP ≡ MLP verifier.
* AutoMix's dispersion-only variant reduces exactly to the self-consistency
  stopping rule, so those rows coincide.

### 2.3 Escalation AUROC

| signal | AUROC |
|---|---:|
| oracle (true gain) | 1.0000 |
| JEPA Δ | 0.7882 |
| AutoMix (−P) | 0.7797 |
| ridge Δ | 0.7745 |
| JEPA verifier (−Q) | 0.7722 |
| MLP verifier (−Q) | 0.7588 |
| FrugalGPT (−Q̂) | 0.7578 |
| self-consistency | 0.7335 |
| MLP Δ | 0.6963 |
| MoT (−agreement) | 0.6850 |

### 2.4 Quality-head diagnostics

| head | R² | MAE | ECE | Spearman |
|---|---:|---:|---:|---:|
| JEPA verifier | 0.5213 | 0.1318 | 0.0180 | 0.6168 |
| MLP verifier | 0.4601 | 0.1341 | 0.0409 | 0.5550 |
| ridge verifier | 0.4533 | 0.1647 | 0.0449 | 0.6287 |

The JEPA quality head is the most accurate (R², MAE, ECE); ridge has a slightly
higher rank correlation.

### 2.5 C1 router leaderboard (RouterEval metrics)

`mu` = mean chosen-model quality, `Vr` = quality / best single model, `Ep` =
softmax routing entropy (base 2, averaged over queries). HybridLLM and all
routers are reported **separately from the cascade ceiling** — a router is not a
cascade.

| router | utility | quality `mu` | `Vr` | `Ep` | cost |
|---|---:|---:|---:|---:|---:|
| oracle router | 0.8501 | 0.9314 | 1.0259 | 1.972 | 4.063 |
| JEPA router | 0.7510 | 0.8644 | 0.9521 | 1.986 | 5.671 |
| linear router | 0.7412 | 0.8462 | 0.9320 | 1.984 | 5.250 |
| MLP router | 0.7358 | 0.8368 | 0.9217 | 1.980 | 5.048 |
| A3M weighted kNN | 0.7347 | 0.8379 | 0.9230 | 1.982 | 5.161 |
| cosine-kNN | 0.7346 | 0.8383 | 0.9234 | 1.982 | 5.187 |
| KMeans cluster | 0.7201 | 0.8340 | 0.9187 | 1.992 | 5.699 |
| HybridLLM (tuned) | 0.6858 | 0.8246 | 0.9083 | 0.637 | 6.940 |
| random router | 0.6669 | 0.7587 | 0.8356 | 1.955 | 4.590 |
| `r_o` (best single model) | 0.5879 | 0.9079 | 1.0000 | 0.000 | 16.000 |

`r_o` has high quality but poor utility because it always calls the most
expensive model. HybridLLM's deterministic threshold gives it much lower routing
entropy (`Ep`) than the soft routers.

`Ep` is the entropy (base 2) of the softmax over predicted model scores, per the
RouterEval adaptation. `r_o` uses a one-hot best-model matrix, so its `Ep = 0`;
the oracle router's predicted scores are the true qualities (not one-hot), so its
`Ep` stays high even though its argmax routing is deterministic. Read `Ep` as a
score-peakedness diagnostic, not as the entropy of a hard routing decision.

---

## 3. C8 — head-to-head against published benchmarks over six worlds

Six separately trained worlds: `h ∈ {0, 1.5, 3} × κ ∈ {0.4, 0.9}`. A win/loss
means the paired-bootstrap utility difference exceeds ±0.005; otherwise it is a
tie. The comparison is **JEPA vs the benchmark**, so a "benchmark win" is a
result against JEPA, not something hidden.

### 3.1 Win / tie / loss vs JEPA

| benchmark | JEPA wins | ties | benchmark wins | mean utility | mean AUROC |
|---|---:|---:|---:|---:|---:|
| **AutoMix (meta-verifier)** | 0 | 3 | **3** | **0.7342** | **0.8109** |
| AutoMix (dispersion-only) | 3 | 0 | 3 | 0.7294 | 0.7578 |
| self-consistency (reference) | 3 | 0 | 3 | 0.7294 | 0.7578 |
| Unified cascade routing | 3 | 0 | 3 | 0.7192 | 0.7239 |
| FrugalGPT (MLP scorer) | 6 | 0 | 0 | 0.7120 | 0.7786 |
| FrugalGPT (ridge scorer) | 6 | 0 | 0 | 0.7094 | 0.7779 |
| Mixture-of-Thoughts | 3 | 2 | 1 | 0.7080 | 0.7022 |
| **JEPA Δ + energy** | — | — | — | **0.7241** | **0.7926** |

### 3.2 Mean utility over all six settings

| method | mean utility | mean AUROC |
|---|---:|---:|
| AutoMix (meta-verifier) | **0.7342** | **0.8109** |
| AutoMix (dispersion-only) | 0.7294 | 0.7578 |
| self-consistency | 0.7294 | 0.7578 |
| JEPA delta + energy | 0.7241 | 0.7926 |
| JEPA delta | 0.7241 | 0.7931 |
| Unified cascade routing | 0.7192 | 0.7239 |
| ridge delta (raw) | 0.7176 | 0.7936 |
| FrugalGPT (MLP scorer) | 0.7120 | 0.7786 |
| MLP verifier | 0.7120 | 0.7786 |
| FrugalGPT (ridge scorer) | 0.7094 | 0.7779 |
| ridge verifier | 0.7094 | 0.7779 |
| Mixture-of-Thoughts | 0.7080 | 0.7022 |
| MLP delta (raw) | 0.6827 | 0.7211 |
| random | 0.6048 | 0.4668 |

### 3.3 Utility by setting

| h | κ | JEPA | AutoMix | self-cons. | FrugalGPT | MoT | Unified | ridge Δ | MLP Δ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.4 | 0.7602 | 0.7599 | 0.7245 | 0.7491 | 0.7056 | 0.7725 | 0.7518 | 0.7348 |
| 0 | 0.9 | 0.7602 | 0.7599 | 0.7245 | 0.7491 | 0.7056 | 0.7725 | 0.7518 | 0.7348 |
| 1.5 | 0.4 | 0.7146 | 0.7230 | 0.7329 | 0.7001 | 0.7108 | 0.7197 | 0.7037 | 0.6673 |
| 1.5 | 0.9 | 0.7403 | 0.7394 | 0.7326 | 0.7227 | 0.7109 | 0.7295 | 0.7305 | 0.6891 |
| 3 | 0.4 | 0.6591 | 0.7004 | 0.7311 | 0.6401 | 0.7098 | 0.6458 | 0.6539 | 0.6127 |
| 3 | 0.9 | 0.7102 | 0.7227 | 0.7312 | 0.6954 | 0.7053 | 0.6756 | 0.7143 | 0.6575 |

The two `h = 0` rows are identical by construction: when nothing is hidden,
detectability cannot matter.

### 3.4 Paired difference vs JEPA by setting (JEPA minus benchmark)

| h | κ | AutoMix | Unified | MoT | FrugalGPT | self-cons. |
|---:|---:|---|---|---|---|---|
| 0 | 0.4 | +0.0003 [−0.0040, +0.0047] | −0.0123 [−0.0178, −0.0071] | +0.0546 [+0.0471, +0.0621] | +0.0111 [+0.0067, +0.0159] | +0.0357 [+0.0295, +0.0423] |
| 0 | 0.9 | +0.0003 [−0.0040, +0.0047] | −0.0123 [−0.0178, −0.0071] | +0.0546 [+0.0471, +0.0621] | +0.0111 [+0.0067, +0.0159] | +0.0357 [+0.0295, +0.0423] |
| 1.5 | 0.4 | −0.0085 [−0.0183, +0.0013] | −0.0051 [−0.0148, +0.0049] | +0.0038 [−0.0083, +0.0157] | +0.0145 [+0.0040, +0.0245] | −0.0183 [−0.0294, −0.0071] |
| 1.5 | 0.9 | +0.0009 [−0.0078, +0.0098] | +0.0108 [+0.0014, +0.0208] | +0.0294 [+0.0182, +0.0408] | +0.0176 [+0.0084, +0.0273] | +0.0076 [−0.0024, +0.0180] |
| 3 | 0.4 | −0.0413 [−0.0564, −0.0264] | +0.0133 [−0.0009, +0.0271] | −0.0507 [−0.0669, −0.0336] | +0.0189 [+0.0047, +0.0339] | −0.0720 [−0.0883, −0.0561] |
| 3 | 0.9 | −0.0124 [−0.0250, −0.0004] | +0.0347 [+0.0207, +0.0489] | +0.0050 [−0.0101, +0.0208] | +0.0149 [+0.0010, +0.0283] | −0.0209 [−0.0347, −0.0070] |

**Reading.** AutoMix wins where the world is hardest (`h = 3, κ = 0.4`: 0.700
vs 0.659) and ties at `h = 0`. Its advantage is the sample-dispersion channel,
which the Δ+energy policy does not use; its mean AUROC is 0.811 vs JEPA's 0.793.
Unified wins at `h = 0` and at `h = 1.5, κ = 0.4`, loses at high `h`. The free
self-consistency baseline is strong at high `h` (it beats JEPA by 0.072 at
`h = 3, κ = 0.4`). FrugalGPT loses every setting, for the mechanism-equivalence
reason given above.

---

## 4. C2 — phase diagram: when does answer-aware cascading help?

Grid `h ∈ {0, 1, 2, 3} × κ ∈ {0.1, 0.4, 0.7, 1.0}`, 16 separately trained
worlds.

### 4.1 Mean utility by headroom (averaged over κ)

| h | JEPA | best classical | best external (name) | self-consistency | best router | oracle cascade | oracle router | always-cheap |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | 0.7602 | 0.7518 | 0.7725 (unified) | 0.7245 | 0.8114 | 0.7988 | 0.8342 | 0.6246 |
| 1 | 0.7362 | 0.7353 | 0.7494 (unified) | 0.7308 | 0.7826 | 0.8096 | 0.8445 | 0.6144 |
| 2 | 0.6966 | 0.7327 | 0.7329 (automix_nolabel) | 0.7327 | 0.7122 | 0.8231 | 0.8542 | 0.5980 |
| 3 | 0.6679 | 0.7312 | 0.7312 (automix_nolabel) | 0.7312 | 0.6541 | 0.8309 | 0.8598 | 0.5808 |

Utility drop from `h = 0` to `h = 3`:

| policy class | utility drop | why |
|---|---:|---|
| best learned router | **−0.157** | the query stops revealing which model will fail |
| JEPA cascade | **−0.092** | it can look at the answer |
| self-consistency | +0.007 (flat) | it never used the query channel at all |

At `h = 0` the query reveals the hidden component, so the best router (0.811)
beats every cascade; Unified (0.773) edges JEPA (0.760) among cascades. From
`h = 2` on, self-consistency wins (0.732 vs 0.605–0.722) because it never relied
on the query channel in the first place.

### 4.2 Per-cell detail

| h | κ | JEPA | best classical | best external | self-consistency | best router | oracle cascade | always-cheap |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | 0.1 | 0.7602 | 0.7518 (ridge_delta) | 0.7725 (unified) | 0.7245 | 0.8114 (jepa-router) | 0.7988 | 0.6246 |
| 0 | 0.4 | 0.7602 | 0.7518 (ridge_delta) | 0.7725 (unified) | 0.7245 | 0.8114 (jepa-router) | 0.7988 | 0.6246 |
| 0 | 0.7 | 0.7602 | 0.7518 (ridge_delta) | 0.7725 (unified) | 0.7245 | 0.8114 (jepa-router) | 0.7988 | 0.6246 |
| 0 | 1.0 | 0.7602 | 0.7518 (ridge_delta) | 0.7725 (unified) | 0.7245 | 0.8114 (jepa-router) | 0.7988 | 0.6246 |
| 1 | 0.1 | 0.7284 | 0.7308 (consistency) | 0.7398 (unified) | 0.7308 | 0.7832 (jepa-router) | 0.8096 | 0.6144 |
| 1 | 0.4 | 0.7350 | 0.7307 (consistency) | 0.7454 (unified) | 0.7307 | 0.7828 (jepa-router) | 0.8096 | 0.6144 |
| 1 | 0.7 | 0.7386 | 0.7354 (mlp_verifier) | 0.7547 (unified) | 0.7309 | 0.7837 (jepa-router) | 0.8096 | 0.6144 |
| 1 | 1.0 | 0.7426 | 0.7443 (mlp_verifier) | 0.7578 (unified) | 0.7309 | 0.7808 (jepa-router) | 0.8096 | 0.6144 |
| 2 | 0.1 | 0.6613 | 0.7328 (consistency) | 0.7328 (automix_nolabel) | 0.7328 | 0.7128 (jepa-router) | 0.8231 | 0.5980 |
| 2 | 0.4 | 0.6932 | 0.7324 (consistency) | 0.7324 (automix_nolabel) | 0.7324 | 0.7123 (jepa-router) | 0.8231 | 0.5980 |
| 2 | 0.7 | 0.7096 | 0.7327 (consistency) | 0.7327 (automix_nolabel) | 0.7327 | 0.7123 (jepa-router) | 0.8231 | 0.5980 |
| 2 | 1.0 | 0.7223 | 0.7328 (consistency) | 0.7335 (automix) | 0.7328 | 0.7115 (jepa-router) | 0.8231 | 0.5980 |
| 3 | 0.1 | 0.6046 | 0.7311 (consistency) | 0.7311 (automix_nolabel) | 0.7311 | 0.6543 (jepa-router) | 0.8309 | 0.5808 |
| 3 | 0.4 | 0.6591 | 0.7311 (consistency) | 0.7311 (automix_nolabel) | 0.7311 | 0.6562 (jepa-router) | 0.8309 | 0.5808 |
| 3 | 0.7 | 0.6937 | 0.7311 (consistency) | 0.7311 (automix_nolabel) | 0.7311 | 0.6531 (jepa-router) | 0.8309 | 0.5808 |
| 3 | 1.0 | 0.7142 | 0.7317 (consistency) | 0.7317 (automix_nolabel) | 0.7317 | 0.6528 (jepa-router) | 0.8309 | 0.5808 |

---

## 5. C3 — label efficiency and the sufficiency ablation

Mean over 2 seeds at `h = 1.5, κ = 0.9`.

### 5.1 Utility vs label budget

| labelled queries | Δ-head R² | JEPA Δ | MLP Δ | ridge Δ | self-cons. | FrugalGPT | AutoMix | MoT | Unified | always-cheap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 40 | 0.3041 | 0.7216 | 0.6830 | 0.6635 | 0.7310 | 0.6708 | 0.6894 | 0.7115 | 0.7071 | 0.6115 |
| 80 | 0.3258 | 0.7304 | 0.7009 | 0.7072 | 0.7310 | 0.7020 | 0.7292 | 0.7115 | 0.7223 | 0.6115 |
| 160 | 0.4426 | 0.7317 | 0.6941 | 0.7258 | 0.7310 | 0.7226 | 0.7366 | 0.7115 | 0.7225 | 0.6115 |
| 320 | 0.4528 | 0.7247 | 0.6956 | 0.7335 | 0.7310 | 0.7263 | 0.7400 | 0.7115 | 0.7340 | 0.6115 |

JEPA beats the from-scratch MLP Δ at every budget (+0.039, +0.030, +0.038,
+0.029). It does **not** beat every method: AutoMix is better at 160 and 320
queries (0.737 / 0.740 vs 0.732 / 0.725), and self-consistency is a flat 0.731
everywhere. The label-efficiency claim is specifically about the JEPA
representation vs a from-scratch raw-feature Δ model, not about being the best
method at every budget.

### 5.2 Sufficiency ablation: Δ-head R²

| variant | 40 | 80 | 160 | 320 |
|---|---:|---:|---:|---:|
| full (`recon`: SSL + sufficiency) | 0.3041 | 0.3258 | 0.4426 | 0.4528 |
| no sufficiency term | 0.2334 | 0.3111 | 0.3397 | 0.3833 |
| random frozen encoder | 0.0863 | 0.3256 | 0.3886 | 0.3807 |

The sufficiency term is worth **+0.07 … +0.10 Δ-head R²** at 40, 160 and 320
queries (+0.015 at 80), but only ≈ +0.01 utility at the low end. Self-supervision
buys a better predictor; the decision quality is limited by the world, not by
the regression.

---

## 6. C4 — ladder design

Which rungs to include, and in what order.

| ladder | costs | JEPA | best classical | best external | best router | oracle cascade | oracle router | always-cheap | oracle gap |
|---|---|---|---:|---:|---|---:|---:|---:|---:|
| `[0, 1, 2, 3]` | `[1, 4, 8, 16]` | 0.7231 | 0.7326 | 0.7394 | 0.7527 (jepa-router) | 0.8175 | 0.8501 | 0.6067 | 0.0944 |
| `[0, 1, 3]` | `[1, 4, 16]` | 0.7153 | 0.7225 | 0.7227 | 0.7194 (ridge-router) | 0.7917 | 0.8142 | 0.6067 | 0.0764 |
| `[0, 2, 3]` | `[1, 8, 16]` | 0.7252 | 0.7315 | 0.7428 | 0.7443 (jepa-router) | 0.7957 | 0.8157 | 0.6067 | 0.0705 |
| `[0, 3]` | `[1, 16]` | 0.7016 | 0.7023 | 0.7015 | 0.6948 (routereval-a3m) | 0.7437 | 0.7516 | 0.6067 | 0.0421 |
| `[0, 1, 2]` | `[1, 4, 8]` | 0.7329 | 0.7516 | 0.7554 | 0.7442 (ridge-router) | 0.8160 | 0.8444 | 0.6067 | 0.0831 |
| `[1, 2, 3]` | `[4, 8, 16]` | 0.7369 | 0.7371 | 0.7361 | 0.7397 (jepa-router) | 0.7891 | 0.8173 | 0.7034 | 0.0522 |

Removing the cheap rung (`[1,2,3]`) lifts every utility, including always-cheap
(0.703 vs 0.607), because the cheapest available call is now rung 1. Ladder
utilities are therefore not comparable across rows in absolute terms; the
two-rung ladder `[0,3]` is the worst design by oracle gap.

**C4 refits the stage-2 heads and every baseline separately for each ladder**, so
the `[0,1,2,3]` row need not reproduce the C1 number (0.723 vs 0.740). Compare
rows within C4, not against C1. Within C4, JEPA is not the best cascade on any
ladder: the best classical or published cascade edges it on every row, sometimes
by as little as 0.0002 (`[1,2,3]`). That is a useful reminder that the C1
ordering is not universal.

---

## 7. C5 — onboarding a held-out model

Insert a 5th model (never seen in stage 1) after rung 1; ladder `[0, 1, 4, 2, 3]`.

| logged queries | JEPA embed R² | JEPA untrained-slot R² | MLP Δ R² | ridge Δ R² | JEPA utility | untrained-slot utility | MLP utility | ridge utility | always-cheap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | +0.0157 | +0.0761 | −0.5895 | −0.3757 | 0.7072 | 0.7128 | 0.6066 | 0.6070 | 0.6067 |
| 16 | +0.0558 | +0.0761 | −0.1609 | −0.3256 | 0.7109 | 0.7128 | 0.6089 | 0.6042 | 0.6067 |
| 32 | +0.0912 | +0.0761 | +0.0291 | −0.2255 | 0.7131 | 0.7128 | 0.6274 | 0.6138 | 0.6067 |
| 64 | +0.1315 | +0.0761 | +0.0385 | −0.5498 | 0.7225 | 0.7128 | 0.6586 | 0.6506 | 0.6067 |
| 128 | +0.1297 | +0.0761 | +0.1269 | −0.0480 | 0.7201 | 0.7128 | 0.6702 | 0.6695 | 0.6067 |

Honest reading: the *fitted* embedding only beats an untrained placeholder slot
from ~64 queries on (`0.7225` vs `0.7128`); at 8–16 queries it is worse. What is
true at every budget is that a from-scratch raw-feature Δ model is worse than
doing nothing at 8–16 queries, while the JEPA path is already above
always-cheap. That is "onboarding is cheap relative to training a new head", not
"8 queries are enough to learn a model".

---

## 8. C6 — latency pressure

`μ` is an added penalty per unit latency. `μ = 0.05` makes the 2.6 s frontier
rung expensive.

### 8.1 Utility

| μ | JEPA Δ | JEPA verifier | MLP verifier | self-cons. | FrugalGPT | AutoMix | MoT | Unified | always-cheap | always-frontier |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.7403 | 0.7234 | 0.7255 | 0.7326 | 0.7227 | 0.7394 | 0.7109 | 0.7295 | 0.6067 | 0.5879 |
| 0.01 | 0.7277 | 0.7106 | 0.7161 | 0.7202 | 0.7093 | 0.7273 | 0.6987 | 0.7193 | 0.6031 | 0.5616 |
| 0.05 | 0.6830 | 0.6766 | 0.6787 | 0.6761 | 0.6678 | 0.6867 | 0.6520 | 0.6788 | 0.5890 | 0.4562 |
| 0.2 | 0.5746 | 0.5645 | 0.5685 | 0.5595 | 0.5578 | 0.5699 | 0.5465 | 0.5572 | 0.5360 | 0.0611 |

### 8.2 p95 latency (s)

| μ | JEPA Δ | JEPA verifier | MLP verifier | self-cons. | FrugalGPT | AutoMix | MoT | Unified | always-cheap | always-frontier |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4.89 | 4.95 | 2.72 | 4.90 | 5.29 | 4.95 | 4.88 | 2.95 | 0.45 | 3.34 |
| 0.01 | 4.89 | 4.95 | 2.72 | 4.90 | 5.29 | 4.95 | 4.88 | 2.95 | 0.45 | 3.34 |
| 0.05 | 2.72 | 2.65 | 2.72 | 3.40 | 2.85 | 2.89 | 4.72 | 2.95 | 0.45 | 3.34 |
| 0.2 | 2.41 | 2.44 | 1.32 | 1.32 | 1.41 | 2.48 | 1.26 | 1.86 | 0.45 | 3.34 |

JEPA utility falls 0.740 → 0.575 as μ goes 0 → 0.2, while p95 latency drops
4.89 s → 2.41 s. Self-consistency degrades faster at high μ (0.559) because it
cannot price the next rung's latency. AutoMix is slightly ahead of JEPA at μ = 0.05
(0.687 vs 0.683) but behind at μ = 0.2 (0.570 vs 0.575).

---

## 9. C7 — is the pretraining objective doing the work?

At the C1 setting (250 labelled queries).

| variant | JEPA Δ utility | JEPA verifier | Δ-head R² | quality-head R² | escalation AUROC | always-cheap |
|---|---:|---:|---:|---:|---:|---:|
| full (SSL + sufficiency) | **0.7403** | **0.7234** | **0.4316** | **0.5132** | **0.7882** | 0.6067 |
| no sufficiency term | 0.7151 | 0.7052 | 0.3047 | 0.4102 | 0.7779 | 0.6067 |
| random frozen encoder | 0.7200 | 0.7080 | 0.3889 | 0.3824 | 0.7648 | 0.6067 |

The encoder pretraining accounts for the quality-head accuracy (+0.13 R² over a
random frozen encoder), and **most of that gain comes from the sufficiency term**
(+0.10 of the +0.13). Cascade utility moves much less (+0.020) because the
operating point can partially compensate for a worse score.

**Do not claim the energy head improves utility.** `JEPA Δ + energy` (0.7403)
and `JEPA Δ` (0.7399) are indistinguishable at this setting, and identical to
four decimals across the C8 mean (0.7241 both). The energy term is a small
regulariser, not a calibrated uncertainty estimate.

---

## 10. Summary: what the evidence supports, and what it does not

**Supported**

* **Phase behaviour (C2).** Query-only routing degrades sharply as difficulty
  goes hidden (−0.157 from `h = 0` to `h = 3`), while answer-aware cascading
  degrades less (−0.092). That is the central empirical claim and it holds.
* **JEPA is a top-tier published-comparison cascade.** At the C1 headline it is
  the best learned policy (0.7403), significantly ahead of FrugalGPT, Unified and
  MoT, and statistically tied with AutoMix.
* **Label efficiency vs from-scratch Δ (C3, C5).** The JEPA representation beats
  a raw-feature Δ head trained on the same 40–320 queries, and its fitted
  model slot becomes useful from ~64 onboarding queries.
* **Pretraining objective matters (C7).** The sufficiency term is responsible for
  most of the +0.13 quality-head R² gain over a random encoder.

**Not supported / reported against JEPA**

* **"JEPA beats the strongest published cascade on average."** False. Across
  the six C8 settings AutoMix has the highest mean utility (**0.7342** vs
  **0.7241**) and the highest mean escalation AUROC (**0.8109** vs **0.7926**).
  AutoMix wins 3, ties 3, loses 0 against JEPA. The honest headline is:
  **AutoMix is the strongest cascade on average in this world; JEPA is first
  only at the single C1 cell, and there only as a statistical tie with AutoMix.**
* **"JEPA beats self-consistency."** It does not, significantly (C1 Δ +0.008
  [−0.002, +0.018]); and at high `h` self-consistency wins outright
  (`h = 3, κ = 0.4`: 0.731 vs JEPA 0.659).
* **"JEPA beats FrugalGPT because it is a better method."** FrugalGPT's scorer
  is the same verifier mechanism, so FrugalGPT-ridge ≡ ridge verifier and
  FrugalGPT-MLP ≡ MLP verifier. The 6/0/0 win is a statement about the verifier
  family, not about a novel advantage over FrugalGPT's idea.
* **"The energy head helps."** No measurable utility difference.
* **"Routing is worse than cascading."** At `h = 0` the best router (0.811)
  beats every cascade; routing is better when the query alone is sufficient.
* **"These numbers transfer to real LLMs."** They do not, yet. No real-model
  data was collected.

### Why AutoMix wins on average

AutoMix's meta-verifier consumes the sample-dispersion channel *in addition to*
answer content. The Δ+energy policy uses answer content only. C2 shows the
dispersion channel is informative exactly where the embedding channel is not, so
the natural next design is to feed dispersion into the JEPA state
(`z_k = E(q, r_k, disp_k)`). That is a design change, not a hyper-parameter, and
it is not claimed to have been done here.

---

## 11. Provenance

| item | value |
|---|---|
| results file | `results/quick.json` |
| command | `python src/run_experiments.py --quick --figures` |
| preset | `quick` (250 labelled queries, 1500 test queries) |
| suite runtime | ≈ 8.5 min on CPU |
| figures | `results/figures/C1_pareto.png` … `C8_benchmark.png` |
| notebooks | `03_cascade_experiments.ipynb`, `04_results_summary.ipynb` |

C1–C8 blocks are present in `results/quick.json`; the numbers above are direct
reads from it (tables generated programmatically, not transcribed by hand).

---

## Limitations

* **Synthetic world.** `Q` is a monotone function of a logit that the response
  embedding partially reveals. Real failures include confident, fluent reasoning
  errors whose embedding is uninformative — exactly the `κ → 0` corner where
  this method loses to self-consistency. **No real-LLM numbers are claimed.**
* **One world family, 5 models, 5 tasks, 1500 test queries.** Confidence
  intervals are over queries within a single world, not over worlds.
* **Published benchmarks are offline analogues.** FrugalGPT's generation
  scorer, AutoMix's self-verification prompts and POMDP thresholds, MoT's
  reasoning paths, and RouterEval's RoBERTa encoders are replaced by their
  closest equivalents on `(q, R, Rs, Q)`. The comparison is internally fair but
  is not a reproduction of the published prompt-level results.
* **Two expected equivalences.** FrugalGPT ≡ the existing verifier, and
  AutoMix-dispersion ≡ self-consistency. This is a property of the world, not a
  bug; it also means those rows should not be counted as independent evidence.
* **Baselines are not hyperparameter-tuned.** Giving them a search could close
  the C1 gap further; we deliberately did not tune them harder than our own
  heads.
* **Cost model is static per call.** Real cascades have per-token pricing,
  queueing, and prompt-cache effects. C6 is a first-order approximation.
* **The energy head is not calibrated uncertainty.** Spearman with true gain is
  only ≈ +0.07; it enters with β = 0.02.
* **C2 duplicates `h = 0` rows** across κ by construction, which is why the left
  column of the phase heatmap is identical.
