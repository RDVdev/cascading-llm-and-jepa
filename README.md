# Cascading LLMs × JEPA

A research prototype that treats **LLM cascading** as a *latent world-model* problem:
learn a JEPA-style state `z = E(q, r)` from (query, answer) pairs, learn how that
state evolves when you call the next model, and use the predicted **value of
continuation** to decide whether to escalate or stop.

Routing is the depth-1 special case of this problem. The experiments are built to
show *when* the extra sequential information is worth paying for, and — more
importantly — to fail visibly when it is not.

Everything here runs on CPU in ~7 minutes (`--quick`) and the notebooks are
committed already executed.

---

## Quickstart

```bash
pip install -r requirements.txt

python smoke_test.py                              # ~15 s end-to-end sanity check
python run_experiments.py --quick --figures       # ~7 min, writes results/quick.json + figures/
python -m nbconvert --to notebook --execute --inplace notebooks/01_world_diagnostics.ipynb
# notebooks 03 and 04 read results/quick.json
```

`python -m nbconvert` is used instead of the `jupyter` launcher because the
latter is not always on `PATH` on Windows.

Regenerate the notebooks at any time with `python make_notebooks.py`.

| notebook | what it does |
|---|---|
| `notebooks/01_world_diagnostics.ipynb` | Is there a cascade problem at all? Headroom, detectability, and where the failure information actually lives. |
| `notebooks/02_jepa_training.ipynb` | Stage-1 training curves, collapse monitors, linear probes, model embeddings, energy head. |
| `notebooks/03_cascade_experiments.ipynb` | C1–C7 with tables and figures from `results/quick.json`. |
| `notebooks/04_results_summary.ipynb` | What the evidence supports, what it does not, threats to validity. |

---

## The problem, precisely

A cascade has rungs `m_1 … m_K` with costs `c_i` and observed answers `r_i`.
At rung `k` you have seen `(q, r_k)` and must choose **stop** or **escalate**:

```
stop:      quality  Q_k
escalate:  pay c_{k+1} − c_k, observe r_{k+1}, decide again
```

A router chooses one model from `q` alone and pays once. Two consequences drive
the whole study:

1. **The router oracle is an upper bound on any cascade**, because a cascade pays
   for the attempts it abandons. The honest cascade ceiling is the *prefix*
   oracle, not the router oracle.
2. **Cascading is only worth it when the answer carries information the query does
   not.** Otherwise routing dominates, and no amount of world-model machinery
   changes that.

The world model is:

| piece | shape | meaning |
|---|---|---|
| encoder `E(q, r)` | `(d_q + d_r) → d_lat` | state of "how is this query going" |
| transition `T(z, e_m)` | `d_lat + d_emb → d_lat` | what the state becomes after calling model `m` |
| goal `G(z)` | `d_lat → d_lat` | where the trajectory ends |
| sufficiency `dec(z)` | `d_lat → d_r` | the current answer must stay recoverable |
| `Q̂(z)` | `d_lat → 1` | verifier / quality of the current answer |
| `Δ̂(z, e_m)` | `d_lat + d_emb → 1` | **value of continuation** — the stopping signal |
| `Ê(z, e_m)` | `d_lat + d_emb → 1` | predicted transition error (a hint, not calibrated uncertainty) |
| `R̂(z, e_m)` | `d_lat + d_emb → 1` | depth-1 routing head |

Stage 1 is label-free (transition + goal + sufficiency + VICReg). Stage 2 fits
the heads with the backbone frozen on a budget counted in **queries**.

---

## Results (`--quick`: 250 labelled queries, 1500 test queries, λ = 0.02)

### C1 — headline at h = 1.5, κ = 0.9

| policy | utility `Q − λc` | quality | cost |
|---|---:|---:|---:|
| oracle router *(upper bound, not reachable by a cascade)* | 0.850 | 0.931 | 4.06 |
| oracle cascade *(prefix ceiling)* | 0.818 | 0.915 | 4.89 |
| **JEPA Δ + energy** | **0.740** | 0.856 | 5.81 |
| JEPA Δ (no energy) | 0.740 | 0.856 | 5.79 |
| self-consistency *(label-free)* | 0.733 | 0.849 | 5.80 |
| ridge Δ (raw features) | 0.730 | 0.843 | 5.61 |
| MLP verifier | 0.726 | 0.807 | 4.07 |
| JEPA verifier | 0.723 | 0.843 | 5.99 |
| ridge verifier | 0.723 | 0.849 | 6.33 |
| MLP Δ (raw features) | 0.689 | 0.785 | 4.81 |
| random escalation | 0.610 | 0.670 | 3.03 |
| always stop at rung 0 | 0.607 | 0.627 | 1.00 |
| always call the last rung | 0.588 | 0.908 | 16.00 |

**JEPA − self-consistency = +0.008, 95 % paired bootstrap [−0.002, +0.018].**
The point estimate is best-in-class among learned cascades, but the interval
includes zero. Do not read this as "JEPA wins"; read it as "JEPA ties the
strongest free baseline at this operating point".

Escalation AUROC: JEPA Δ **0.788**, ridge Δ 0.774, JEPA verifier 0.772, MLP
verifier 0.759, self-consistency 0.733 (51.7 % of queries genuinely benefit from
rung 0→1). Oracle gap to the cascade ceiling: **0.077**.

### C2 — phase diagram: the central empirical claim

Grid `h ∈ {0,1,2,3} × κ ∈ {0.1,0.4,0.7,1.0}` (16 separately trained worlds).

Averaged over κ, from h = 0 to h = 3:

| policy class | utility drop | why |
|---|---:|---|
| learned router (best of ridge / MLP / JEPA) | **−0.157** | the query stops revealing which model will fail |
| JEPA cascade | **−0.092** | it can look at the answer |
| self-consistency | −0.001 | it never used the query channel at all |

So *the qualitative claim holds*: query-only routing degrades as difficulty goes
hidden, and answer-aware cascading degrades less. At `h = 0` JEPA is the best
learned policy; at `h = 1` it is within ~0.005 of the best baseline; at `h ≥ 2`
self-consistency wins (0.733 vs 0.605–0.722), and at low κ JEPA degrades toward
always-cheap. That is the honest boundary of the method in this world.

### C3 — label efficiency and the sufficiency ablation

Mean over 2 seeds, `h = 1.5, κ = 0.9`:

| labelled queries | Δ-head R² with sufficiency | Δ-head R² without | JEPA utility | raw MLP Δ utility | self-consistency |
|---:|---:|---:|---:|---:|---:|
| 40 | **0.304** | 0.233 | 0.722 | 0.683 | 0.731 |
| 80 | **0.326** | 0.311 | 0.730 | 0.701 | 0.731 |
| 160 | **0.443** | 0.340 | 0.732 | 0.694 | 0.731 |
| 320 | **0.453** | 0.383 | 0.725 | 0.696 | 0.731 |

The sufficiency term is worth **+0.07 … +0.10 Δ-head R²** at 40, 160 and 320
queries (only +0.015 at 80), but only ~+0.01 utility at the low end. Self-supervision
buys a much better *predictor*; the decision quality is limited by the world, not
by the regression.

### C5 — onboarding a held-out model

Insert a 5th model (never seen in stage 1) after rung 1; ladder becomes
`[0, 1, 4, 2, 3]`.

| logged queries | JEPA one-vector fit (test R²) | JEPA untrained slot | MLP Δ from scratch | JEPA utility | MLP utility | always-cheap |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | +0.016 | +0.076 | −0.589 | 0.707 | 0.607 | 0.607 |
| 16 | +0.056 | +0.076 | −0.161 | 0.711 | 0.609 | 0.607 |
| 32 | +0.091 | +0.076 | +0.029 | 0.713 | 0.627 | 0.607 |
| 64 | +0.131 | +0.076 | +0.038 | 0.723 | 0.659 | 0.607 |
| 128 | +0.130 | +0.076 | +0.127 | 0.720 | 0.670 | 0.607 |

Honest reading: the *fitted embedding* only beats an untrained placeholder slot
from ~32–64 queries on; at 8 queries it is noise. What is true at every budget is
that a from-scratch raw-feature Δ model on the same 8–16 queries is worse than
doing nothing, while the JEPA path is already above always-cheap. This is
"onboarding is cheap relative to training a new head", not "8 queries are enough
to learn a model".

### C6 — latency pressure

`μ` is an added penalty per unit latency (`0.05` makes the 2.6 s frontier rung
expensive). JEPA utility 0.740 → 0.575 as μ goes 0 → 0.2, and p95 latency drops
4.89 s → 2.41 s. Self-consistency degrades faster at high μ (0.559) because it
cannot price the next rung's latency into its escalation score.
Always-cheap has p95 0.45 s and utility 0.536 at μ = 0.2.

### C7 — is the pretraining objective doing the work?

At the C1 setting (250 queries):

| variant | cascade utility | escalation AUROC | quality-head R² |
|---|---:|---:|---:|
| full (SSL + sufficiency) | **0.740** | **0.788** | **0.513** |
| no sufficiency term | 0.715 | 0.778 | 0.410 |
| random frozen encoder | 0.720 | 0.765 | 0.382 |

The encoder pretraining accounts for the quality-head accuracy (+0.13 R² over a
random frozen encoder), and **most of that gain comes from the sufficiency term**
(+0.10 of the +0.13). Cascade utility moves much less (+0.025) because the
operating point can partially compensate for a worse score.

---

## What we got wrong, and what fixing it taught us

These are not footnotes — they are the actual findings.

1. **The default cost weight made the problem trivial.** At λ = 0.3 the first
   escalation needed a +0.9 quality gain, which nothing in the world delivers, so
   *every* policy — including the oracle — chose "never escalate". Recalibrated to
   λ = 0.02 (and swept λ in the plots). Any experiment reporting "cascading does
   not help" at an uncalibrated λ is measuring its own cost units.
2. **A plain next-response JEPA throws away the signal cascading needs.** The
   transition target contains the next model's *idiosyncratic* failure, which is
   independent noise. An MSE-optimal latent discards that direction. Linear probe
   on the hidden failure component: **0.398 from the JEPA latent vs ≈0.51 from raw
   `[q, r]`** (notebook 01, §3). Adding a reconstruction/sufficiency head
   (`dec(z) → r`) lifted the latent to **0.483** — most of the gap, without
   leaking labels.
3. **Self-consistency was an oracle by construction.** Sample dispersion was a
   near-deterministic function of `1 − Q`, so it beat every trained verifier and
   made the comparison meaningless. Added an independent per-(query, model)
   confidence nuisance (`conf_scale`). It is still a strong baseline — that is the
   point — but it is now beatable and its failure modes are visible.
4. **A "canonical correlation" diagnostic was trivially 1.0.** The 5×16 embedding
   matrix spans R⁵, so CCA is 1.0 for *any* encoder. Replaced with a pairwise
   similarity correlation over the 10 model pairs, which is weak evidence and is
   labelled as such.
5. **The oracle gap is structural, not a bug.** The router oracle beats the
   cascade oracle by 0.03–0.04 utility at every setting, because routing does not
   pay for abandoned attempts. The right headline is the gap to the *cascade*
   ceiling.

---

## Fair-comparison protocol (implemented in `pipeline.py`)

* **Labels are counted in queries**, not rows. One query = all rungs + outcomes.
  Every method sees the same sliced queries via the same permutation seed.
* **Same early stopping** for every head and baseline: fit on 80 % of the budget,
  stop on the remaining 20 %.
* **Same decision rule**: `escalate iff Δ̂ > λ · Δcost (+ β · Ê)`. JEPA and the
  raw-feature baselines differ only in the representation.
* **Operating points are tuned on validation**, then evaluated once on test.
  Pareto curves keep only points that are non-dominated *on validation*.
* **Same test queries** for every policy, same λ, same ladder.
* **Oracles use the true `Q`** and are labelled as upper bounds.

---

## Repository layout

```
data.py            synthetic world: headroom h, detectability κ, costs, sample dispersion
models.py          JEPA backbone (encoder / transition / goal / sufficiency / heads)
train_jepa.py      stage-1 SSL, energy head, stage-2 heads, model-embedding onboarding
cascade.py         cascade rollout, routers, oracles, metrics
baselines.py       ridge/MLP routers, verifiers, Δ models, self-consistency
pipeline.py        fair-comparison layer: configs, worlds, policies, tuning, Pareto
experiments.py     C1–C7
evaluate.py        AUROC, Spearman, ECE, bootstrap CIs, cost-quality envelopes
plots.py           all figures
run_experiments.py CLI
make_notebooks.py  regenerates notebooks/
smoke_test.py      fast end-to-end check
results/quick.json committed results used by notebooks 03–04
results/figures/   committed figures
```

---

## Limitations (please read before citing anything)

* **Synthetic world.** `Q` is a monotone function of a logit that the response
  embedding partially reveals. Real failures include confident, fluent reasoning
  errors whose embedding is uninformative — exactly the κ→0 corner where this
  method loses to self-consistency. **No real-LLM numbers are claimed here.**
* **One world family, 5 models, 5 tasks, 1500–3000 test queries.** Confidence
  intervals are over queries within a single world, not over worlds.
* **Peak-accuracy claim is weak.** JEPA is best by point estimate at the headline
  setting but not significantly better than self-consistency. The defensible
  claims are the phase behaviour (C2), the latent-information result (C7), and
  onboarding label efficiency (C5).
* **Baselines are strong but not hyperparameter-tuned.** Giving them a search
  could close C1 further; we deliberately did not tune them harder than our own
  heads, but that cuts both ways.
* **Cost model is static per call.** Real cascades have per-token pricing,
  queueing, and prompt-cache effects. C6 is a first-order approximation.
* **The energy head is not calibrated uncertainty.** Spearman with true gain is
  only ≈ +0.07 in the trained model; it enters the stopping rule with β = 0.02.
* **C2 has duplicate h = 0 rows** across κ by construction (detectability cannot
  matter when there is nothing hidden to detect), which is why the left column of
  the phase heatmap is identical.

## The obvious next step

Feed the sample-agreement statistic into the state: `z_k = E(q, r_k, disp_k)`.
C2 says agreement is informative exactly where the embedding channel is not, so a
model with both channels should dominate both baselines. That is a design change,
not a hyper-parameter, and it is the cheapest way to fix the κ→0 corner.

## Running on real data (not implemented)

The pipeline expects an array-shaped split:

```
q:  (N, d_q)      query embedding
R:  (N, M, d_r)   one response embedding per model
Rs: (N, M, S, d_r) S resamples per (query, model), for self-consistency
Q:  (N, M)        judge / correctness score in [0, 1]
lat:(N, M)        measured latency
```

To move to GSM8K/MATH you would need to (a) log all rungs for every query, (b)
fix a judge and measure its noise, and (c) decide how `Q` is normalised across
models. None of that is done here, and none of the numbers above should be
assumed to transfer.
