"""
make_notebooks.py -- regenerates the four notebooks.

    python src/make_notebooks.py          # writes notebooks/*.ipynb
    python -m nbconvert --to notebook --execute --inplace notebooks/*.ipynb
"""
from __future__ import annotations

import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "notebooks")


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = cells
    n.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    return n


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


SETUP = """
import os, sys, json
# Works whether the kernel starts in the repo root or in notebooks/.
ROOT = os.path.abspath(os.path.join(os.getcwd(), ".."))
if not os.path.isdir(os.path.join(ROOT, "src")):
    ROOT = os.getcwd()
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

import tempfile
NBFIG = os.path.join(tempfile.gettempdir(), "cascading_nb_figs")
os.makedirs(NBFIG, exist_ok=True)

import data as D
import models as Mo
import train_jepa as T
import baselines as B
import cascade as C
import evaluate as EV
import pipeline as P

plt.rcParams.update({"figure.dpi": 110, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False})
pd.set_option("display.width", 150)
pd.set_option("display.max_columns", 40)
np.set_printoptions(precision=3, suppress=True)
print("numpy", np.__version__, "| pandas", pd.__version__)
"""


# ===========================================================================
# 01 -- world diagnostics
# ===========================================================================
n01 = nb([
    md(r"""
# 01 · World diagnostics — is there even a cascade problem here?

Before training anything, three questions decide whether a *sequential* cascade
can beat a *one-shot* router on this world:

1. **Headroom.** Does escalating to a stronger model actually buy quality?
   If the cheapest rung is already good, or the strongest is not better, there
   is nothing to decide.
2. **Detectability.** Is the reason for a failure visible in the answer?
   A router only sees the query; a cascade also sees the answer. The whole
   advantage of cascading comes from this extra channel.
3. **Information location.** If we *do* train a latent world model, does the
   latent keep that channel? This is the modelling question, and it has a
   surprisingly sharp empirical answer.

Everything below uses the synthetic world in `data.py`, whose two knobs are
`headroom` (h, hidden per-(query,model) quality) and `detectability`
(κ, how much of that hidden component leaks into the response embedding).
"""),
    code(SETUP),

    md(r"""
## 1. Headroom and the value of escalation

`headroom_stats` asks: how much better is the best *other* rung than the
cheapest one? `oracle-cascade` is the best achievable **prefix** (you pay for
every rung you pass through); `oracle-router` is the best achievable **single
model**. Because routing can skip the failed attempts, the router oracle is an
upper bound on any cascade. The *cascade* ceiling sits below it — that gap is
the structural price of sequential escalation, and it is the number to beat,
not the router oracle.
"""),
    code("""
rows = []
for h in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
    cfg = P.ExpConfig(headroom=h, detectability=0.8, seed=0)
    ds = D.make_datasets(cfg.world(), 3000, 800, 3000, 0)
    te, tr = ds["test"], ds["train"]
    hs = D.headroom_stats(te)
    orc = P.oracle_metrics(te, D.LAM0)
    rows.append(dict(h=h, mean_gain=hs["mean_gain"], frac_help=hs["frac_help"],
                     sufficiency=D.response_sufficiency(tr),
                     cheap=float(te["Q"][:, 0].mean() - D.LAM0 * D.COSTS[0]),
                     cascade=orc["cascade"]["utility"], router=orc["router"]["utility"],
                     router_minus_cascade=orc["router"]["utility"] - orc["cascade"]["utility"]))
df_h = pd.DataFrame(rows)
display(df_h.round(3))
"""),
    code("""
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.5))
axes[0].plot(df_h.h, df_h.mean_gain, "-o", label="mean gain, best next rung − rung 0")
axes[0].plot(df_h.h, df_h.frac_help, "-s", label="fraction of queries that benefit")
axes[0].set_xlabel("headroom h"); axes[0].set_ylabel("quality"); axes[0].legend(fontsize=7)
axes[0].set_title("there is something to escalate for")

for col, lab, mk in (("cheap", "always rung 0", "o"), ("cascade", "oracle cascade", "D"),
                     ("router", "oracle router", "P")):
    axes[1].plot(df_h.h, df_h[col], "-" + mk, label=lab)
axes[1].set_xlabel("headroom h"); axes[1].set_ylabel("utility  $Q-\\\\lambda c$")
axes[1].set_title("and it is worth paying for")
axes[1].legend(fontsize=7)
fig.tight_layout(); plt.show()

print("structural price of cascading (router oracle − cascade oracle): "
      f"{df_h.router_minus_cascade.min():.3f} .. {df_h.router_minus_cascade.max():.3f}")
"""),

    md(r"""
## 2. Detectability — the channel a router does not have

A router sees `q`. A cascade sees `q` **and the answer embedding `r`**.
κ controls how much of the hidden failure is visible in `r`. The linear probe
below is an upper bound on what *any* predict-then-verify method can extract
from the embedding pair.

Self-consistency is the label-free competitor: it never looks at the query or
the embedding, only at whether resampled answers agree. In this world it is a
noisy proxy of quality on purpose — early versions made dispersion an almost
exact read-out of quality, which made it an unbeatable oracle and told us
nothing.
"""),
    code("""
rows = []
for k in [0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0]:
    cfg = P.ExpConfig(headroom=2.0, detectability=k, seed=0)
    ds = D.make_datasets(cfg.world(), 3000, 800, 3000, 0)
    tr, te = ds["train"], ds["test"]
    # raw-feature verifier (ridge on [q, r] -> Q), fit on half the training rows.
    # The split must be over QUERIES: build_quality_rows stacks rungs in blocks,
    # so a naive rows[:cut] split would train on rungs 0-1 and test on 2-3.
    rowsq = T.build_quality_rows(tr["q"], tr["R"], tr["Q"], D.LADDER)
    n = len(rowsq["y"])
    perm = np.random.default_rng(0).permutation(n)
    cut = n // 2
    itr, ite = perm[:cut], perm[cut:]
    X = np.concatenate([rowsq["q"], rowsq["r"]], 1)
    reg = Ridge(alpha=1.0).fit(X[itr], rowsq["y"][itr])
    q_te = T.build_quality_rows(te["q"], te["R"], te["Q"], D.LADDER)
    Xte = np.concatenate([q_te["q"], q_te["r"]], 1)
    r2 = r2_score(q_te["y"], reg.predict(Xte))

    y = (te["Q"][:, 1] - te["Q"][:, 0] > 0.05).astype(int)
    disp = B.consistency_dispersion(te, 0)
    rows.append(dict(k=k, probe_r2=r2,
                     auroc_gain_embed=EV.auroc(y, reg.predict(np.concatenate(
                         [te["q"], te["R"][:, 0]], 1))),
                     auroc_gain_disp=EV.auroc(y, disp),
                     auroc_quality_disp=EV.auroc((te["Q"][:, 0] < 0.6).astype(int), disp)))
df_k = pd.DataFrame(rows)
display(df_k.round(3))
"""),
    code("""
fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.5))
axes[0].plot(df_k.k, df_k.probe_r2, "-o")
axes[0].set_xlabel("detectability κ"); axes[0].set_ylabel("$R^2$")
axes[0].set_title("how much quality is readable from (q, r)")
axes[1].plot(df_k.k, df_k.auroc_gain_embed, "-o", label="verifier on (q, r)")
axes[1].plot(df_k.k, df_k.auroc_gain_disp, "-s", label="self-consistency")
axes[1].axhline(0.5, color="grey", lw=1, ls="--")
axes[1].set_xlabel("detectability κ"); axes[1].set_ylabel("AUROC")
axes[1].set_title("predicting 'the next rung is better'")
axes[1].legend(fontsize=7)
fig.tight_layout(); plt.show()
"""),

    md(r"""
## 3. Where the information lives

This is the diagnostic that changed the architecture.

A plain JEPA is trained to predict the **next** answer from the current state.
But the next model's idiosyncratic failure is, by construction, independent
noise: it cannot be predicted. An MSE-optimal encoder therefore learns to
*ignore* that direction — and that direction is exactly the failure evidence a
cascade needs.

The fix is a sufficiency term: a decoder `r ≈ dec(z)` trained jointly in stage
one, so the current answer stays recoverable from the latent. Below, both
variants are trained on identical data and probed for the hidden component
`logit_id` and for quality `Q`.
"""),
    code("""
cfg = P.ExpConfig(headroom=2.0, detectability=1.0, n_train=1500, n_val=500,
                  n_test=1500, stage1_epochs=10, n_queries=120, seed=0)
b_rec = P.build_world(cfg)                                    # with sufficiency
b_raw = P.build_world(P.ExpConfig(**{**cfg.__dict__, "lam_rec": 0.0}))  # without
tr, te = b_rec["ds"]["train"], b_rec["ds"]["test"]
K = len(D.LADDER)

def probe_table(model):
    rows = T.build_quality_rows(tr["q"], tr["R"], tr["Q"], D.LADDER)
    rows_te = T.build_quality_rows(te["q"], te["R"], te["Q"], D.LADDER)
    ztr, zte = T._features(model, rows["q"], rows["r"]), T._features(model, rows_te["q"], rows_te["r"])
    xtr = np.concatenate([rows["q"], rows["r"]], 1)
    xte = np.concatenate([rows_te["q"], rows_te["r"]], 1)
    oh = np.eye(K, dtype=np.float32)
    itr, ite = np.repeat(np.arange(K), len(tr["q"])), np.repeat(np.arange(K), len(te["q"]))
    xtr2, xte2 = np.concatenate([xtr, oh[itr]], 1), np.concatenate([xte, oh[ite]], 1)
    # targets must follow the block order of build_quality_rows
    yid_tr = np.concatenate([tr["logit_id"][:, int(m)] for m in D.LADDER])
    yid_te = np.concatenate([te["logit_id"][:, int(m)] for m in D.LADDER])

    def r2(a, b, c, d):
        return r2_score(d, Ridge(alpha=1.0).fit(a, b).predict(c))

    out = {}
    for name, A, C_ in (("JEPA z", ztr, zte), ("raw [q,r]", xtr, xte),
                        ("raw [q,r,onehot]", xtr2, xte2)):
        out[name] = dict(hidden_logit_id=r2(A, yid_tr, C_, yid_te),
                         quality=r2(A, rows["y"], C_, rows_te["y"]))
    return out

tab = pd.DataFrame({"with sufficiency": probe_table(b_rec["model"])["JEPA z"],
                    "without sufficiency": probe_table(b_raw["model"])["JEPA z"],
                    "raw [q,r]": probe_table(b_rec["model"])["raw [q,r]"],
                    "raw [q,r,onehot]": probe_table(b_rec["model"])["raw [q,r,onehot]"]})
display(tab.round(3))
"""),
    code("""
tab.T.plot.bar(figsize=(7.6, 3.3), rot=0)
plt.ylabel("linear-probe $R^2$ on the test split")
plt.title("what survives the latent bottleneck")
plt.ylim(0, 0.75)
plt.legend(fontsize=7, loc="upper left")
plt.tight_layout(); plt.show()
"""),

    md(r"""
## 4. Go / no-go verdict

The checks are only useful if they produce a decision. The cell below prints
what this world supports, computed from the numbers above rather than asserted
in prose.
"""),
    code("""
gain = df_h.loc[df_h.h == 2.0, "mean_gain"].item()
suff_lo = df_k.loc[df_k.k == 0.0, "probe_r2"].item()
suff_hi = df_k.loc[df_k.k == 1.0, "probe_r2"].item()
disp_lo = df_k.loc[df_k.k == 0.0, "auroc_gain_disp"].item()
disp_hi = df_k.loc[df_k.k == 1.0, "auroc_gain_disp"].item()
keep_rec = tab.loc["hidden_logit_id", "with sufficiency"]
keep_van = tab.loc["hidden_logit_id", "without sufficiency"]

print(f"1. HEADROOM     mean gain at h=2 is {gain:+.3f} quality. "
      f"{'Worth escalating.' if gain > 0.05 else 'Nothing to do.'}")
print(f"2. DETECTABILITY probe R2 goes {suff_lo:.3f} (k=0) -> {suff_hi:.3f} (k=1). "
      f"{'The answer carries the failure signal.' if suff_hi - suff_lo > 0.1 else 'The answer is uninformative.'}")
print(f"   self-consistency AUROC is {disp_lo:.3f} at k=0 and {disp_hi:.3f} at k=1: it is a "
      f"{'quality' if abs(disp_hi-disp_lo)<0.05 else 'kappa-dependent'} signal, as designed.")
print(f"3. SUFFICIENCY  hidden-component probe: {keep_van:.3f} without the reconstruction term, "
      f"{keep_rec:.3f} with it. The next-response objective alone loses "
      f"{100*(keep_rec-keep_van)/max(keep_rec,1e-9):.0f}% of the signal we need.")
print()
print(f"Verdict: with headroom h>=1 and κ>=0.5 a cascade study is meaningful, because the answer "
      f"carries evidence the query does not. At κ<0.3 that extra channel is weak (probe R2 "
      f"{suff_lo:.2f} vs {suff_hi:.2f} at κ=1): embedding-based cascades lose to the label-free "
      f"self-consistency signal, and notebook 03/C2 shows exactly that.")
"""),
])


# ===========================================================================
# 02 -- JEPA training
# ===========================================================================
n02 = nb([
    md(r"""
# 02 · Training the cascade world model

Stage 1 is self-supervised and uses **no labels**:

| term | target | why |
|---|---|---|
| transition `T(z_k, e_j)` | `z_j` from the EMA target encoder | what would model *j* answer next |
| goal `G(z_k)` | `z_final` | where this trajectory ends |
| sufficiency `dec(z_k)` | `r_k` | keep the current answer recoverable |
| VICReg | batch statistics | stop collapse |

Stage 2 fits three small heads on a labelled subset with the backbone frozen:
`Q̂(z)` (verifier), `Δ̂(z, e_j)` (value of continuation, used for stopping), and
`R̂(z, e_j)` (depth-1 router). The model embedding `e_m` is the onboarding
interface: a new LLM is one new 16-d vector.

This notebook checks that stage 1 actually trains, does not collapse, and
produces a latent that is *useful* rather than merely low-loss.
"""),
    code(SETUP),

    md("## 1. Stage 1 on a moderately hard world (h=2, κ=0.9)"),
    code("""
cfg = P.ExpConfig(headroom=2.0, detectability=0.9, n_train=1500, n_val=500,
                  n_test=1500, stage1_epochs=12, n_queries=200, seed=0)
ds = D.make_datasets(cfg.world(), cfg.n_train, cfg.n_val, cfg.n_test, cfg.seed)
tr, te = ds["train"], ds["test"]

m = Mo.CascadeWorldModel(len(D.MODEL_NAMES), D.D_Q, D.D_R, seed=cfg.seed)
hist = T.stage1_pretrain(m, tr["q"], tr["R"], D.LADDER, epochs=cfg.stage1_epochs,
                         seed=0, verbose=False, lam_rec=cfg.lam_rec)
print("parameters (backbone + heads):", m.n_params())
pd.DataFrame({k: v for k, v in hist.items()}).assign(epoch=lambda d: np.arange(1, len(d) + 1)).set_index("epoch").round(4)
"""),
    code("""
fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.3))
axes[0].plot(hist["loss"], "-o", ms=3); axes[0].set_title("total stage-1 loss")
axes[1].plot(hist["trans"], "-o", ms=3, label="transition")
axes[1].plot(hist["goal"], "-s", ms=3, label="goal")
axes[1].plot(hist["rec"], "-^", ms=3, label="sufficiency (reconstruction)")
axes[1].set_title("components"); axes[1].legend(fontsize=7)
axes[2].plot(hist["std"], "-o", ms=3, label="mean per-dim std")
axes[2].plot(hist["rank"], "-s", ms=3, label="effective rank")
axes[2].set_title("collapse monitor"); axes[2].legend(fontsize=7)
for ax in axes: ax.set_xlabel("epoch")
fig.tight_layout(); plt.show()

print(f"latent std {hist['std'][-1]:.3f} (target > 0.2), effective rank {hist['rank'][-1]:.1f} / {m.d_lat}")
"""),

    md(r"""
## 2. Is the latent *useful* or just low-loss?

Three probes on held-out data:

* **task identity** — can a linear map recover the task from `z`?
* **difficulty** — can it recover the visible difficulty `d`?
* **hidden failure** — can it recover the *hidden* per-(query, model) component
  `logit_id`, which is the thing a router cannot see?

The third one is the one that matters for cascading, and it is where a naive
next-response JEPA fails (see notebook 01, §3).
"""),
    code("""
T.fit_energy(m, tr["q"], tr["R"], D.LADDER, seed=0)
heads = P.fit_heads(m, tr, cfg.n_queries, seed=0)
display(pd.DataFrame(heads).T.round(3))

rows = T.build_quality_rows(tr["q"], tr["R"], tr["Q"], D.LADDER)
rows_te = T.build_quality_rows(te["q"], te["R"], te["Q"], D.LADDER)
ztr = T._features(m, rows["q"], rows["r"])
zte = T._features(m, rows_te["q"], rows_te["r"])

def multi_probe(ytr, yte):
    reg = Ridge(alpha=1.0).fit(ztr, ytr)
    return r2_score(yte, reg.predict(zte))

# per-row meta features (one row per rung, block order)
task_tr = np.tile(tr["task"], len(D.LADDER)); task_te = np.tile(te["task"], len(D.LADDER))
d_tr = np.tile(tr["d"], len(D.LADDER)); d_te = np.tile(te["d"], len(D.LADDER))
oh = np.eye(len(D.TASKS))
probe = pd.DataFrame({
    "task (balanced acc proxy R2)": [multi_probe(oh[task_tr], oh[task_te])],
    "difficulty d": [multi_probe(d_tr, d_te)],
    "quality Q": [multi_probe(rows["y"], rows_te["y"])],
    "hidden logit_id": [multi_probe(np.concatenate(
        [tr["logit_id"][:, int(x)] for x in D.LADDER]),
        np.concatenate([te["logit_id"][:, int(x)] for x in D.LADDER]))],
}, index=["linear probe R2"]).T
probe.round(3)
"""),

    md(r"""
## 3. Do the model embeddings recover the capability matrix?

`e_m` is supposed to be a *learned* model identity. If it is meaningful it
should line up with the true capability rows (which the model never sees during
stage 1). We compare the two 5×5 similarity matrices and report the Spearman
correlation over the 10 model pairs.

Two honest caveats: (a) 10 pairs is essentially anecdotal, and (b) canonical
correlation is *not* a valid check here — the 5×16 embedding matrix spans R⁵, so
CCA is 1.0 by construction no matter what the encoder learned. An earlier
version of this code reported exactly that meaningless 1.0.

In the executed run the pairwise Spearman is ≈ 0.0: the learned embedding does
**not** recover the capability structure. It only has to encode enough identity
for the transition and Δ heads, and that is a weaker requirement. We report the
negative result rather than hide it.
"""),
    code("""
print(m.score_capabilities(D.CAP))

E = np.asarray(m.P["emb"])
E = (E - E.mean(0)) / (E.std(0) + 1e-9)
Cs = (D.CAP - D.CAP.mean(0)) / (D.CAP.std(0) + 1e-9)
simE = np.corrcoef(E); simC = np.corrcoef(Cs)

fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
for ax, mat, title in ((axes[0], simE, "learned embedding similarity"),
                       (axes[1], simC, "true capability similarity")):
    im = ax.imshow(mat, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(5)); ax.set_xticklabels(D.MODEL_NAMES, rotation=45, ha="right", fontsize=6)
    ax.set_yticks(range(5)); ax.set_yticklabels(D.MODEL_NAMES, fontsize=6)
    ax.set_title(title); ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout(); plt.show()
"""),

    md(r"""
## 4. Is the energy head a useful uncertainty signal?

The energy head predicts the *log transition error* from `(z_k, e_j)` alone. If
it is informative, it should correlate with the actual gain that the transition
delivers — telling the policy when its own prediction is untrustworthy.
"""),
    code("""
nxt = int(D.LADDER[1]); cur = int(D.LADDER[0])
gain = te["Q"][:, nxt] - te["Q"][:, cur]
e_hat = m.energy(te["q"], te["R"][:, cur], nxt)
d_hat = m.delta(te["q"], te["R"][:, cur], nxt)
print(f"spearman(energy, true gain) {EV.spearman(e_hat, gain):+.3f}")
print(f"spearman(delta,  true gain) {EV.spearman(d_hat, gain):+.3f}")
print(f"AUROC(delta) {EV.auroc((gain > 0.05).astype(int), d_hat):.3f}")

fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.2))
axes[0].scatter(gain, d_hat, s=6, alpha=0.4); axes[0].set_xlabel("true gain 0→1"); axes[0].set_ylabel("Δ̂")
axes[0].set_title("value of continuation")
axes[1].scatter(gain, e_hat, s=6, alpha=0.4); axes[1].set_xlabel("true gain 0→1"); axes[1].set_ylabel("Ê")
axes[1].set_title("predicted transition error")
axes[2].scatter(d_hat, e_hat, s=6, alpha=0.4); axes[2].set_xlabel("Δ̂"); axes[2].set_ylabel("Ê")
axes[2].set_title("confidence vs predicted gain")
fig.tight_layout(); plt.show()
"""),

    md(r"""
## 5. Takeaways

* Stage 1 converges quickly and does not collapse (std stays well above zero,
  effective rank is high).
* The latent is predictive of task, difficulty and quality.
* **A next-response-only JEPA is not sufficient for cascading.** The
  reconstruction term is what keeps the hidden failure evidence alive; without
  it the Δ-head has less to work with, and the gap grows as labels get scarcer
  (notebook 03, C3).
* The energy head is only weakly related to the true gain — it is a *hint*, not
  a guarantee. That is why it enters the stopping rule with a small weight β
  rather than as the main term.
"""),
])


# ===========================================================================
# 03 -- cascade experiments
# ===========================================================================
n03 = nb([
    md(r"""
# 03 · Cascade experiments (C1–C8)

Loads `results/quick.json`, produced by

```bash
python src/run_experiments.py --quick --figures
```

Every learned policy had its operating point (an additive bias on its
escalation score) tuned on **validation**, then was evaluated once on **test**.
Pareto curves keep only operating points that are non-dominated on validation.
Label budgets are always counted in *queries*, and all methods see the same
queries.
"""),
    code(SETUP),
    code("""
path = os.path.join(ROOT, "results", "quick.json")
if not os.path.exists(path):
    raise SystemExit("run `python src/run_experiments.py --quick --figures` first")
R = json.load(open(path, encoding="utf-8"))
print("blocks:", list(R))
for k, v in R.items():
    print(f"  {k}: {v.get('name')}  ({v.get('seconds')} s)")
"""),

    md("## C1 · Headline: cost-quality frontier and utility"),
    code("""
c1 = R["C1"]
t = pd.DataFrame(c1["table"]).T
t = t[["label", "utility", "quality", "cost", "latency", "stages",
       "escalation_rate", "futility_rate", "missed_rate", "regret_router", "regret_cascade"]]
num = ["utility", "quality", "cost", "latency", "stages", "escalation_rate",
       "futility_rate", "missed_rate", "regret_router", "regret_cascade", "p95_latency"]
for c in num:
    if c in t:
        t[c] = pd.to_numeric(t[c], errors="coerce")
display(t.sort_values("utility", ascending=False).round(3))
print("setting:", c1["setting"])
print(f"JEPA vs {c1['paired_vs']}: {c1['paired_diff']['mean']:+.3f} "
      f"[{c1['paired_diff']['lo']:+.3f}, {c1['paired_diff']['hi']:+.3f}] 95% paired bootstrap")
print(f"rank {c1['rank']} of {c1['n_compared']+1}; oracle gap {c1['oracle_gap']:.3f}")
print("\\nverifier diagnostics")
display(pd.DataFrame(c1["diagnostics"]).round(3))
"""),
    code("""
import plots
fig, ax = plt.subplots(figsize=(6.4, 4.2))
plots.fig_pareto(c1, os.path.join(NBFIG, "_c1.png"))
from IPython.display import Image, display as d2
d2(Image(os.path.join(NBFIG, "_c1.png")))
"""),
    code("""
ext = ["frugalgpt", "frugalgpt_mlp", "automix", "automix_nolabel", "mot", "unified"]
print("published cascade benchmarks:")
display(t.loc[[k for k in ext if k in t.index],
             ["label", "utility", "quality", "cost", "escalation_rate"]]
        .sort_values("utility", ascending=False).round(3))
if c1.get("paired_by_method"):
    print("JEPA minus each published cascade (95% paired bootstrap)")
    display(pd.DataFrame(c1["paired_by_method"]).T.round(3))
"""),
    code("""
print("depth-1 routers (one call, one model):")
display(pd.DataFrame(c1["routers"]).T.round(3))
"""),

    md(r"""
### Reading C1

* The **oracle router** is better than the **oracle cascade** — it can skip the
  failed attempts. That is not a bug: it is the structural price of cascading,
  and it is why a cascade is only worth building when the query alone is not
  enough to route.
* At this setting JEPA is the best learned cascade by point estimate (0.740 vs
  AutoMix 0.739 and self-consistency 0.733), but both paired intervals include
  zero. Across the C8 settings AutoMix is ahead on average; the single C1
  ordering is not the whole result.
* The real JEPA advantage is label efficiency against a from-scratch Δ model
  (C3), not a higher peak here.
* The **published benchmarks** are the substantive comparison: FrugalGPT
  (scorer-gated), AutoMix (self-verification), Mixture-of-Thoughts (sample
  agreement) and Unified cascade routing. They use the same labels, rollout and
  validation tuning as JEPA. These are faithful *offline analogues* on
  embeddings, not prompt-level reimplementations; C8 repeats the comparison
  across world settings and reports win / tie / loss.
"""),

    md("## C2 · Phase diagram: when is cascading the right tool at all?"),
    code("""
c2 = R["C2"]
d = pd.DataFrame(c2["cells"])
piv = d.pivot(index="k", columns="h", values="jepa")
gain = d.assign(over_best=d.jepa - d.best_baseline,
                over_external=d.jepa - d.best_external,
                over_cheap=d.jepa - d.cheap)[
    ["h", "k", "over_best", "over_external", "over_cheap"]]
display(piv.round(3))
display(gain.pivot(index="k", columns="h", values="over_best").round(3))
display(gain.pivot(index="k", columns="h", values="over_external").round(3))
"""),
    code("""
from IPython.display import Image, display as d2
plots.fig_phase(c2, os.path.join(NBFIG, "_c2.png")); d2(Image(os.path.join(NBFIG, "_c2.png")))
"""),
    code("""
# the central comparison: routing degrades with headroom, cascading holds
sel = d.groupby("h")[["router_best", "oracle_router", "jepa", "best_baseline",
                      "best_external", "cheap"]].mean()
display(sel.round(3))
print("router loss from h=0 to h=3:",
      f"{sel.loc[0.0,'router_best'] - sel.loc[3.0,'router_best']:.3f}")
print("cascade loss (JEPA)        :", f"{sel.loc[0.0,'jepa'] - sel.loc[3.0,'jepa']:.3f}")
print("best-baseline cascade loss :",
      f"{sel.loc[0.0,'best_baseline'] - sel.loc[3.0,'best_baseline']:.3f}")
print("best-external cascade loss :",
      f"{sel.loc[0.0,'best_external'] - sel.loc[3.0,'best_external']:.3f}")
"""),

    md(r"""
### Reading C2

* At **h = 0** the hidden component is zero, so routing and cascading have the
  same information. The best router (0.811) therefore beats every cascade, and
  Unified's router+verifier (0.773) edges JEPA (0.760) among cascades: with a
  fully informative query there is nothing left for a cascade to discover.
* As **h** grows, the query stops revealing which model will do well: every
  router loses utility (−0.157 from h=0 to h=3, averaged over κ). A cascade still
  sees the answer, so JEPA degrades less (−0.092). But self-consistency is
  essentially flat (+0.007): at high h the honest conclusion is that the *extra
  channel* helps relative to routing, not that a learned latent beats the free
  agreement signal.
* **κ is the binding constraint.** With low detectability the answer is
  uninformative and no embedding-based verifier can help; self-consistency wins
  because it uses a different channel (sample agreement), not because it
  understands the answer.
* **The published benchmarks behave the same way.** Their best utility by cell
  is tracked in `best_external`; JEPA's margin over it is not assumed to be
  positive, and C8 reports the sign directly.
"""),

    md("## C3 · Label efficiency (and the sufficiency ablation)"),
    code("""
c3 = R["C3"]
d = pd.DataFrame(c3["rows"])
mean = d[d.variant == "recon"].groupby("budget")[
    ["jepa_delta", "mlp_delta", "ridge_delta", "mlp_verifier", "consistency",
     "frugalgpt", "automix", "mot", "unified", "cheap"]].mean()
display(mean.round(3))
eff = d.groupby(["variant", "budget"])[["delta_r2", "jepa_delta", "mlp_delta"]].mean()
display(eff.round(3))
"""),
    code("""
from IPython.display import Image, display as d2
plots.fig_labels(c3, os.path.join(NBFIG, "_c3.png")); d2(Image(os.path.join(NBFIG, "_c3.png")))
"""),
    code("""
# how many labels does each method need to reach a given utility?
target = 0.72
tab = {}
for name in ("jepa_delta", "mlp_delta", "mlp_verifier", "consistency",
             "frugalgpt", "automix", "mot", "unified"):
    sub = d[d.variant == "recon"].groupby("budget")[name].mean()
    ok = sub[sub >= target]
    tab[name] = int(ok.index.min()) if len(ok) else None
print(f"queries needed to reach utility {target}:", tab)
"""),

    md("## C4 · Ladder design"),
    code("""
c4 = R["C4"]
d4 = pd.DataFrame(c4["rows"])
d4["ladder"] = d4["ladder"].apply(lambda x: "→".join(map(str, x)))
display(d4[["ladder", "jepa", "best_baseline", "best_external", "router", "oracle_cascade",
            "oracle_router", "jepa_cost", "jepa_quality", "escalation", "oracle_gap"]].round(3))
"""),
    code("""
from IPython.display import Image, display as d2
plots.fig_ladder(c4, os.path.join(NBFIG, "_c4.png")); d2(Image(os.path.join(NBFIG, "_c4.png")))
"""),

    md("## C5 · Onboarding a held-out model with k logged queries"),
    code("""
c5 = R["C5"]
d5 = pd.DataFrame([{**r["r2"], **{f"U_{k}": v for k, v in r["utility"].items()},
                    "n": r["n"], "cheap": r["cheap"]} for r in c5["rows"]])
display(d5.round(3))
print("ladder used:", c5["ladder"])
"""),
    code("""
from IPython.display import Image, display as d2
plots.fig_onboarding(c5, os.path.join(NBFIG, "_c5.png")); d2(Image(os.path.join(NBFIG, "_c5.png")))
"""),

    md(r"""
### Reading C5

The fitted 16-d embedding only beats an untrained placeholder slot from ~32–64
queries on; at 8 queries it is noise (R² 0.016 vs 0.076). What *is* true at every
budget is that a from-scratch raw-feature Δ model on the same 8–16 queries is
worse than not escalating at all (R² < 0, utility = always-cheap), while the JEPA
path is already above always-cheap. So the defensible claim is "no new head is
needed and the cold start is cheap", not "8 queries are enough to learn a model".
"""),

    md("## C6 · Latency-sensitive operation"),
    code("""
c6 = R["C6"]
d6 = pd.DataFrame(c6["rows"])
display(d6.pivot(index="mu", columns="policy", values="utility").round(3))
display(d6.pivot(index="mu", columns="policy", values="p95").round(2))
"""),
    code("""
from IPython.display import Image, display as d2
plots.fig_latency(c6, os.path.join(NBFIG, "_c6.png")); d2(Image(os.path.join(NBFIG, "_c6.png")))
"""),

    md(r"""
## C8 · Published cascade and router benchmarks

This is the substantive external comparison. The benchmarks are the offline
analogues of the published methods:

| benchmark | paper | mechanism here |
|---|---|---|
| FrugalGPT | Chen et al., 2023 (arXiv:2305.05176) | answer scorer + tuned escalation threshold |
| AutoMix | Aggarwal et al., 2023 (arXiv:2310.12963) | meta-verifier on `(q, r, sample dispersion)` |
| Mixture-of-Thoughts | Yue et al., 2024 (arXiv:2402.07319) | resample-agreement cascade, label-free |
| Unified cascade routing | Dekoninck et al., 2025 (arXiv:2410.10347) | router-predicted target + verifier, can skip rungs |
| RouterEval suite | Ling et al., 2025 (arXiv:2503.10657) | linear / MLP / kNN / cluster / A3M / `r_o` routers |
| HybridLLM | Ding et al., 2024 (arXiv:2404.14618) | binary small-model-sufficient router |

They are **not** prompt-level reimplementations: the repository has embeddings,
not text, so text-level components (generation prompts, the FrugalGPT scorer
text, the AutoMix POMDP thresholds, RoBERTa encoders in RouterEval) are replaced
by their closest faithful analogue. Every method uses the same labelled queries,
the same rollout, and a validation-tuned operating point.
"""),
    code("""
c8 = R["C8"]
dc = pd.DataFrame(c8["cascade"])
display(dc.pivot_table(index=["h", "k"], columns="method", values="utility").round(3))
print("win / tie / loss (JEPA vs each published cascade, across settings)")
display(pd.DataFrame(c8["win_tie_loss"]).T)
ext = ["frugalgpt", "frugalgpt_mlp", "automix", "automix_nolabel", "mot", "unified"]
display(dc[dc.method.isin(ext)][
    ["h", "k", "method", "utility", "quality", "cost", "escalation", "auroc",
     "paired_mean", "paired_lo", "paired_hi"]].round(3))
"""),
    code("""
dr = pd.DataFrame(c8["routers"])
display(dr.pivot_table(index=["h", "k"], columns="method", values="utility").round(3))
display(dr[dr.method.isin(["routereval-knn", "routereval-cluster", "routereval-a3m",
                           "routereval-r_o", "hybridllm", "oracle-router"])][
    ["h", "k", "method", "utility", "mu", "Vr", "Ep", "cost"]].round(3))
"""),
    code("""
from IPython.display import Image, display as d2
plots.fig_benchmarks(c8, os.path.join(NBFIG, "_c8.png")); d2(Image(os.path.join(NBFIG, "_c8.png")))
"""),
    md(r"""
### Reading C8

* The win / tie / loss table is the head-to-head result. A tie means the paired
  bootstrap interval on the utility difference is small (|Δ| ≤ 0.005); it is not
  evidence that the methods are identical.
* **AutoMix is the strongest benchmark on average in this world.** Its
  meta-verifier consumes the sample-dispersion channel, which C1's Δ+energy
  policy does not, and it has the best mean escalation AUROC in C8. That is a
  genuine mechanism difference, not an implementation artifact: if the goal is
  "best cascade here", the published AutoMix recipe is the one to beat, and JEPA
  is slightly behind its mean across settings even though it is first at the
  single C1 headline setting.
* FrugalGPT's scorer *is* the repository's verifier mechanism, so the FrugalGPT
  rows coincide with the ridge / MLP verifier rows by construction. The value of
  C8 is the named, fully integrated comparison under one protocol.
* RouterEval's `mu` is the mean chosen-model quality, `Vr` is its ratio to the
  best single model, and `Ep` is the softmax routing entropy, exactly as in the
  upstream scripts. HybridLLM is a router, so it is never counted as a cascade
  win.
* The text encoders and generation-level components are the main adaptation gap;
  see the limitations in notebook 04 and the README.
"""),

    md("## C7 · Ablation: is the pretraining objective doing the work?"),
    code("""
c7 = R["C7"]
display(pd.DataFrame(c7["rows"]).round(3))
from IPython.display import Image, display as d2
plots.fig_ablation(c7, os.path.join(NBFIG, "_c7.png")); d2(Image(os.path.join(NBFIG, "_c7.png")))
"""),

    md(r"""
## C9 · Per-category benchmark (factual QA, summarization, coding, maths, creative)

This is the redesigned benchmark block. All methods see the same labelled queries, the same validation split, and the same test split; val/test are stratified so each of the five categories has an equal number of queries. Every method's operating point is tuned **inside that category on validation**, then evaluated once on the category's test queries. The metrics follow the published benchmarking style: utility (same as FrugalGPT/AutoMix performance under cost), mean quality and cost, partial AUC of the val-selected cost-quality frontier, AutoMix-style IBC (incremental benefit per cost) and Δ_IBC, plus paired bootstrap CIs against JEPA. Oracles are upper bounds only.
"""),
    code("""
c9 = R["C9"]
rows9 = pd.DataFrame(c9["rows"])
piv = rows9[rows9.method == "jepa_delta"].pivot_table(
    index="category", columns=["h", "k"], values="utility")
display(piv.round(3))
print("query counts per category:", c9["configs"][0]["counts"]["test"])
print("\\nJEPA utility by category and strongest published cascade:")
for sr in c9["per_setting"][0]:
    print(f"  {sr['category']:14s} JEPA={sr['jepa']:.3f}  "
          f"best={sr['best_external_name']}={sr['best_external']:.3f}")
"""),
    code("""
# Paper-style summary: macro-average utility/quality/cost and paired W/T/L.
display(pd.DataFrame(c9["aggregate"]).sort_values(["h", "k", "macro_utility"],
    ascending=[True, True, False]).round(3))
print("\\nFull category-method table (first setting):")
sub = rows9[(rows9.h == 1.5) & (rows9.k == 0.9)].copy()
sub["delta"] = sub.paired_vs_jepa.apply(lambda x: x["mean"] if x else np.nan)
sub["lo"] = sub.paired_vs_jepa.apply(lambda x: x["lo"] if x else np.nan)
sub["hi"] = sub.paired_vs_jepa.apply(lambda x: x["hi"] if x else np.nan)
display(sub[["category", "method", "utility", "quality", "cost", "escalation",
             "pareto_auc", "ibc", "delta_ibc", "delta", "lo", "hi"]].round(3))
"""),
    code("""
from IPython.display import Image, display as d2
plots.fig_categories(c9, os.path.join(NBFIG, "_c9.png")); d2(Image(os.path.join(NBFIG, "_c9.png")))
"""),
    md("## C10 · Model/configuration comparison (best config selected on validation)"),
    code("""
c10 = R["C10"]
d10 = pd.DataFrame(c10["rows"])
display(d10[["method", "config", "selected_on", "val_utility", "test_utility",
             "test_quality", "test_cost", "escalation", "is_best"]].round(3))
print("Best configuration per method (chosen on validation only):")
display(d10[d10.is_best].round(3))
"""),
    code("""
from IPython.display import Image, display as d2
plots.fig_configs(c10, os.path.join(NBFIG, "_c10.png")); d2(Image(os.path.join(NBFIG, "_c10.png")))
"""),
])


# ===========================================================================
# 04 -- summary
# ===========================================================================
n04 = nb([
    md(r"""
# 04 · Honest summary

This notebook turns the JSON into the claims the evidence supports, and the
claims it does not. It is deliberately written as *what survived* rather than
*what we hoped*.
"""),
    code(SETUP),
    code("""
R = json.load(open(os.path.join(ROOT, "results", "quick.json"), encoding="utf-8"))
out = []
c1 = R["C1"]
t = c1["table"]
learned = {k: v for k, v in t.items() if k not in
           ("oracle-cascade", "oracle-router", "always-cheap", "always-frontier")}
best = max(learned, key=lambda k: learned[k]["utility"])
out.append(("C1 best learned cascade", learned[best]["label"], learned[best]["utility"]))
out.append(("C1 JEPA cascade", t["jepa_delta"]["label"], t["jepa_delta"]["utility"]))
out.append(("C1 JEPA vs best (paired)", c1["paired_vs"],
            c1["paired_diff"]["mean"]))
display(pd.DataFrame(out, columns=["claim", "who", "value"]).round(3))
"""),
    code("""
c2 = R["C2"]; d = pd.DataFrame(c2["cells"])
display(d.assign(over_best=d.jepa - d.best_baseline,
                 over_cheap=d.jepa - d.cheap,
                 router_over_cheap=d.router_best - d.cheap)[
    ["h", "k", "jepa", "best_baseline", "router_best", "cheap",
     "over_best", "over_cheap", "router_over_cheap"]].round(3))
"""),
    code("""
c3 = R["C3"]; d3 = pd.DataFrame(c3["rows"])
e = d3[d3.variant == "recon"].groupby("budget")[["delta_r2", "jepa_delta", "mlp_delta"]].mean()
print("delta-head R2 and utility by label budget (with sufficiency term)")
display(e.round(3))
e0 = d3[d3.variant == "no-recon"].groupby("budget")[["delta_r2", "jepa_delta"]].mean()
print("without sufficiency term")
display(e0.round(3))
er = d3[d3.variant == "random-enc"].groupby("budget")[["delta_r2", "jepa_delta"]].mean()
print("with a random frozen encoder")
display(er.round(3))
"""),
    code("""
c5 = R["C5"]; d5 = pd.DataFrame([{**r["r2"], **r["utility"], "n": r["n"]} for r in c5["rows"]])
print("onboarding (test R2 of the gain into the new model, and cascade utility)")
display(d5.round(3))
"""),
    code("""
import embedding_walkthrough as EW
ex = EW.build_example()
print("category:", ex["category"], "| query dim:", ex["query_vector_dim"],
      "| response dim:", ex["response_vector_dim"], "| latent dim:", ex["latent_dim"])
print("query [q0..q7]    :", ex["query_first8"])
print("response r0[0..7] :", ex["response_first8"])
print("state z(q,r0)     :", ex["z_current_first8"])
print("state z(q,r1)     :", ex["z_after_next_first8"])
print("predicted z_hat   :", ex["z_predicted_first8"])
print(f"||z_hat-z1||={ex['prediction_error_l2']:.3f}  "
      f"predicted gain={ex['predicted_gain']:+.3f}  true gain={ex['true_gain']:+.3f}")
print("top latent dimensions contributing to the delta decision:")
display(pd.DataFrame(ex["top_contributing_dims"]).round(3))
"""),
    md(r"""
### How to read one JEPA embedding (concrete example)

The eight numbers above are a slice of one 64-dimensional latent `z = E(q, r0)`. The inputs are a 32-dimensional query embedding and a 16-dimensional answer embedding from the cheap rung. `z(q, r0)` is the model's *state* after seeing that answer; `z(q, r1)` is the state after seeing the next rung's answer. The world model predicts the latter from the former plus the learned embedding of the next model: `T(z(q, r0), e_m) -> z_hat`. The L2 error between `z_hat` and `z(q, r1)` is what the energy head learns to anticipate. Downstream, the delta head is linear in `[z, e_m]`, so its weights tell you which latent dimensions drove this exact escalation decision. The reconstruction term in stage 1 keeps the current answer recoverable from `z`, so the vector is not merely a compressed scalar quality score: it retains answer-specific failure evidence the query alone does not carry. Full write-up and the exact values are in the README section "One concrete JEPA embedding".
"""),
    code("""
c9 = R["C9"]; d9 = pd.DataFrame(c9["rows"])
print("per-category JEPA utility vs best published cascade:")
for sr in c9["per_setting"][0]:
    print(f"  {sr['category']:14s} JEPA={sr['jepa']:.3f}  "
          f"{sr['best_external_name']}={sr['best_external']:.3f}  "
          f"cheap={sr['cheap']:.3f}")
print("\\nMacro-average W/T/L against JEPA (positive delta = JEPA better):")
display(pd.DataFrame(c9["aggregate"]).round(3))
"""),
    code("""
c10 = R["C10"]; d10 = pd.DataFrame(c10["rows"])
print("best configuration per method (selected on validation):")
display(d10[d10.is_best][["method", "config", "val_utility", "test_utility"]].round(3))
"""),
    code("""
c8 = R["C8"]; d8 = pd.DataFrame(c8["cascade"])
print("published cascade benchmarks: utility across settings")
display(d8.pivot_table(index=["h", "k"], columns="method", values="utility").round(3))
print("win / tie / loss (JEPA vs each benchmark)")
display(pd.DataFrame(c8["win_tie_loss"]).T)
dr = pd.DataFrame(c8["routers"])
print("RouterEval / HybridLLM routers")
display(dr[dr.method.isin(["routereval-knn", "routereval-cluster", "routereval-a3m",
                           "routereval-r_o", "hybridllm", "oracle-router"])][
    ["h", "k", "method", "utility", "mu", "Vr", "Ep"]].round(3))
"""),
    md(r"""
## What the evidence supports

1. **Cascading needs a channel routing does not have.** When the query fully
   determines difficulty (h→0), depth-1 routing is nearly optimal and a cascade
   only pays for failed attempts. As h grows, every query-only router loses
   utility, while answer-aware cascading holds roughly flat (C2).
2. **Detectability, not headroom, is the binding constraint for a learned
   verifier.** With κ below ~0.3 the answer embedding carries little evidence and
   embedding-based stopping degrades toward the always-cheap policy (C2: 0.605 vs
   0.581 at h=3, κ=0.1). A label-free self-consistency signal still works — it
   measures agreement, which is a different channel.
3. **The pretraining objective decides what the latent can do.** A plain
   next-response JEPA discards the idiosyncratic failure direction because it
   is unpredictable; adding a sufficiency (reconstruction) term recovers most
   of a linear probe's hidden-component R² on the same data (01 §3, C7).
4. **Self-supervision buys label efficiency, not peak accuracy.** At 250–600
   labelled queries the JEPA Δ-head is at or near the top of the learned
   cascades; at low budgets it is clearly ahead of a from-scratch raw-feature
   delta model and much more stable (C3).
5. **Onboarding is one vector — but the vector needs ~32–64 queries.** On the
   extended ladder, the JEPA path is already above always-cheap at 8 logged
   queries, while a from-scratch raw-feature Δ model on the same queries is
   *worse than not escalating at all*. The fitted embedding itself only beats an
   untrained placeholder slot from ~32–64 queries on (C5): at 8 queries it is
   noise, and the honest claim is "no new head is needed", not "8 queries are
   enough".
6. **Ladder design matters and is measurable.** A 3-rung ladder that skips the
   cheapest rung is competitive with the 4-rung ladder at lower cost, and a
   2-rung [cheap, frontier] ladder is strictly worse (C4).
7. **The comparison against published cascades is now explicit — and it is
   not a clean win.** C8 runs FrugalGPT, AutoMix, Mixture-of-Thoughts, Unified
   cascade routing, the RouterEval router suite and HybridLLM under the same
   label budget and rollout. JEPA beats FrugalGPT, MoT and Unified on average,
   but **AutoMix is the strongest cascade on average across settings (0.734 vs
   0.724)** because its meta-verifier uses the sample-dispersion channel that
   the Δ+energy policy does not. The sign of every difference is reported as
   win / tie / loss, not assumed. These are offline analogues on embeddings, not
   prompt-level reproductions (see threats to validity).
8. **The category split changes the winner.** C9 tunes each method per category on validation, so categories with a large cheap-model capability gap (factual QA, summarization) have little headroom; the failure-prone categories (coding, maths) are where answer-aware cascades and self-verification matter most. The per-category W/T/L table (not the pooled leaderboard) is the honest place to decide where JEPA works.
9. **Tuned baselines are allowed to win.** C10 chooses the configuration using validation utility only, then reports test utility. FrugalGPT's ridge strength, AutoMix's meta-verifier width, and the JEPA energy weight all get a small explicit grid. If a tuned published baseline wins a category, it is reported as a win.

## What the evidence does *not* support

* **"JEPA beats strong baselines everywhere."** It does not. Self-consistency is
  a strong, free baseline; at high h and low κ it wins outright. Across the C8
  settings, AutoMix's meta-verifier has both a higher mean utility (0.734 vs
  0.724) and a higher mean escalation AUROC (0.811 vs 0.793). Reporting only the
  settings where JEPA wins would be dishonest.
* **"The router oracle is beatable."** It is not beatable by a prefix cascade in
  this world, by construction: routing skips failed payments. The relevant
  comparison is against *learned* routers and verifiers, and against the
  cascade oracle.
* **"The world model knows when it is wrong."** The energy head is only weakly
  correlated with the true gain. It is a small regulariser on the stopping rule,
  not a calibrated uncertainty estimate.
* **"These numbers transfer to real LLMs."** They do not, yet. The synthetic
  world is a controlled testbed with a known ground-truth failure channel. There
  is no real-data harness in this repository; the array contract a real run would
  have to satisfy is described in the README, and no real-data numbers are
  claimed anywhere.

## Threats to validity

* **World design.** `Q` is a monotone function of a logit that the response
  embedding partially reveals; real failures include reasoning errors that leave
  the surface form fluent and the embedding uninformative. That case is the
  κ→0 corner, which is exactly where the method fails.
* **Kelly-style judge labels.** Here `Q` is the exact outcome. With a real
  judge, label noise enters the Δ head and the verifier, and the "labels are
  free" premise weakens.
* **Cost/latency model.** Costs are static per call; real cascades have
  per-token costs and queueing. C6 only scratches this.
* **Scale.** 5 models, 5 tasks, 3k test queries, one synthetic family. All
  confidence intervals are over queries within a single world, not over worlds.
* **Baseline strength.** The MLP delta/verifier baselines get the same budget
  and early stopping but no hyper-parameter search; a well-tuned baseline could
  close the C1 gap. We deliberately did not tune baselines harder than our own
  heads.
* **Published benchmarks are offline analogues.** FrugalGPT's scorer, AutoMix's
  self-verification prompts and POMDP thresholds, MoT's reasoning paths, and
  RouterEval's RoBERTa encoders all operate on text upstream. Here they are
  ported to the logged `(q, r, Rs, Q)` arrays. The comparison is fair across
  methods in *this* world, but it is not a reproduction of the published
  prompt-level numbers. HybridLLM is a router and is reported separately from
  cascades. A published method winning a cell is reported as such.

## The obvious next step that this notebook does *not* do

Feed the sample-agreement statistic into the state, i.e.
`z_k = E(q, r_k, dispersion_k)`. C2 says the agreement channel is informative
exactly where the embedding channel is not, so a model with both should
dominate. That is a design change, not a hyper-parameter, and it is the
cheapest way to fix the κ→0 corner.
"""),
])


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, n in (("01_world_diagnostics", n01), ("02_jepa_training", n02),
                    ("03_cascade_experiments", n03), ("04_results_summary", n04)):
        p = os.path.join(OUT, name + ".ipynb")
        nbf.write(n, p)
        print("wrote", p)


if __name__ == "__main__":
    main()
