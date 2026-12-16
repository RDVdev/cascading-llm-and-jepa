"""
pipeline.py -- one place to build a world, train the model, fit baselines, and
turn everything into comparable policies.

Design rules that make the comparisons fair
-------------------------------------------
1. *Same label budget for everyone.*  A budget is counted in QUERIES (a logged
   query = the answer of every rung + its outcome).  Every method sees exactly
   the same queries, sliced by the same permutation seed.
2. *Same early-stopping protocol.*  Every learned head/baseline fits on 80% of
   its budget and stops on the remaining 20%.
3. *Same operating-point protocol.*  Every cascade policy gets an additive bias
   tuned on the VAL split, then is evaluated once on TEST.  Pareto curves keep
   only operating points that are non-dominated on VAL.
4. *Same decision rule.*  A delta policy is
        escalate iff  dQ_hat > lam * dcost (+ beta * energy)
   JEPA and the raw-feature baselines differ only in the representation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

import data as D
import models as Mo
import train_jepa as T
import baselines as B
import cascade as C
import external_baselines as XB
import routereval as RE

LADDER = D.LADDER


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
@dataclass
class ExpConfig:
    """Everything that changes between experiment cells."""
    headroom: float = 1.0
    detectability: float = 0.70
    rho: float = 0.50
    overthink: float = 1.50
    seed: int = 0

    n_train: int = 3000
    n_val: int = 1500
    n_test: int = 3000

    stage1_epochs: int = 20
    n_queries: int = 400          # labelled queries for stage-2 heads
    lam_rec: float = T.LAM_REC    # weight of the sufficiency / reconstruction term
    beta: float = 0.02           # energy penalty in the stopping rule
    d_lat: int = 64
    d_emb: int = 16
    hid: int = 128

    lam: float = D.LAM0
    mu: float = 0.0

    def world(self) -> D.WorldConfig:
        return D.WorldConfig(headroom=self.headroom, detectability=self.detectability,
                             rho=self.rho, overthink=self.overthink, seed=self.seed)


# ---------------------------------------------------------------------------
# world + model
# ---------------------------------------------------------------------------
def fit_heads(model, ds_train: dict, n_queries: int, seed: int = 0,
              ladder=LADDER) -> dict:
    """Stage-2 heads on a label budget counted in queries (all rungs each)."""
    q, R, Q = ds_train["q"], ds_train["R"], ds_train["Q"]
    K = len(ladder)
    npairs = sum(len(ladder) - 1 - a for a in range(len(ladder) - 1))
    return dict(
        quality=T.fit_quality_head(model, q, R, Q, ladder, n_labels=n_queries * K, seed=seed),
        route=T.fit_route_head(model, q, Q, ladder, n_labels=n_queries * K, seed=seed),
        delta=T.fit_delta_head(model, q, R, Q, ladder, n_labels=n_queries * npairs, seed=seed),
    )


def build_world(cfg: ExpConfig, random_encoder: bool = False, verbose: bool = False) -> dict:
    """Generate data, pretrain the JEPA backbone, fit energy + stage-2 heads."""
    ds = D.make_datasets(cfg.world(), cfg.n_train, cfg.n_val, cfg.n_test, cfg.seed)
    tr = ds["train"]

    model = Mo.CascadeWorldModel(len(D.MODEL_NAMES), D.D_Q, D.D_R, d_lat=cfg.d_lat,
                                 d_emb=cfg.d_emb, hid=cfg.hid, seed=cfg.seed)

    hist = None
    if not random_encoder:
        hist = T.stage1_pretrain(model, tr["q"], tr["R"], LADDER, epochs=cfg.stage1_epochs,
                                 seed=cfg.seed, verbose=verbose, lam_rec=cfg.lam_rec)
    else:
        # Control: keep the model embeddings, replace the learned encoder /
        # predictor with fresh random weights.  Same capacity, no SSL objective.
        import jax
        keys = jax.random.split(jax.random.PRNGKey(1234), 4)
        h, dl = model.hid, model.d_lat
        st = Mo.init_mlp(keys[0], model.d_q + model.d_r, h, dl)
        model.P = {**model.P,
                   "state": st,
                   "tgt": jax.tree_util.tree_map(lambda x: x, st),
                   "trans": Mo.init_mlp(keys[1], dl + cfg.d_emb, h, dl),
                   "goal": Mo.init_mlp(keys[2], dl, h, dl),
                   "rec": Mo.init_mlp(keys[3], dl, h, model.d_r)}

    energy = T.fit_energy(model, tr["q"], tr["R"], LADDER, seed=cfg.seed)
    heads = fit_heads(model, tr, cfg.n_queries, cfg.seed)
    if verbose:
        print("  heads", {k: round(v.get("val_r2", v.get("val_mse", 0)), 3)
                          for k, v in heads.items()}, flush=True)
    return dict(model=model, ds=ds, hist=hist, energy=energy, heads=heads,
                random_encoder=random_encoder)


def labelled(ds: dict, n_queries: int, seed: int = 0) -> dict:
    """Take exactly n_queries queries (all models), by a fixed permutation."""
    n = len(ds["q"])
    if n_queries is None or n_queries >= n:
        return ds
    rng = np.random.default_rng(10_000 + seed)
    idx = rng.permutation(n)[:n_queries]
    return {k: (v[idx] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v)
            for k, v in ds.items()}


# ---------------------------------------------------------------------------
# baselines
# ---------------------------------------------------------------------------
def fit_baselines(ds: dict, n_queries: int = 400, seed: int = 0,
                  steps: int = 900, ladder=LADDER) -> dict:
    """Fit every non-JEPA baseline on the same labelled queries."""
    s = labelled(ds, n_queries, seed)
    K, M = len(ladder), len(D.MODEL_NAMES)

    qrows = T.build_quality_rows(s["q"], s["R"], s["Q"], ladder)
    cheap, fallback = int(ladder[0]), int(ladder[-1])
    return dict(
        ridge_router=B.RidgeRouter().fit(s["q"], s["Q"][:, ladder]),
        mlp_router=B.MLPRouter(D.D_Q, K, seed=seed).fit(s["q"], s["Q"][:, ladder], steps=steps),
        ridge_verifier=B.RidgeVerifier().fit(qrows["q"], qrows["r"], qrows["y"]),
        mlp_verifier=B.MLPVerifier(D.D_Q, D.D_R, seed=seed).fit(
            qrows["q"], qrows["r"], qrows["y"], steps=steps),
        ridge_delta=B.RidgeDelta().fit(s["q"], s["R"], s["Q"], ladder),
        mlp_delta=B.MLPDelta(D.D_Q, D.D_R, M, seed=seed).fit(
            s["q"], s["R"], s["Q"], ladder, steps=steps),
        # published cascade analogues -------------------------------------------------
        frugalgpt=XB.FrugalGPT("ridge", D.D_Q, D.D_R).fit(
            qrows["q"], qrows["r"], qrows["y"]),
        frugalgpt_mlp=XB.FrugalGPT("mlp", D.D_Q, D.D_R, seed=seed).fit(
            qrows["q"], qrows["r"], qrows["y"], steps=steps),
        automix=XB.AutoMix(D.D_Q, D.D_R, seed=seed).fit(
            s, ladder, steps=steps, seed=seed),
        # RouterEval suite -----------------------------------------------------------
        knn_router=RE.KNNRouter(k=5).fit(s["q"], s["Q"][:, ladder]),
        cluster_router=RE.ClusterRouter(n_clusters=3, seed=seed).fit(
            s["q"], s["Q"][:, ladder]),
        a3m_router=RE.A3MRouter(k=5).fit(s["q"], s["Q"][:, ladder]),
        ro_router=RE.RORouter().fit(s["q"], s["Q"][:, ladder]),
        random_router=RE.RandomRouter(seed=seed).fit(s["q"], s["Q"][:, ladder]),
        hybridllm=XB.HybridLLM("ridge", D.D_Q, seed=seed).fit(
            s["q"], s["Q"], cheap, fallback),
    )


# ---------------------------------------------------------------------------
# score functions -> policies
# ---------------------------------------------------------------------------
def _next_pair(ladder, cur):
    lad = np.asarray(ladder)
    j = np.minimum(np.asarray(cur) + 1, len(lad) - 1)
    return lad[j], lad[np.asarray(cur)]


def jepa_delta_score(model, ladder=LADDER, use_energy: bool = True, beta: float = 0.02):
    def fn(q, r, cur, lam, mu):
        nxt, prv = _next_pair(ladder, cur)
        s = model.delta(q, r, nxt) - lam * (D.COSTS[nxt] - D.COSTS[prv])
        if use_energy:
            s = s - beta * model.energy(q, r, nxt)
        return s
    return fn


def jepa_quality_score(model):
    def fn(q, r, cur, lam, mu):
        return -model.quality(q, r)
    return fn


def raw_delta_score(mdl, ladder=LADDER):
    def fn(q, r, cur, lam, mu):
        nxt, prv = _next_pair(ladder, cur)
        pred = mdl.predict(q, r, nxt, len(D.MODEL_NAMES))
        return pred - lam * (D.COSTS[nxt] - D.COSTS[prv])
    return fn


def raw_verifier_score(mdl):
    def fn(q, r, cur, lam, mu):
        return -mdl.predict(q, r)
    return fn


class ConsistencyPolicy(C.Policy):
    """Self-consistency baseline (label-free).  Sample dispersion is per split,
    so the policy is bound to whichever split it is about to roll out on."""

    name = "self-consistency"

    def __init__(self, ladder=LADDER, bias=0.0):
        self.ladder, self.bias, self.disp = list(ladder), bias, None

    def bind(self, ds):
        self.disp = np.stack([B.consistency_dispersion(ds, int(m)) for m in self.ladder], 1)

    def reset(self):
        pass

    def with_bias(self, b):
        p = ConsistencyPolicy(self.ladder, b)
        p.disp = self.disp
        return p

    def escalation_score(self, q, r, cur, lam, mu):
        cur = np.asarray(cur)
        return self.disp[np.arange(len(cur)), cur] + self.bias


def _bind(policy, ds):
    if hasattr(policy, "bind"):
        policy.bind(ds)
    return policy


def build_policies(bundle: dict, baselines: dict, seed: int = 0,
                   ladder=LADDER, beta: float = 0.02) -> dict:
    """Name -> policy (bias still 0; tune() sets the operating point)."""
    m = bundle["model"]

    def route_fn(q):
        return baselines["ridge_router"].predict(q)

    def quality_fn(q, r):
        return baselines["mlp_verifier"].predict(q, r)

    return dict(
        jepa_delta=C.ScoredPolicy(jepa_delta_score(m, ladder, True, beta),
                                  "jepa-delta+energy"),
        jepa_delta_noe=C.ScoredPolicy(jepa_delta_score(m, ladder, False, beta),
                                      "jepa-delta"),
        jepa_verifier=C.ScoredPolicy(jepa_quality_score(m), "jepa-verifier"),
        mlp_verifier=C.ScoredPolicy(raw_verifier_score(baselines["mlp_verifier"]),
                                    "mlp-verifier"),
        ridge_verifier=C.ScoredPolicy(raw_verifier_score(baselines["ridge_verifier"]),
                                      "ridge-verifier"),
        mlp_delta=C.ScoredPolicy(raw_delta_score(baselines["mlp_delta"], ladder), "mlp-delta"),
        ridge_delta=C.ScoredPolicy(raw_delta_score(baselines["ridge_delta"], ladder),
                                   "ridge-delta"),
        consistency=ConsistencyPolicy(ladder),
        random=C.RandomPolicy(seed),
        # published cascade analogues ---------------------------------------------
        frugalgpt=C.ScoredPolicy(XB.frugalgpt_score(baselines["frugalgpt"]), "frugalgpt"),
        frugalgpt_mlp=C.ScoredPolicy(XB.frugalgpt_score(baselines["frugalgpt_mlp"]),
                                     "frugalgpt-mlp"),
        automix=XB.AutoMixPolicy(baselines["automix"], ladder),
        automix_nolabel=XB.AutoMixPolicy(None, ladder, label_free=True),
        mot=XB.MoTPolicy(ladder),
        unified=XB.UnifiedCascade(route_fn, quality_fn, ladder),
    )


# ---------------------------------------------------------------------------
# operating point + rollout helpers
# ---------------------------------------------------------------------------
def bias_grid(policy: C.Policy, ds: dict, lam: float, mu: float, n: int = 25,
              ladder=LADDER) -> np.ndarray:
    """Candidate biases: from 'never escalate' to 'always escalate'."""
    N = len(ds["q"])
    cur0 = np.zeros(N, np.int32)
    s0 = policy.escalation_score(ds["q"], ds["R"][:, ladder[0]], cur0, lam, mu)
    qs = np.quantile(s0, np.linspace(0.0, 1.0, n))
    return np.concatenate([-qs[::-1], [float(np.max(s0) + 1.0)]])   # ascending


def util(res: C.CascadeResult, lam: float, mu: float) -> float:
    return float((res.quality - lam * res.cost - mu * res.latency).mean())


def tune(policy: C.Policy, ds_val: dict, lam: float, mu: float = 0.0,
         ladder=LADDER, return_curve: bool = False):
    """Pick the validation-optimal bias; return (bias, val_summary[, val_curve]).

    The optional curve is the full validation cost-quality sweep. It is the same
    object used for Pareto plots and for FrugalGPT/AutoMix-style chart metrics;
    keeping it here guarantees those metrics see validation data only.
    """
    _bind(policy, ds_val)
    best_b, best_u, best_res = 0.0, -np.inf, None
    curve = []
    for b in bias_grid(policy, ds_val, lam, mu, ladder=ladder):
        res = C.run_cascade(policy.with_bias(float(b)), ds_val, ladder, lam, mu)
        u = util(res, lam, mu)
        curve.append((float(res.cost.mean()), float(res.quality.mean()), float(b), u))
        if u > best_u:
            best_b, best_u, best_res = float(b), u, res
    summary = C.summarize(best_res, ds_val, ladder, lam, mu)
    if return_curve:
        return best_b, summary, np.asarray(curve)
    return best_b, summary


def tuned_result(policy: C.Policy, ds_val: dict, ds_test: dict, lam: float,
                 mu: float = 0.0, ladder=LADDER) -> tuple[C.CascadeResult, float, dict]:
    b, vs = tune(policy, ds_val, lam, mu, ladder)
    _bind(policy, ds_test)
    res = C.run_cascade(policy.with_bias(b), ds_test, ladder, lam, mu)
    return res, b, vs


POLICY_LABELS = {
    "jepa_delta": "JEPA delta + energy",
    "jepa_delta_noe": "JEPA delta",
    "jepa_verifier": "JEPA verifier",
    "mlp_verifier": "MLP verifier",
    "ridge_verifier": "ridge verifier",
    "mlp_delta": "MLP delta (raw)",
    "ridge_delta": "ridge delta (raw)",
    "consistency": "self-consistency",
    "random": "random",
    # published benchmarks (offline analogues)
    "frugalgpt": "FrugalGPT (ridge scorer)",
    "frugalgpt_mlp": "FrugalGPT (MLP scorer)",
    "automix": "AutoMix (meta-verifier)",
    "automix_nolabel": "AutoMix (dispersion-only)",
    "mot": "Mixture-of-Thoughts",
    "unified": "Unified cascade routing",
}

ROUTER_LABELS = {
    "ridge-router": "linear router (RouterEval/MLPR_LinearR)",
    "mlp-router": "MLP router (RouterEval/MLPR_LinearR)",
    "jepa-router": "JEPA router",
    "routereval-knn": "kNN router (RouterEval)",
    "routereval-cluster": "KMeans cluster router (RouterEval)",
    "routereval-a3m": "A3M weighted kNN (RouterEval)",
    "routereval-r_o": "r_o: best single model (RouterEval)",
    "routereval-random": "random router (RouterEval)",
    "hybridllm": "HybridLLM (tuned threshold)",
    "oracle-router": "oracle router",
}

# The external methods are the ones with an actual published paper behind them.
EXTERNAL_CASCADES = ["frugalgpt", "frugalgpt_mlp", "automix", "automix_nolabel",
                     "mot", "unified"]
CLASSIC_CASCADES = ["mlp_verifier", "ridge_verifier", "mlp_delta", "ridge_delta",
                    "consistency"]
EXTERNAL_ROUTERS = ["routereval-knn", "routereval-cluster", "routereval-a3m",
                    "routereval-r_o", "routereval-random", "hybridllm"]


def eval_policy_set(policies: dict, ds_val: dict, ds_test: dict, lam: float,
                    mu: float = 0.0, ladder=LADDER, oracle: dict | None = None,
                    keep_results: bool = False) -> dict:
    """Tune on val, evaluate on test, summarise.  Adds the reference points."""
    out, results = {}, {}
    for name, pol in policies.items():
        res, b, _ = tuned_result(pol, ds_val, ds_test, lam, mu, ladder)
        s = C.summarize(res, ds_test, ladder, lam, mu)
        s["bias"] = b
        s["label"] = POLICY_LABELS.get(name, name)
        out[name] = s
        if keep_results:
            results[name] = res

    out["always-cheap"] = C.summarize(
        C.run_cascade(C.AlwaysStop(), ds_test, ladder, lam, mu), ds_test, ladder, lam, mu)
    out["always-cheap"]["label"] = "always stop at rung 0"
    out["always-frontier"] = C.summarize(
        C.run_cascade(C.AlwaysStop(), ds_test, ladder, lam, mu,
                      entry=np.full(len(ds_test["q"]), len(ladder) - 1, np.int32)),
        ds_test, ladder, lam, mu)
    out["always-frontier"]["label"] = "always call the last rung"
    if oracle is not None:
        for k in ("cascade", "router"):
            out[f"oracle-{k}"] = {**oracle[k],
                                  "label": "oracle " + k,
                                  "futility_rate": 0.0, "missed_rate": 0.0,
                                  "p95_latency": float("nan")}
    if keep_results:
        return out, results
    return out


def oracle_metrics(ds: dict, lam: float, mu: float = 0.0, ladder=LADDER) -> dict:
    """Reference points computed from the TRUE qualities (upper bounds only)."""
    Q = ds["Q"]
    lad = list(ladder)
    c, l = D.COSTS[lad], D.LATENCIES[lad]
    pc, pl = np.cumsum(c), np.cumsum(l)
    N = len(Q)
    rows = np.arange(N)

    Uc = C.prefix_utilities(Q, lad, lam, mu)
    jc = Uc.argmax(1)
    cascade = dict(utility=float(Uc[rows, jc].mean()),
                   quality=float(Q[rows, np.asarray(lad)[jc]].mean()),
                   cost=float(pc[jc].mean()), latency=float(pl[jc].mean()),
                   stages=float((jc + 1).mean()),
                   escalation_rate=float((jc > 0).mean()),
                   regret_cascade=0.0)

    Ur = Q[:, lad] - lam * c[None] - mu * l[None]
    jr = Ur.argmax(1)
    router = dict(utility=float(Ur[rows, jr].mean()),
                  quality=float(Q[rows, np.asarray(lad)[jr]].mean()),
                  cost=float(c[jr].mean()), latency=float(l[jr].mean()),
                  stages=1.0, escalation_rate=0.0, regret_cascade=0.0)

    cascade["regret_router"] = router["utility"] - cascade["utility"]
    router["regret_router"] = 0.0
    return dict(cascade=cascade, router=router)


# ---------------------------------------------------------------------------
# Pareto curves chosen on val, measured on test
# ---------------------------------------------------------------------------
def pareto(policy: C.Policy, ds_val: dict, ds_test: dict, lam: float,
           mu: float = 0.0, ladder=LADDER) -> np.ndarray:
    """Sweep the operating point, keep the points non-dominated ON VAL, then
    report their TEST (cost, quality, bias).

    This is the honest version of a cost-quality curve: the sweep is a model
    selection procedure, so the selection must not see test data.
    """
    val_rows, biases = [], []
    _bind(policy, ds_val)
    for b in bias_grid(policy, ds_val, lam, mu, ladder=ladder):
        rv = C.run_cascade(policy.with_bias(float(b)), ds_val, ladder, lam, mu)
        val_rows.append((float(rv.cost.mean()), float(rv.quality.mean())))
        biases.append(float(b))
    val_rows = np.asarray(val_rows)

    keep, best = [], -np.inf
    for i in np.argsort(val_rows[:, 0]):
        if val_rows[i, 1] > best + 1e-9:
            keep.append(i)
            best = val_rows[i, 1]

    _bind(policy, ds_test)
    rows = []
    for i in keep:
        rt = C.run_cascade(policy.with_bias(biases[i]), ds_test, ladder, lam, mu)
        rows.append((float(rt.cost.mean()), float(rt.quality.mean()), biases[i]))
    return np.asarray(rows)


def router_qhats(baselines: dict, model, ds: dict, ladder=LADDER) -> dict:
    """Predicted quality per rung for every depth-1 router."""
    return {
        "ridge-router": baselines["ridge_router"].predict(ds["q"]),
        "mlp-router": baselines["mlp_router"].predict(ds["q"]),
        "jepa-router": model.route_all(ds["q"], list(ladder)),
        "routereval-knn": baselines["knn_router"].predict(ds["q"]),
        "routereval-cluster": baselines["cluster_router"].predict(ds["q"]),
        "routereval-a3m": baselines["a3m_router"].predict(ds["q"]),
        "routereval-r_o": baselines["ro_router"].predict(ds["q"]),
        "routereval-random": baselines["random_router"].predict(ds["q"]),
    }


def _choice_result(choice, data, ladder=LADDER, lam=0.0, mu=0.0) -> C.CascadeResult:
    """Build a CascadeResult for a fixed depth-1 model choice per query."""
    lad = np.asarray(ladder)
    choice = np.asarray(choice, np.int32)
    idx = np.arange(len(choice))
    quality = data["Q"][idx, choice].astype(np.float32)
    cost = D.COSTS[choice].astype(np.float32)
    latency = (data["lat"][idx, choice] if "lat" in data
               else D.LATENCIES[choice]).astype(np.float32)
    return C.CascadeResult(
        quality=quality, cost=cost, latency=latency,
        stages=np.ones(len(choice), np.int32), choice=choice,
        first_quality=quality.copy(), first_cost=cost.copy(),
        escalated=np.zeros(len(choice), bool),
    )


def tune_hybridllm(model, ds_val: dict, ds_test: dict, lam: float,
                   ladder=LADDER, mu: float = 0.0) -> dict:
    """Tune the HybridLLM sufficiency threshold on val, evaluate once on test."""
    cheap, fallback = int(ladder[0]), int(ladder[-1])
    pv = model.predict_proba(ds_val["q"])
    thetas = np.unique(np.concatenate([np.quantile(pv, np.linspace(0.0, 1.0, 25)),
                                       [1.1]]))
    best_t, best_u = 0.0, -np.inf
    for t in thetas:
        res = _choice_result(RE.choice_for_threshold(pv, cheap, fallback, t),
                             ds_val, ladder, lam, mu)
        u = util(res, lam, mu)
        if u > best_u:
            best_t, best_u = float(t), u
    pt = model.predict_proba(ds_test["q"])
    res = _choice_result(RE.choice_for_threshold(pt, cheap, fallback, best_t),
                         ds_test, ladder, lam, mu)
    s = C.summarize(res, ds_test, ladder, lam, mu)
    best_single = float(max(ds_test["Q"][:, int(m)].mean() for m in ladder))
    s.update(bias=best_t, label=ROUTER_LABELS["hybridllm"],
             mu=float(s["quality"]), Vr=float(s["quality"]) / max(best_single, 1e-9),
             Ep=RE.entropy_of_binary(pt), best_single=best_single)
    return s


def router_utilities(baselines: dict, model, ds: dict, lam: float,
                     ladder=LADDER, ds_val: dict | None = None,
                     mu: float = 0.0) -> dict:
    """Depth-1 routing baselines (one call, one model)."""
    out = {}
    for name, qh in router_qhats(baselines, model, ds, ladder).items():
        res = C.run_router(qh, ds, ladder, lam, mu)
        s = C.summarize(res, ds, ladder, lam, mu)
        m = RE.router_metrics(qh, ds, ladder, lam, mu)
        s.update(mu=m["mu"], Vr=m["Vr"], Ep=m["Ep"], best_single=m["best_single"])
        s["label"] = ROUTER_LABELS.get(name, name)
        out[name] = s
    if ds_val is not None and "hybridllm" in baselines:
        out["hybridllm"] = tune_hybridllm(baselines["hybridllm"], ds_val, ds,
                                          lam, ladder, mu)
    return out
