"""
experiments.py -- C1..C6.

C1  headline cost-quality comparison at one world setting
C2  phase diagram in (headroom, detectability)
C3  label efficiency, including the no-sufficiency ablation
C4  ladder design (which rungs to include / in what order)
C5  onboarding a held-out model with k logged queries
C6  latency-sensitive regime

Every experiment returns plain Python objects so it can be dumped to JSON and
re-plotted in the notebooks.
"""
from __future__ import annotations

import time
import numpy as np

import data as D
import models as Mo
import train_jepa as T
import baselines as B
import cascade as C
import evaluate as EV
import pipeline as P

LADDER = D.LADDER

PRESETS = {
    "quick": dict(n_train=1500, n_val=800, n_test=1500, stage1_epochs=12, n_queries=250),
    "full": dict(n_train=4000, n_val=2000, n_test=4000, stage1_epochs=25, n_queries=600),
}


def _cfg(preset: str, **kw) -> P.ExpConfig:
    base = dict(PRESETS[preset])
    base.update(kw)
    return P.ExpConfig(**base)


def _r(x):
    """round for JSON friendliness, and make numpy scalars plain floats"""
    if isinstance(x, dict):
        return {k: _r(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_r(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_r(v) for v in x.tolist()]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    return x


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------
def _marginal(res: C.CascadeResult, lam: float, mu: float = 0.0):
    return res.quality - lam * res.cost - mu * res.latency


def verifier_diagnostics(bundle, bl, ds, ladder=LADDER) -> dict:
    """Quality-prediction accuracy and escalation AUROC on the test split."""
    model, Q, R = bundle["model"], ds["Q"], ds["R"]
    rows = T.build_quality_rows(ds["q"], R, Q, ladder)
    preds = {
        "jepa-verifier": model.quality(rows["q"], rows["r"]),
        "mlp-verifier": bl["mlp_verifier"].predict(rows["q"], rows["r"]),
        "ridge-verifier": bl["ridge_verifier"].predict(rows["q"], rows["r"]),
    }
    out = {"quality_heads": {}}
    for k, v in preds.items():
        out["quality_heads"][k] = dict(
            r2=T._r2(rows["y"], v), mae=float(np.abs(v - rows["y"]).mean()),
            ece=EV.ece(rows["y"], v), spearman=EV.spearman(rows["y"], v))

    a, nxt = int(ladder[0]), int(ladder[1])
    y = (Q[:, nxt] - Q[:, a] > 0.05).astype(int)
    ra = R[:, a]
    mid = np.full(len(ds["q"]), nxt, np.int32)
    scores = {
        "oracle (true gain)": Q[:, nxt] - Q[:, a],
        "jepa-delta": model.delta(ds["q"], ra, nxt),
        "mlp-delta": bl["mlp_delta"].predict(ds["q"], ra, mid, len(D.MODEL_NAMES)),
        "ridge-delta": bl["ridge_delta"].predict(ds["q"], ra, mid, len(D.MODEL_NAMES)),
        "jepa-verifier (-Q)": -model.quality(ds["q"], ra),
        "mlp-verifier (-Q)": -bl["mlp_verifier"].predict(ds["q"], ra),
        "self-consistency": B.consistency_dispersion(ds, a),
    }
    out["escalation_auroc"] = {k: EV.auroc(y, v) for k, v in scores.items()}
    out["label_rate"] = float(y.mean())
    out["n"] = int(len(y))
    return out


# ---------------------------------------------------------------------------
# C1 headline
# ---------------------------------------------------------------------------
def exp_headline(preset="quick", h=1.5, k=0.9, seed=0, verbose=True) -> dict:
    t0 = time.time()
    cfg = _cfg(preset, headroom=h, detectability=k, seed=seed)
    b = P.build_world(cfg, verbose=verbose)
    va, te = b["ds"]["val"], b["ds"]["test"]
    bl = P.fit_baselines(b["ds"]["train"], cfg.n_queries, seed)
    pol = P.build_policies(b, bl, seed, D.LADDER, cfg.beta)
    orc = P.oracle_metrics(te, cfg.lam)
    table, results = P.eval_policy_set(pol, va, te, cfg.lam, oracle=orc, keep_results=True)

    # paired bootstrap: JEPA vs the best non-JEPA cascade on the same queries
    ref = max((n for n in P.POLICY_LABELS if n not in ("jepa_delta", "jepa_delta_noe")),
              key=lambda n: table[n]["utility"])
    u_j, u_b = _marginal(results["jepa_delta"], cfg.lam), _marginal(results[ref], cfg.lam)
    diff, lo, hi = EV.paired_diff_ci(u_j, u_b, n=2000, seed=seed)
    better = sum(1 for n in P.POLICY_LABELS if n != "jepa_delta")
    rank = 1 + sum(1 for n in P.POLICY_LABELS if n != "jepa_delta"
                   and table[n]["utility"] > table["jepa_delta"]["utility"])

    curves = {}
    for name in ("jepa_delta", "jepa_delta_noe", "jepa_verifier", "mlp_verifier",
                 "ridge_verifier", "mlp_delta", "ridge_delta", "consistency", "random"):
        curves[name] = P.pareto(pol[name], va, te, cfg.lam).tolist()

    routers = P.router_utilities(bl, b["model"], te, cfg.lam)
    routers.update({f"oracle-router": {**orc["router"], "label": "oracle router"}})
    diag = verifier_diagnostics(b, bl, te)
    P_diag = diag

    out = dict(
        name="C1_headline", setting=dict(h=h, k=k, seed=seed, lam=cfg.lam,
                                         mu=cfg.mu, n_queries=cfg.n_queries,
                                         n_test=cfg.n_test, preset=preset),
        table=table, curves=curves, routers=routers, diagnostics=P_diag,
        paired_vs=ref, paired_diff=dict(mean=diff, lo=lo, hi=hi),
        rank=rank, n_compared=better,
        always_cheap_marginal_gain=float(table["jepa_delta"]["utility"]
                                         - table["always-cheap"]["utility"]),
        oracle_gap=float(orc["cascade"]["utility"] - table["jepa_delta"]["utility"]),
        seconds=round(time.time() - t0, 1),
    )
    if verbose:
        print(f"[C1] {out['seconds']}s  jepa={table['jepa_delta']['utility']:.3f} "
              f"best={ref}:{table[ref]['utility']:.3f} rank={rank}/{better+1} "
              f"oracle-gap={out['oracle_gap']:.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# C2 phase diagram
# ---------------------------------------------------------------------------
def exp_phase(preset="quick", hs=None, ks=None, seed=0, verbose=True) -> dict:
    t0 = time.time()
    if preset == "quick":
        hs = [0.0, 1.0, 2.0, 3.0] if hs is None else hs
        ks = [0.1, 0.4, 0.7, 1.0] if ks is None else ks
    else:
        hs = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0] if hs is None else hs
        ks = [0.05, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0] if ks is None else ks

    cells = []
    for h in hs:
        for k in ks:
            cfg = _cfg(preset, headroom=h, detectability=k, seed=seed)
            b = P.build_world(cfg)
            va, te = b["ds"]["val"], b["ds"]["test"]
            bl = P.fit_baselines(b["ds"]["train"], cfg.n_queries, seed)
            pol = P.build_policies(b, bl, seed, D.LADDER, cfg.beta)
            table = P.eval_policy_set(pol, va, te, cfg.lam)
            orc = P.oracle_metrics(te, cfg.lam)
            routers = P.router_utilities(bl, b["model"], te, cfg.lam)

            base_names = ["mlp_verifier", "ridge_verifier", "mlp_delta",
                          "ridge_delta", "consistency"]
            best_name = max(base_names, key=lambda n: table[n]["utility"])
            best_router = max(routers, key=lambda n: routers[n]["utility"])
            cells.append(dict(
                h=h, k=k,
                jepa=table["jepa_delta"]["utility"],
                jepa_noe=table["jepa_delta_noe"]["utility"],
                jepa_verifier=table["jepa_verifier"]["utility"],
                best_baseline=table[best_name]["utility"], best_baseline_name=best_name,
                consistency=table["consistency"]["utility"],
                cheap=table["always-cheap"]["utility"],
                frontier=table["always-frontier"]["utility"],
                oracle_cascade=orc["cascade"]["utility"],
                oracle_router=orc["router"]["utility"],
                router_best=routers[best_router]["utility"], router_best_name=best_router,
                jepa_escalation=table["jepa_delta"]["escalation_rate"],
                jepa_cost=table["jepa_delta"]["cost"],
                jepa_quality=table["jepa_delta"]["quality"],
                best_quality=table[best_name]["quality"],
                best_cost=table[best_name]["cost"],
            ))
            print(f"  h={h:.1f} k={k:.2f}  jepa={cells[-1]['jepa']:.3f} "
                  f"best({best_name})={cells[-1]['best_baseline']:.3f} "
                  f"cheap={cells[-1]['cheap']:.3f}", flush=True)

    out = dict(name="C2_phase", preset=preset, hs=list(hs), ks=list(ks), cells=cells,
               seconds=round(time.time() - t0, 1))
    if verbose:
        print(f"[C2] {out['seconds']}s  {len(cells)} cells", flush=True)
    return out


# ---------------------------------------------------------------------------
# C3 label efficiency
# ---------------------------------------------------------------------------
def exp_labels(preset="quick", h=1.5, k=0.9, budgets=None, seeds=(0, 1),
               verbose=True) -> dict:
    t0 = time.time()
    budgets = ([40, 80, 160, 320] if preset == "quick"
               else [25, 50, 100, 200, 400, 800]) if budgets is None else budgets
    keep = ["jepa_delta", "jepa_delta_noe", "mlp_delta", "ridge_delta",
            "mlp_verifier", "ridge_verifier", "consistency"]
    rows = []
    for seed in seeds:
        cfg = _cfg(preset, headroom=h, detectability=k, seed=seed, n_queries=max(budgets))
        variants = {
            "recon": P.build_world(cfg),
            "no-recon": P.build_world(P.ExpConfig(**{**cfg.__dict__, "lam_rec": 0.0})),
            "random-enc": P.build_world(cfg, random_encoder=True),
        }
        va, te = variants["recon"]["ds"]["val"], variants["recon"]["ds"]["test"]
        for nq in budgets:
            for tag, bb in variants.items():
                bb["heads"] = P.fit_heads(bb["model"], bb["ds"]["train"], nq, seed)
                bl = P.fit_baselines(bb["ds"]["train"], nq, seed, steps=700)
                pol = P.build_policies(bb, bl, seed, D.LADDER, cfg.beta)
                table = P.eval_policy_set(pol, va, te, cfg.lam)
                rec = dict(seed=seed, budget=nq, variant=tag,
                           delta_r2=float(bb["heads"]["delta"]["val_r2"]),
                           quality_r2=float(bb["heads"]["quality"]["val_r2"]))
                for name in keep:
                    rec[name] = table[name]["utility"]
                rec["cheap"] = table["always-cheap"]["utility"]
                rows.append(rec)
        print(f"  seed {seed} done  ({round(time.time()-t0,1)}s)", flush=True)

    out = dict(name="C3_labels", preset=preset, h=h, k=k, budgets=list(budgets),
               seeds=list(seeds), rows=rows, seconds=round(time.time() - t0, 1))
    if verbose:
        print(f"[C3] {out['seconds']}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# C4 ladder design
# ---------------------------------------------------------------------------
def exp_ladder(preset="quick", h=1.5, k=0.9, seed=0, verbose=True,
               ladders=None) -> dict:
    t0 = time.time()
    ladders = ([[0, 1, 2, 3], [0, 1, 3], [0, 2, 3], [0, 3], [0, 1, 2], [1, 2, 3]]
               if ladders is None else ladders)
    cfg = _cfg(preset, headroom=h, detectability=k, seed=seed)
    b = P.build_world(cfg)                      # backbone sees all ladder pairs once
    va, te = b["ds"]["val"], b["ds"]["test"]
    rows = []
    for lad in ladders:
        P.fit_heads(b["model"], b["ds"]["train"], cfg.n_queries, seed, ladder=lad)
        bl = P.fit_baselines(b["ds"]["train"], cfg.n_queries, seed, ladder=lad)
        pol = P.build_policies(b, bl, seed, ladder=lad, beta=cfg.beta)
        table = P.eval_policy_set(pol, va, te, cfg.lam, ladder=lad)
        orc = P.oracle_metrics(te, cfg.lam, ladder=lad)
        routers = P.router_utilities(bl, b["model"], te, cfg.lam, ladder=lad)
        best_router = max(routers, key=lambda n: routers[n]["utility"])
        rows.append(dict(
            ladder=list(lad), costs=[float(D.COSTS[m]) for m in lad],
            jepa=table["jepa_delta"]["utility"],
            best_baseline=max(table[n]["utility"] for n in
                              ("mlp_verifier", "ridge_verifier", "mlp_delta",
                               "ridge_delta", "consistency")),
            router=routers[best_router]["utility"], router_name=best_router,
            cheap=table["always-cheap"]["utility"],
            oracle_cascade=orc["cascade"]["utility"],
            oracle_router=orc["router"]["utility"],
            jepa_cost=table["jepa_delta"]["cost"],
            jepa_quality=table["jepa_delta"]["quality"],
            escalation=table["jepa_delta"]["escalation_rate"],
            oracle_gap=orc["cascade"]["utility"] - table["jepa_delta"]["utility"],
        ))
        print(f"  ladder {lad}  jepa={rows[-1]['jepa']:.3f} "
              f"oracle={rows[-1]['oracle_cascade']:.3f} "
              f"router={rows[-1]['router']:.3f}", flush=True)
    out = dict(name="C4_ladder", preset=preset, h=h, k=k, seed=seed,
               rows=rows, seconds=round(time.time() - t0, 1))
    if verbose:
        print(f"[C4] {out['seconds']}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# C5 onboarding
# ---------------------------------------------------------------------------
def exp_onboarding(preset="quick", h=1.5, k=0.9, seed=0, verbose=True,
                   ks=None, base=(0, 1), new_model=4) -> dict:
    """Insert the held-out model after rung `base[-1]`; ladder becomes
    [0, 1, new, 2, 3] with a monotone cost sequence."""
    t0 = time.time()
    ks = [8, 16, 32, 64, 128] if ks is None else ks
    cfg = _cfg(preset, headroom=h, detectability=k, seed=seed)
    b = P.build_world(cfg)
    va, te = b["ds"]["val"], b["ds"]["test"]
    bl = P.fit_baselines(b["ds"]["train"], cfg.n_queries, seed)
    lad = [0, 1, new_model, 2, 3]
    m = b["model"]
    tr = b["ds"]["train"]
    prev = base[-1]

    rows = []
    rng = np.random.default_rng(seed + 99)
    order = rng.permutation(len(tr["q"]))
    for n in ks:
        idx = order[:n]
        qk, rp, rn = tr["q"][idx], tr["R"][idx, prev], tr["R"][idx, new_model]
        qp, qn = tr["Q"][idx, prev], tr["Q"][idx, new_model]

        # (a) one new embedding vector, heads untouched
        m_emb = T.fit_model_embedding(m, qk, rp, rn, qp, qn, slot=new_model, seed=seed)

        # (b) no adaptation (the held-out slot keeps its random init)
        m_rand = m.clone()

        # (c) raw-feature delta model trained from scratch on the same queries
        X = B.delta_features(qk, rp, np.full(n, new_model, np.int32), len(D.MODEL_NAMES))
        y = qn - qp
        delta_mlp = B.MLPDelta(D.D_Q, D.D_R, len(D.MODEL_NAMES), seed=seed)
        delta_mlp.fit_rows(X, y, steps=700, lr=3e-3, wd=1e-3)
        delta_ridge = B.RidgeDelta().fit_rows(X, y)

        def gain_r2(pred):
            yt = te["Q"][:, new_model] - te["Q"][:, prev]
            pt = pred(te["q"], te["R"][:, prev])
            return T._r2(yt, pt)

        r2 = dict(
            jepa_embed=gain_r2(lambda q, r: m_emb.delta(q, r, new_model)),
            jepa_noadapt=gain_r2(lambda q, r: m_rand.delta(q, r, new_model)),
            mlp_delta=gain_r2(lambda q, r: delta_mlp.predict(q, r, new_model,
                                                             len(D.MODEL_NAMES))),
            ridge_delta=gain_r2(lambda q, r: delta_ridge.predict(q, r, new_model,
                                                                 len(D.MODEL_NAMES))),
        )

        # cascade utility on the extended ladder
        def util_of(policy):
            return P.eval_policy_set({"_": policy}, va, te, cfg.lam, ladder=lad)["_"]["utility"]

        u = dict(
            jepa_embed=util_of(C.ScoredPolicy(
                P.jepa_delta_score(m_emb, lad, True, cfg.beta), "onboard-jepa")),
            jepa_noadapt=util_of(C.ScoredPolicy(
                P.jepa_delta_score(m_rand, lad, True, cfg.beta), "onboard-no")),
            mlp_delta=util_of(C.ScoredPolicy(
                P.raw_delta_score(delta_mlp, lad), "onboard-mlp")),
            ridge_delta=util_of(C.ScoredPolicy(
                P.raw_delta_score(delta_ridge, lad), "onboard-ridge")),
        )
        cheap = P.eval_policy_set({}, va, te, cfg.lam, ladder=lad)["always-cheap"]["utility"]
        rows.append(dict(n=n, ladder=lad, r2=r2, utility=u, cheap=cheap))
        print(f"  n={n:4d}  r2 jepa={r2['jepa_embed']:+.3f} mlp={r2['mlp_delta']:+.3f} "
              f"| U jepa={u['jepa_embed']:.3f} mlp={u['mlp_delta']:.3f} "
              f"cheap={cheap:.3f}", flush=True)

    out = dict(name="C5_onboarding", preset=preset, h=h, k=k, seed=seed, ladder=lad,
               rows=rows, seconds=round(time.time() - t0, 1))
    if verbose:
        print(f"[C5] {out['seconds']}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# C6 latency
# ---------------------------------------------------------------------------
def exp_latency(preset="quick", h=1.5, k=0.9, seed=0, verbose=True, mus=None) -> dict:
    t0 = time.time()
    mus = [0.0, 0.01, 0.05, 0.2] if mus is None else mus
    cfg = _cfg(preset, headroom=h, detectability=k, seed=seed)
    b = P.build_world(cfg)
    va, te = b["ds"]["val"], b["ds"]["test"]
    bl = P.fit_baselines(b["ds"]["train"], cfg.n_queries, seed)
    pol = P.build_policies(b, bl, seed, D.LADDER, cfg.beta)
    names = ["jepa_delta", "jepa_verifier", "mlp_verifier", "consistency"]
    out = []
    for mu in mus:
        table = P.eval_policy_set({n: pol[n] for n in names}, va, te, cfg.lam, mu=mu)
        orc = P.oracle_metrics(te, cfg.lam, mu)
        for n, v in table.items():
            out.append(dict(mu=mu, policy=n, label=v.get("label", n),
                            utility=v["utility"], quality=v["quality"], cost=v["cost"],
                            latency=v["latency"], p95=v["p95_latency"],
                            escalation=v.get("escalation_rate", 0.0),
                            regret_router=v.get("regret_router", None)))
        print(f"  mu={mu:.3f}  jepa={table['jepa_delta']['utility']:.3f} "
              f"p95={table['jepa_delta']['p95_latency']:.2f}s  "
              f"oracle_r={orc['router']['utility']:.3f}", flush=True)
    outd = dict(name="C6_latency", preset=preset, h=h, k=k, seed=seed, mus=list(mus),
                rows=out, seconds=round(time.time() - t0, 1))
    if verbose:
        print(f"[C6] {outd['seconds']}s", flush=True)
    return outd


# ---------------------------------------------------------------------------
# C7 ablations: random encoder control
# ---------------------------------------------------------------------------
def exp_ablation(preset="quick", h=1.5, k=0.9, seed=0, verbose=True) -> dict:
    t0 = time.time()
    cfg = _cfg(preset, headroom=h, detectability=k, seed=seed)
    rows = []
    for tag, rec, rnd in (("full (SSL + sufficiency)", True, False),
                          ("no sufficiency term", False, False),
                          ("random frozen encoder", True, True)):
        bb = P.build_world(P.ExpConfig(**{**cfg.__dict__,
                                         "lam_rec": cfg.lam_rec if rec else 0.0}),
                           random_encoder=rnd)
        va, te = bb["ds"]["val"], bb["ds"]["test"]
        bl = P.fit_baselines(bb["ds"]["train"], cfg.n_queries, seed)
        pol = P.build_policies(bb, bl, seed, D.LADDER, cfg.beta)
        table = P.eval_policy_set(pol, va, te, cfg.lam)
        diag = verifier_diagnostics(bb, bl, te)
        rows.append(dict(variant=tag, jepa_delta=table["jepa_delta"]["utility"],
                         jepa_verifier=table["jepa_verifier"]["utility"],
                         delta_r2=float(bb["heads"]["delta"]["val_r2"]),
                         quality_r2=float(bb["heads"]["quality"]["val_r2"]),
                         auroc=diag["escalation_auroc"]["jepa-delta"],
                         cheap=table["always-cheap"]["utility"]))
        print(f"  {tag:28s} delta={rows[-1]['jepa_delta']:.3f} "
              f"auroc={rows[-1]['auroc']:.3f} q_r2={rows[-1]['quality_r2']:.3f}", flush=True)
    out = dict(name="C7_ablation", preset=preset, h=h, k=k, seed=seed, rows=rows,
               seconds=round(time.time() - t0, 1))
    if verbose:
        print(f"[C7] {out['seconds']}s", flush=True)
    return out


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
ALL = {
    "C1": exp_headline, "C2": exp_phase, "C3": exp_labels, "C4": exp_ladder,
    "C5": exp_onboarding, "C6": exp_latency, "C7": exp_ablation,
}


def run_all(preset="quick", only=None, verbose=True) -> dict:
    keys = list(ALL) if not only else [k.upper() for k in only]
    out = {}
    for k in keys:
        if verbose:
            print(f"=== {k} ===", flush=True)
        out[k] = ALL[k](preset=preset, verbose=verbose)
    return _r(out)
