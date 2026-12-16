"""
experiments.py -- C1..C8.

C1  headline cost-quality comparison at one world setting
C2  phase diagram in (headroom, detectability)
C3  label efficiency, including the no-sufficiency ablation
C4  ladder design (which rungs to include / in what order)
C5  onboarding a held-out model with k logged queries
C6  latency-sensitive regime
C7  pretraining-objective ablation
C8  head-to-head against published cascade / router benchmarks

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
import external_baselines as XB
import routereval as RE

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
        "frugalgpt (-Qhat)": -bl["frugalgpt"].predict(ds["q"], ra),
        "automix (-P)": -bl["automix"].predict(
            ds["q"], ra, B.consistency_dispersion(ds, a)),
        "mot (-agreement)": -XB.sample_agreement(ds, a),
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

    paired_by_method = {}
    for name in P.EXTERNAL_CASCADES:
        if name not in results:
            continue
        dm, dlo, dhi = EV.paired_diff_ci(u_j, _marginal(results[name], cfg.lam),
                                         n=2000, seed=seed)
        paired_by_method[name] = dict(mean=dm, lo=dlo, hi=dhi)

    curves = {}
    for name in ("jepa_delta", "jepa_delta_noe", "jepa_verifier", "mlp_verifier",
                 "ridge_verifier", "mlp_delta", "ridge_delta", "consistency", "random",
                 "frugalgpt", "frugalgpt_mlp", "automix", "automix_nolabel", "mot",
                 "unified"):
        curves[name] = P.pareto(pol[name], va, te, cfg.lam).tolist()

    routers = P.router_utilities(bl, b["model"], te, cfg.lam, ds_val=va)
    routers.update({f"oracle-router": {**orc["router"], "label": "oracle router"}})
    om = RE.router_metrics(te["Q"][:, list(D.LADDER)], te, D.LADDER, cfg.lam, cfg.mu)
    routers["oracle-router"].update(mu=om["mu"], Vr=om["Vr"], Ep=om["Ep"],
                                    best_single=om["best_single"])
    diag = verifier_diagnostics(b, bl, te)
    P_diag = diag

    out = dict(
        name="C1_headline", setting=dict(h=h, k=k, seed=seed, lam=cfg.lam,
                                         mu=cfg.mu, n_queries=cfg.n_queries,
                                         n_test=cfg.n_test, preset=preset),
        table=table, curves=curves, routers=routers, diagnostics=P_diag,
        paired_vs=ref, paired_diff=dict(mean=diff, lo=lo, hi=hi),
        paired_by_method=paired_by_method,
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
            routers = P.router_utilities(bl, b["model"], te, cfg.lam, ds_val=va)

            base_names = ["mlp_verifier", "ridge_verifier", "mlp_delta",
                          "ridge_delta", "consistency"]
            best_name = max(base_names, key=lambda n: table[n]["utility"])
            ext_names = [n for n in P.EXTERNAL_CASCADES if n in table]
            best_ext = max(ext_names, key=lambda n: table[n]["utility"])
            classic_routers = ["ridge-router", "mlp-router", "jepa-router"]
            best_router = max(classic_routers, key=lambda n: routers[n]["utility"])
            ext_routers = [n for n in P.EXTERNAL_ROUTERS if n in routers]
            best_router_ext = (max(ext_routers, key=lambda n: routers[n]["utility"])
                               if ext_routers else None)
            cells.append(dict(
                h=h, k=k,
                jepa=table["jepa_delta"]["utility"],
                jepa_noe=table["jepa_delta_noe"]["utility"],
                jepa_verifier=table["jepa_verifier"]["utility"],
                best_baseline=table[best_name]["utility"], best_baseline_name=best_name,
                best_external=table[best_ext]["utility"], best_external_name=best_ext,
                consistency=table["consistency"]["utility"],
                cheap=table["always-cheap"]["utility"],
                frontier=table["always-frontier"]["utility"],
                oracle_cascade=orc["cascade"]["utility"],
                oracle_router=orc["router"]["utility"],
                router_best=routers[best_router]["utility"], router_best_name=best_router,
                router_best_external=(routers[best_router_ext]["utility"]
                                      if best_router_ext else None),
                router_best_external_name=best_router_ext,
                jepa_escalation=table["jepa_delta"]["escalation_rate"],
                jepa_cost=table["jepa_delta"]["cost"],
                jepa_quality=table["jepa_delta"]["quality"],
                best_quality=table[best_name]["quality"],
                best_cost=table[best_name]["cost"],
            ))
            print(f"  h={h:.1f} k={k:.2f}  jepa={cells[-1]['jepa']:.3f} "
                  f"best({best_name})={cells[-1]['best_baseline']:.3f} "
                  f"ext({best_ext})={cells[-1]['best_external']:.3f} "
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
            "mlp_verifier", "ridge_verifier", "consistency",
            "frugalgpt", "automix", "mot", "unified"]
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
        routers = P.router_utilities(bl, b["model"], te, cfg.lam, ladder=lad, ds_val=va)
        best_router = max(routers, key=lambda n: routers[n]["utility"])
        rows.append(dict(
            ladder=list(lad), costs=[float(D.COSTS[m]) for m in lad],
            jepa=table["jepa_delta"]["utility"],
            best_baseline=max(table[n]["utility"] for n in
                              ("mlp_verifier", "ridge_verifier", "mlp_delta",
                               "ridge_delta", "consistency")),
            best_external=max(table[n]["utility"] for n in P.EXTERNAL_CASCADES),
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
    names = ["jepa_delta", "jepa_verifier", "mlp_verifier", "consistency",
             "frugalgpt", "automix", "mot", "unified"]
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
# C8 published cascade / router benchmarks
# ---------------------------------------------------------------------------
def _escalation_auroc(policies, names, ds, lam, mu=0.0, ladder=LADDER) -> dict:
    a, nxt = int(ladder[0]), int(ladder[1])
    cur = np.zeros(len(ds["q"]), np.int32)
    r = ds["R"][:, a]
    y = (ds["Q"][:, nxt] - ds["Q"][:, a] > 0.05).astype(int)
    out = {}
    for name in names:
        pol = policies[name]
        if hasattr(pol, "bind"):
            pol.bind(ds)
        out[name] = EV.auroc(y, pol.escalation_score(ds["q"], r, cur, lam, mu))
    return out


def exp_benchmarks(preset="quick", seed=0, verbose=True, settings=None) -> dict:
    """Head-to-head block for the published cascade and router benchmarks."""
    t0 = time.time()
    if settings is None:
        if preset == "quick":
            hs, ks = [0.0, 1.5, 3.0], [0.4, 0.9]
        else:
            hs, ks = [0.0, 1.0, 1.5, 2.0, 3.0], [0.2, 0.4, 0.7, 0.9]
        settings = [(h, k) for h in hs for k in ks]

    cascade_names = (["jepa_delta", "jepa_delta_noe", "mlp_verifier", "ridge_verifier",
                      "mlp_delta", "ridge_delta", "consistency", "random"]
                     + P.EXTERNAL_CASCADES)
    cascade_rows, router_rows = [], []
    wlt = {name: dict(win=0, tie=0, loss=0) for name in P.EXTERNAL_CASCADES}

    for h, k in settings:
        cfg = _cfg(preset, headroom=h, detectability=k, seed=seed)
        b = P.build_world(cfg)
        va, te = b["ds"]["val"], b["ds"]["test"]
        bl = P.fit_baselines(b["ds"]["train"], cfg.n_queries, seed)
        pol = P.build_policies(b, bl, seed, D.LADDER, cfg.beta)
        orc = P.oracle_metrics(te, cfg.lam)
        table, results = P.eval_policy_set(pol, va, te, cfg.lam, oracle=orc,
                                           keep_results=True)
        u_j = _marginal(results["jepa_delta"], cfg.lam)
        aurocs = _escalation_auroc(pol, cascade_names, te, cfg.lam)

        for name in cascade_names:
            u = _marginal(results[name], cfg.lam)
            diff, lo, hi = EV.paired_diff_ci(u_j, u, n=2000, seed=seed)
            s = table[name]
            cascade_rows.append(dict(
                h=h, k=k, method=name, label=s.get("label", name),
                utility=s["utility"], quality=s["quality"], cost=s["cost"],
                escalation=s["escalation_rate"], auroc=aurocs[name],
                paired_mean=diff, paired_lo=lo, paired_hi=hi,
            ))
            if name in wlt:
                if diff > 0.005:
                    wlt[name]["win"] += 1
                elif diff < -0.005:
                    wlt[name]["loss"] += 1
                else:
                    wlt[name]["tie"] += 1

        routers = P.router_utilities(bl, b["model"], te, cfg.lam, ds_val=va)
        orc_row = {**orc["router"], "label": P.ROUTER_LABELS["oracle-router"]}
        om = RE.router_metrics(te["Q"][:, D.LADDER], te, D.LADDER, cfg.lam)
        orc_row.update(mu=om["mu"], Vr=om["Vr"], Ep=om["Ep"])
        routers["oracle-router"] = orc_row
        for name, s in routers.items():
            router_rows.append(dict(
                h=h, k=k, method=name, label=s.get("label", name),
                utility=s["utility"], quality=s["quality"], cost=s["cost"],
                mu=s.get("mu"), Vr=s.get("Vr"), Ep=s.get("Ep"),
            ))
        print(f"  C8 h={h:.1f} k={k:.2f}  jepa={table['jepa_delta']['utility']:.3f} "
              f"best-ext={max(table[n]['utility'] for n in P.EXTERNAL_CASCADES):.3f} "
              f"best-router={max(s['utility'] for n, s in routers.items() if n != 'oracle-router'):.3f}",
              flush=True)

    out = dict(name="C8_benchmarks", preset=preset,
               settings=[dict(h=h, k=k) for h, k in settings],
               cascade=cascade_rows, routers=router_rows,
               win_tie_loss=wlt, seconds=round(time.time() - t0, 1))
    if verbose:
        print(f"[C8] {out['seconds']}s  {len(settings)} settings", flush=True)
    return out


# ---------------------------------------------------------------------------
# C9 category-aware benchmark (paper-style metrics)
# ---------------------------------------------------------------------------
def exp_categories(preset="quick", seed=0, verbose=True, settings=None) -> dict:
    """C9: category-split benchmark with FrugalGPT/AutoMix-style chart metrics."""
    t0 = time.time()
    import benchmark as BM
    if settings is None:
        settings = [(1.5, 0.9)] if preset == "quick" else [(0.0, 0.4), (1.5, 0.9), (3.0, 0.4)]
    out = BM.run_category_benchmark(preset=preset, seed=seed, settings=settings,
                                    verbose=verbose)
    out["aggregate"] = BM.aggregate_categories(out)
    out["headline"] = BM.headline_metrics(out)
    out["seconds"] = round(time.time() - t0, 1)
    if verbose:
        print(f"[C9] {out['seconds']}s  {len(out['rows'])} category-method rows", flush=True)
    return out


# ---------------------------------------------------------------------------
# C10 tuned model/configuration comparison
# ---------------------------------------------------------------------------
def exp_configurations(preset="quick", h=1.5, k=0.9, seed=0, verbose=True) -> dict:
    """C10: small explicit hyper-parameter/config grid per method.

    Each configuration is selected on VAL utility (never TEST), then evaluated
    once on TEST. The JEPA representation is compared against the *best-tuned*
    version of the raw-feature baselines, not just their defaults.
    """
    t0 = time.time()
    cfg = _cfg(preset, headroom=h, detectability=k, seed=seed)
    b = P.build_world(cfg)
    tr, va, te = b["ds"]["train"], b["ds"]["val"], b["ds"]["test"]
    bl = P.fit_baselines(tr, cfg.n_queries, seed)
    K = len(D.LADDER)
    qrows = T.build_quality_rows(tr["q"], tr["R"], tr["Q"], D.LADDER)

    configs = {
        "JEPA delta + energy": [("beta=0.00", False, 0.00), ("beta=0.02", True, 0.02),
                                ("beta=0.05", True, 0.05), ("beta=0.10", True, 0.10)],
        "ridge verifier": [("alpha=0.3", 0.3), ("alpha=1.0", 1.0), ("alpha=3.0", 3.0)],
        "MLP verifier": [("hid=64", 64), ("hid=128", 128), ("hid=256", 256)],
        "FrugalGPT": [("ridge-alpha=0.3", "ridge", 0.3), ("ridge-alpha=1.0", "ridge", 1.0),
                      ("ridge-alpha=3.0", "ridge", 3.0),
                      ("mlp-hid=128", "mlp", None), ("mlp-hid=256", "mlp", 256)],
        "AutoMix": [("meta-hid=64", "meta", 64), ("meta-hid=128", "meta", 128),
                    ("meta-hid=256", "meta", 256), ("dispersion-only", "label_free")],
        "MoE-style routing": [("cluster-k=3", 3), ("cluster-k=5", 5)],
    }
    rows = []
    for method, grid in configs.items():
        for label, *args in grid:
            if method.startswith("JEPA"):
                use_energy, beta = args
                pol = C.ScoredPolicy(
                    P.jepa_delta_score(b["model"], D.LADDER, use_energy, beta),
                    "jepa-config")
            elif method == "ridge verifier":
                mdl = B.RidgeVerifier(alpha=args[0]).fit(qrows["q"], qrows["r"], qrows["y"])
                pol = C.ScoredPolicy(P.raw_verifier_score(mdl), "ridge-config")
            elif method == "MLP verifier":
                hid = int(args[0])
                mdl = B.MLPVerifier(D.D_Q, D.D_R, hid=hid, seed=seed).fit(
                    qrows["q"], qrows["r"], qrows["y"], steps=700)
                pol = C.ScoredPolicy(P.raw_verifier_score(mdl), "mlp-config")
            elif method == "FrugalGPT":
                kind, alpha = args
                if kind == "mlp":
                    hid = int(alpha or 128)
                    mdl = XB.FrugalGPT("mlp", D.D_Q, D.D_R, hid=hid, seed=seed).fit(
                        qrows["q"], qrows["r"], qrows["y"], steps=700)
                else:
                    mdl = XB.FrugalGPT("ridge", D.D_Q, D.D_R, alpha=float(alpha)).fit(
                        qrows["q"], qrows["r"], qrows["y"])
                pol = C.ScoredPolicy(XB.frugalgpt_score(mdl), "frugal-config")
            elif method == "AutoMix":
                if args[0] == "meta":
                    hid = int(args[1])
                    mdl = XB.AutoMix(D.D_Q, D.D_R, hid=hid, seed=seed).fit(
                        tr, D.LADDER, steps=700, seed=seed)
                    pol = XB.AutoMixPolicy(mdl, D.LADDER)
                else:
                    pol = XB.AutoMixPolicy(None, D.LADDER, label_free=True)
            else:  # cluster router treated as a depth-1 configuration probe
                mdl = RE.ClusterRouter(n_clusters=int(args[0]), seed=seed).fit(
                    tr["q"], tr["Q"][:, D.LADDER])
                qh = mdl.predict(te["q"])
                met = RE.router_metrics(qh, te, D.LADDER, cfg.lam)
                rows.append(dict(method=method, config=label, selected_on="n/a (router)",
                                 test_utility=_f(met["utility"]), test_quality=_f(met["quality"]),
                                 test_cost=_f(met["cost"]), val_utility=None,
                                 is_best=False, note="depth-1 router; reported separately"))
                continue

            bias, vs = P.tune(pol, va, cfg.lam, cfg.mu, D.LADDER)
            res, _, _ = P.tuned_result(pol, va, te, cfg.lam, cfg.mu, D.LADDER)
            s = C.summarize(res, te, D.LADDER, cfg.lam, cfg.mu)
            rows.append(dict(method=method, config=label, selected_on=f"val bias={bias:.4g}",
                             val_utility=_f(vs["utility"]), test_utility=_f(s["utility"]),
                             test_quality=_f(s["quality"]), test_cost=_f(s["cost"]),
                             test_latency=_f(s["latency"]),
                             escalation=_f(s["escalation_rate"]), is_best=False, note=""))

        best = max((r for r in rows if r["method"] == method and r["val_utility"] is not None),
                   key=lambda r: r["val_utility"], default=None)
        if best is not None:
            best["is_best"] = True

    out = dict(name="C10_configs", preset=preset, h=h, k=k, seed=seed, rows=rows,
               seconds=round(time.time() - t0, 1))
    if verbose:
        print(f"[C10] {out['seconds']}s  best-by-val: "
              + ", ".join(f"{m}={next(r['config'] for r in rows if r['method']==m and r['is_best'])}"
                          for m in configs if any(r["method"] == m and r["is_best"] for r in rows)),
              flush=True)
    return out


def _f(x):
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
ALL = {
    "C1": exp_headline, "C2": exp_phase, "C3": exp_labels, "C4": exp_ladder,
    "C5": exp_onboarding, "C6": exp_latency, "C7": exp_ablation,
    "C8": exp_benchmarks, "C9": exp_categories, "C10": exp_configurations,
}


def run_all(preset="quick", only=None, verbose=True) -> dict:
    keys = list(ALL) if not only else [k.upper() for k in only]
    out = {}
    for k in keys:
        if verbose:
            print(f"=== {k} ===", flush=True)
        out[k] = ALL[k](preset=preset, verbose=verbose)
    return _r(out)
