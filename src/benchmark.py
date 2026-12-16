"""benchmark.py -- paper-style, category-aware benchmark layer.

This module turns the synthetic cascade world into the same *shape* of evaluation
used by FrugalGPT (cost to reach a quality target, quality under a budget,
cost-quality frontier) and AutoMix (average cost/quality and self-verification
ablation), while keeping the repository's fairness protocol:

  * all methods see the same labelled queries;
  * all learned heads use the same 80/20 early-stopping protocol;
  * a method's operating point is tuned on validation, then evaluated once on
    test;
  * categories are stratified and reported separately (macro-average + pooled);
  * oracles are reported only as upper bounds.

The JSON produced here has no numpy objects, so it can be embedded directly in
results/*.json and rendered in the README and notebooks.
"""
from __future__ import annotations

import time
import numpy as np

import data as D
import cascade as C
import evaluate as EV
import pipeline as P


TASK_ORDER = list(D.TASKS)
CASCADE_METHODS = [
    "jepa_delta", "jepa_delta_noe", "jepa_verifier",
    "ridge_verifier", "mlp_verifier", "ridge_delta", "mlp_delta",
    "frugalgpt", "frugalgpt_mlp", "automix", "automix_nolabel",
    "mot", "unified", "consistency", "random",
]
PUBLISHED = ["frugalgpt", "frugalgpt_mlp", "automix", "automix_nolabel",
             "mot", "unified"]
REFERENCE = ["always-cheap", "always-frontier", "oracle-cascade", "oracle-router"]

# Operating points used for budgeted metrics. Costs are per-query and include
# every rung traversed (the cheap rung alone costs 1; the full ladder costs 29).
BUDGETS = [2.0, 4.0, 6.0, 8.0]
TARGET_QUALITY = [0.80, 0.85, 0.90]


def _f(x):
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if np.isfinite(x) else None
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, dict):
        return {k: _f(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_f(v) for v in x]
    return x


def _curve_summary(curve) -> dict:
    """FrugalGPT/AutoMix-style cost-quality chart metrics from a VAL curve."""
    arr = np.asarray(curve, float)
    if arr.size == 0:
        return dict(pareto_auc=None, quality_at_budget={}, cost_to_match={})
    costs = arr[:, 0]
    lo, hi = float(costs.min()), float(costs.max())
    return dict(
        pareto_auc=EV.pareto_auc(arr, lo, hi),
        cost_span=[lo, hi],
        quality_at_budget={str(b): EV.quality_at_cost(arr, b) for b in BUDGETS
                           if lo <= b <= hi},
        cost_to_match={str(t): EV.cost_at_quality(arr, t) for t in TARGET_QUALITY},
    )


def _category_bundle(bundle: dict, split: str, task_id: int) -> dict:
    """Bundle with all split arrays restricted to one task category."""
    ds = D.slice_by_task(bundle["ds"][split], task_id)
    out = {**bundle, "ds": dict(bundle["ds"])}
    out["ds"][split] = ds
    return out


def _paired(j, b, seed: int) -> dict:
    mean, lo, hi = EV.paired_diff_ci(j, b, n=2000, seed=seed)
    return dict(mean=_f(mean), lo=_f(lo), hi=_f(hi))


def run_category_benchmark(preset: str = "quick", seed: int = 0,
                           settings=None, verbose: bool = True) -> dict:
    """Main category benchmark. Reuses one trained world per setting, then slices
    val/test by task and tunes each method *within that category* before testing.

    Training the JEPA backbone and all baselines once per setting (rather than
    once per category) keeps the run tractable while still making the decision
    rule, operating point and reported metrics category-specific.
    """
    t0 = time.time()
    if settings is None:
        settings = [(1.5, 0.9)]
    rows, configs = [], []
    per_setting = []

    for h, k in settings:
        # experiments._cfg is the canonical preset->ExpConfig converter.
        import experiments as X
        cfg = X._cfg(preset, headroom=h, detectability=k, seed=seed)
        b = P.build_world(cfg)
        bl = P.fit_baselines(b["ds"]["train"], cfg.n_queries, seed)
        base = P.build_policies(b, bl, seed, D.LADDER, cfg.beta)
        orc_full = P.oracle_metrics(b["ds"]["test"], cfg.lam)
        counts = D.category_counts(b["ds"])

        setting_rows = []
        for task_id, task in enumerate(TASK_ORDER):
            va = D.slice_by_task(b["ds"]["val"], task_id)
            te = D.slice_by_task(b["ds"]["test"], task_id)
            orc = P.oracle_metrics(te, cfg.lam)
            pol = dict(base)

            table, results = P.eval_policy_set(
                pol, va, te, cfg.lam, oracle=orc, keep_results=True)
            curves = {}
            for name, policy in pol.items():
                _, _, curve = P.tune(policy, va, cfg.lam, cfg.mu, D.LADDER,
                                     return_curve=True)
                curves[name] = curve

            # AutoMix-style slope metric for each policy at this category.
            cheap_q = table["always-cheap"]["quality"]
            cheap_c = table["always-cheap"]["cost"]
            llm_q = table["always-frontier"]["quality"]
            llm_c = table["always-frontier"]["cost"]
            base_ibc = ((llm_q - cheap_q) / (llm_c - cheap_c)
                        if llm_c > cheap_c else float("nan"))
            ibc_by_method = {}
            for name, curve in curves.items():
                ibc = EV.incremental_benefit_per_cost(
                    curve, cheap_q, cheap_c, llm_q, llm_c)
                ibc_by_method[name] = dict(
                    ibc=_f(ibc), delta_ibc=_f(EV.delta_ibc(ibc, base_ibc)))

            u_j = results["jepa_delta"].quality - cfg.lam * results["jepa_delta"].cost
            paired = {}
            for name in CASCADE_METHODS:
                if name not in results:
                    continue
                bq = results[name].quality - cfg.lam * results[name].cost
                paired[name] = (dict(mean=0.0, lo=0.0, hi=0.0) if name == "jepa_delta"
                                else _paired(u_j, bq, seed + task_id))
                s = table[name]
                cs = _curve_summary(curves.get(name, []))
                rows.append(dict(
                    h=h, k=k, category=D.TASK_LABELS[task], category_id=task,
                    method=name, label=s.get("label", name),
                    n_test=int(len(te["q"])), n_val=int(len(va["q"])),
                    utility=_f(s["utility"]), quality=_f(s["quality"]),
                    cost=_f(s["cost"]), latency=_f(s["latency"]),
                    escalation=_f(s["escalation_rate"]),
                    p95_latency=_f(s["p95_latency"]),
                    regret_router=_f(s["regret_router"]),
                    regret_cascade=_f(s["regret_cascade"]),
                    pareto_auc=_f(cs["pareto_auc"]),
                    quality_at_budget=_f(cs["quality_at_budget"]),
                    cost_to_match=_f(cs["cost_to_match"]),
                    ibc=ibc_by_method.get(name, {}).get("ibc"),
                    delta_ibc=ibc_by_method.get(name, {}).get("delta_ibc"),
                    paired_vs_jepa=paired[name],
                ))
            # reference rows (no tuning, but category-specific)
            for name in REFERENCE:
                if name not in table:
                    continue
                s = table[name]
                rows.append(dict(
                    h=h, k=k, category=D.TASK_LABELS[task], category_id=task,
                    method=name, label=s.get("label", name),
                    n_test=int(len(te["q"])), n_val=int(len(va["q"])),
                    utility=_f(s["utility"]), quality=_f(s["quality"]),
                    cost=_f(s["cost"]), latency=_f(s["latency"]),
                    escalation=_f(s["escalation_rate"]),
                    p95_latency=_f(s["p95_latency"]),
                    regret_router=_f(s["regret_router"]),
                    regret_cascade=_f(s["regret_cascade"]),
                    pareto_auc=None, paired_vs_jepa=None,
                ))

            best_external = max(
                (name for name in PUBLISHED if name in table),
                key=lambda n: table[n]["utility"])
            setting_rows.append(dict(
                h=h, k=k, category=D.TASK_LABELS[task],
                jepa=_f(table["jepa_delta"]["utility"]),
                best_external=_f(table[best_external]["utility"]),
                best_external_name=best_external,
                cheap=_f(table["always-cheap"]["utility"]),
                oracle_cascade=_f(table["oracle-cascade"]["utility"]),
                oracle_router=_f(table["oracle-router"]["utility"]),
                ibc=ibc_by_method,
                n_test=int(len(te["q"])),
            ))
            if verbose:
                print(f"  category {D.TASK_LABELS[task]:13s} "
                      f"JEPA={table['jepa_delta']['utility']:.3f} "
                      f"best-ext({best_external})={table[best_external]['utility']:.3f} "
                      f"cheap={table['always-cheap']['utility']:.3f}", flush=True)

        configs.append(dict(
            h=h, k=k, preset=preset, seed=seed, pipeline=D.description(),
            counts=_f(counts),
            base_config=dict(
                n_queries=cfg.n_queries, stage1_epochs=cfg.stage1_epochs,
                lam=cfg.lam, mu=cfg.mu, beta=cfg.beta,
                d_lat=cfg.d_lat, d_emb=cfg.d_emb, hid=cfg.hid),
            tuned_configs=dict(
                jepa="val-tuned bias; beta fixed at 0.02",
                published="val-tuned bias; method-specific mechanism unchanged"),
        ))
        per_setting.append(setting_rows)

    out = dict(
        name="C9_categories", preset=preset, settings=[dict(h=h, k=k) for h, k in settings],
        rows=rows, per_setting=per_setting, configs=configs,
        seconds=round(time.time() - t0, 1))
    return _f(out)


def aggregate_categories(bench: dict) -> dict:
    """Macro-average over categories and pooled head-to-head counts."""
    out = []
    for setting in bench["settings"]:
        h, k = setting["h"], setting["k"]
        sub = [r for r in bench["rows"] if r["h"] == h and r["k"] == k]
        methods = sorted({r["method"] for r in sub if r["method"] not in REFERENCE})
        for method in methods:
            rows = [r for r in sub if r["method"] == method and r["paired_vs_jepa"] is not None]
            if not rows:
                continue
            j = [r["utility"] for r in rows]
            b = [r["utility"] for r in rows]
            ds = [r["paired_vs_jepa"]["mean"] for r in rows]
            wins = sum(1 for d in ds if d > 0.005)
            ties = sum(1 for d in ds if abs(d) <= 0.005)
            losses = sum(1 for d in ds if d < -0.005)
            out.append(dict(
                h=h, k=k, method=method,
                macro_utility=_f(np.mean(j)),
                macro_quality=_f(np.mean([r["quality"] for r in rows])),
                macro_cost=_f(np.mean([r["cost"] for r in rows])),
                macro_auc=_f(np.mean([r["pareto_auc"] for r in rows
                                      if r["pareto_auc"] is not None])),
                wins=wins, ties=ties, losses=losses,
            ))
    return out


def headline_metrics(bench: dict) -> dict:
    """Paper-style headline table (FrugalGPT cost@target/quality@budget + AutoMix AUC)."""
    out = []
    for setting in bench["settings"]:
        h, k = setting["h"], setting["k"]
        sub = [r for r in bench["rows"] if r["h"] == h and r["k"] == k]
        methods = sorted({r["method"] for r in sub if r["method"] not in REFERENCE})
        for method in methods:
            rows = [r for r in sub if r["method"] == method]
            # Recompute chart metrics from category curves at the headline setting.
            # `rows` carries pareto_auc only; cost@target is recomputed in the
            # detailed category table where the full curve is available.
            out.append(dict(
                h=h, k=k, method=method,
                macro_utility=_f(np.mean([r["utility"] for r in rows])),
                macro_quality=_f(np.mean([r["quality"] for r in rows])),
                macro_cost=_f(np.mean([r["cost"] for r in rows])),
                macro_latency=_f(np.mean([r["latency"] for r in rows])),
                pareto_auc=_f(np.mean([r["pareto_auc"] for r in rows
                                       if r["pareto_auc"] is not None])),
                n_categories=len(rows),
            ))
    return out
