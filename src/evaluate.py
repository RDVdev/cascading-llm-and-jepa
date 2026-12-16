"""evaluate.py -- verifier diagnostics, Pareto utilities, bootstrap CIs."""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# cost / quality curves
# ---------------------------------------------------------------------------
def _envelope(curve):
    c = np.asarray(curve, float)[:, 0]
    q = np.asarray(curve, float)[:, 1]
    order = np.argsort(c)
    c, q = c[order], q[order]
    uc, inv = np.unique(c, return_inverse=True)
    uq = np.full(len(uc), -np.inf)
    np.maximum.at(uq, inv, q)
    return uc, np.maximum.accumulate(uq)


def quality_at_cost(curve, budget: float) -> float:
    """Best quality reachable with average cost <= budget (upper envelope)."""
    uc, uq = _envelope(curve)
    return float(np.interp(budget, uc, uq))


def cost_at_quality(curve, target: float) -> float:
    """Cheapest average cost at which quality >= target (inf if unreachable)."""
    uc, uq = _envelope(curve)
    ok = np.where(uq >= target)[0]
    return float(uc[ok[0]]) if len(ok) else float("inf")


def matched_gain(curve, ref, budget: float) -> float:
    return quality_at_cost(curve, budget) - quality_at_cost(ref, budget)


def incremental_benefit_per_cost(curve, cheap_quality: float, cheap_cost: float,
                                 strong_quality: float, strong_cost: float) -> float:
    """AutoMix's IBC: (P_M - P_SLM) / (C_M - C_SLM)."""
    c = cost_at_quality(curve, strong_quality)
    q = quality_at_cost(curve, strong_cost)
    den = strong_cost - cheap_cost
    return float((q - cheap_quality) / den) if den > 0 else float("nan")


def delta_ibc(ibc: float, baseline_ibc: float) -> float:
    """AutoMix's Δ_IBC (%) lift over the baseline small->large slope."""
    if not np.isfinite(ibc) or not np.isfinite(baseline_ibc) or abs(baseline_ibc) < 1e-12:
        return float("nan")
    return float(100.0 * (ibc - baseline_ibc) / baseline_ibc)


def cost_to_match(curve, target_quality: float) -> float:
    """FrugalGPT-style headline: cheapest cost needed to reach a quality target."""
    return cost_at_quality(curve, target_quality)


def quality_at_budget(curve, budget: float) -> float:
    """FrugalGPT-style headline: best quality obtainable under a cost budget."""
    return quality_at_cost(curve, budget)


def pareto_auc(curve, c_lo: float | None = None, c_hi: float | None = None,
               n: int = 101) -> float:
    """Area under the cost-quality frontier, normalised by the cost span.

    This is the chart-area summary used in the AutoMix/FrugalGPT style cost-quality
    plots: higher means more quality for the same money. `curve` has rows
    (cost, quality[, bias]) and is assumed to be VAL-selected.
    """
    uc, uq = _envelope(curve)
    lo = float(uc.min()) if c_lo is None else float(c_lo)
    hi = float(uc.max()) if c_hi is None else float(c_hi)
    if hi <= lo:
        return float("nan")
    grid = np.linspace(lo, hi, n)
    q = np.interp(grid, uc, uq)
    return float(np.trapezoid(q, grid) / (hi - lo))


def area_under_curve(curve, q_lo=0.0, q_hi=1.0, n=101) -> float:
    """Normalised area under the cost-quality envelope (higher is better)."""
    uc, uq = _envelope(curve)
    grid = np.linspace(uc.min(), uc.max(), n)
    q = np.interp(grid, uc, uq)
    return float(np.trapezoid(q, grid) / max(grid[-1] - grid[0], 1e-9))


# ---------------------------------------------------------------------------
# verifier diagnostics
# ---------------------------------------------------------------------------
def auroc(y, score) -> float:
    """Rank-based AUROC (no sklearn dependency), NaN if only one class."""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, float)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt))
    np.add.at(sums, inv, ranks)
    ranks = (sums / cnt)[inv]
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def ece(y, p, bins=10) -> float:
    """Expected calibration error for probabilities p against targets y."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum() == 0:
            continue
        total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def coverage(y, lo, hi) -> float:
    y = np.asarray(y)
    return float(((y >= lo) & (y <= hi)).mean())


# ---------------------------------------------------------------------------
# uncertainty
# ---------------------------------------------------------------------------
def bootstrap_ci(x, stat=np.mean, n=1000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))


def paired_diff_ci(a, b, n=1000, alpha=0.05, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    lo, hi = bootstrap_ci(d, n=n, alpha=alpha, seed=seed)
    return float(d.mean()), lo, hi
