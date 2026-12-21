"""AIQ: area under the cost-normalised cost-accuracy Pareto frontier."""
from __future__ import annotations

import numpy as np


def pareto_frontier(cost, accuracy):
    c, a = np.asarray(cost, float), np.asarray(accuracy, float)
    order = np.argsort(c, kind="mergesort")
    c, a = c[order], a[order]
    fc, fa, best = [], [], -np.inf
    for ci, ai in zip(c, a):
        if ai > best + 1e-12:
            fc.append(ci)
            fa.append(ai)
            best = ai
    return np.asarray(fc), np.asarray(fa)


def aiq(frontier_cost, frontier_acc, cost_hi, grid_n=201):
    fc, fa = np.asarray(frontier_cost, float), np.asarray(frontier_acc, float)
    if cost_hi <= 0:
        raise ValueError("cost_hi must be positive")
    grid = np.linspace(0.0, 1.0, grid_n)
    fa_on_grid = np.interp(grid * cost_hi, fc, fa)
    return float(np.trapezoid(fa_on_grid, grid) / (grid[-1] - grid[0]))


def method_summary(cost, accuracy, cost_hi):
    fc, fa = pareto_frontier(cost, accuracy)
    return dict(
        aiq=aiq(fc, fa, cost_hi),
        frontier_cost=fc,
        frontier_acc=fa,
        n_frontier=len(fc),
    )
