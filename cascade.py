"""
cascade.py -- offline cascade simulator, policies, and oracles.

A policy answers one question at every rung:

    "given the answer I already have, is it worth paying for the next rung?"

Everything is vectorised over queries, and every policy is evaluated on the full
batch at each stage (constant shapes -> no JAX recompilation churn).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from data import COSTS, LATENCIES, LADDER, LAM0


# ---------------------------------------------------------------------------
# policy interface
# ---------------------------------------------------------------------------
class Policy:
    name = "policy"

    def reset(self):
        pass

    def escalation_score(self, q, r, cur, lam, mu):
        """Continuous score; > 0 means 'escalate'. Used for rollout and AUROC."""
        raise NotImplementedError

    def should_continue(self, q, r, cur, lam, mu):
        return self.escalation_score(q, r, cur, lam, mu) > 0


class ScoredPolicy(Policy):
    """Any continuous escalation score plus an additive operating-point bias.

    Adding the bias is how every learned policy gets its threshold tuned on
    validation data -- the same protocol for JEPA, verifiers, and delta baselines.
    """

    def __init__(self, score_fn, name="scored", bias=0.0, ladder=LADDER):
        self.score_fn, self.name, self.bias = score_fn, name, bias
        self.ladder = list(ladder)

    def with_bias(self, b):
        return ScoredPolicy(self.score_fn, self.name, b, self.ladder)

    def escalation_score(self, q, r, cur, lam, mu):
        return self.score_fn(q, r, cur, lam, mu) + self.bias


class AlwaysStop(Policy):
    name = "stop"

    def escalation_score(self, q, r, cur, lam, mu):
        return np.full(len(q), -1e9)


class RandomEscalate(Policy):
    def __init__(self, p=0.3, seed=0):
        self.p, self.seed, self.name = p, seed, f"random(p={p})"

    def reset(self):
        self.rng = np.random.default_rng(self.seed)

    def escalation_score(self, q, r, cur, lam, mu):
        if not hasattr(self, "rng"):
            self.reset()
        return self.p - self.rng.random(len(q))


class RandomPolicy(Policy):
    """Random escalation with a tunable rate, in the same bias interface as the
    learned policies (so it gets the same matched-escalation-rate treatment)."""

    def __init__(self, seed=0, bias=0.0):
        self.seed, self.bias, self.name = seed, bias, "random"

    def __str__(self):
        return self.name

    def reset(self):
        self.rng = np.random.default_rng(self.seed)

    def with_bias(self, b):
        return RandomPolicy(self.seed, b)

    def escalation_score(self, q, r, cur, lam, mu):
        if not hasattr(self, "rng"):
            self.reset()
        return self.bias - self.rng.random(len(q))


class ScoreThreshold(Policy):
    """Escalate when a raw score exceeds a threshold."""

    def __init__(self, fn, theta=0.0, name="score"):
        self.fn, self.theta, self.name = fn, theta, name

    def escalation_score(self, q, r, cur, lam, mu):
        return self.fn(q, r, cur) - self.theta


class DeltaPolicy(Policy):
    """Cost-aware stopping: escalate iff predicted gain > lam * delta_cost (+ risk)."""

    def __init__(self, fn, ladder=LADDER, beta=0.0, margin=0.0, energy_fn=None,
                 name="delta"):
        self.fn, self.ladder = fn, list(ladder)
        self.beta, self.margin, self.energy_fn, self.name = beta, margin, energy_fn, name

    def escalation_score(self, q, r, cur, lam, mu):
        nxt = np.array(self.ladder)[np.minimum(cur + 1, len(self.ladder) - 1)]
        dc = COSTS[nxt] - COSTS[np.array(self.ladder)[cur]]
        s = self.fn(q, r, cur, nxt) - lam * dc - self.margin
        if self.energy_fn is not None and self.beta:
            s = s - self.beta * self.energy_fn(q, r, cur, nxt)
        return s


# ---------------------------------------------------------------------------
# oracles
# ---------------------------------------------------------------------------
def prefix_utilities(Q, ladder=LADDER, lam=LAM0, mu=0.0):
    c, l = COSTS[list(ladder)], LATENCIES[list(ladder)]
    pc, pl = np.cumsum(c), np.cumsum(l)
    return Q[:, list(ladder)] - lam * pc[None] - mu * pl[None]


def oracle_router_utility(Q, ladder=LADDER, lam=LAM0, mu=0.0):
    c, l = COSTS[list(ladder)], LATENCIES[list(ladder)]
    U = Q[:, list(ladder)] - lam * c[None] - mu * l[None]
    return U.max(1)


def oracle_cascade_utility(Q, ladder=LADDER, lam=LAM0, mu=0.0):
    return prefix_utilities(Q, ladder, lam, mu).max(1)


class OracleCascade(Policy):
    """Knows every model's true quality; chooses the best prefix (upper bound)."""

    name = "oracle-cascade"

    def __init__(self, Q, ladder=LADDER):
        self.Q, self.ladder = Q, list(ladder)

    def escalation_score(self, q, r, cur, lam, mu):
        U = prefix_utilities(self.Q, self.ladder, lam, mu)     # (N, K)
        N, K = U.shape
        best = np.full(N, -np.inf)
        for j in range(K):
            best = np.where(j > cur, np.maximum(best, U[:, j]), best)
        cur_u = U[np.arange(N), cur]
        return best - cur_u


class OracleRouter(Policy):
    """Depth-1 oracle: pick the single best model. (Not a cascade.)"""

    name = "oracle-router"

    def __init__(self, Q, ladder=LADDER):
        self.Q, self.ladder = Q, list(ladder)

    def escalation_score(self, q, r, cur, lam, mu):
        return np.full(len(q), -1e9)

    def best_choice(self, lam, mu):
        c, l = COSTS[list(self.ladder)], LATENCIES[list(self.ladder)]
        U = self.Q[:, list(self.ladder)] - lam * c[None] - mu * l[None]
        return np.array(self.ladder)[U.argmax(1)], U.max(1)


# ---------------------------------------------------------------------------
# rollout
# ---------------------------------------------------------------------------
@dataclass
class CascadeResult:
    quality: np.ndarray
    cost: np.ndarray
    latency: np.ndarray
    stages: np.ndarray
    choice: np.ndarray
    first_quality: np.ndarray
    first_cost: np.ndarray
    escalated: np.ndarray

    def summary(self):
        return dict(
            quality=float(self.quality.mean()),
            cost=float(self.cost.mean()),
            latency=float(self.latency.mean()),
            stages=float(self.stages.mean()),
            escalation_rate=float(self.escalated.mean()),
            p95_latency=float(np.percentile(self.latency, 95)),
        )


def run_cascade(policy, data, ladder=LADDER, lam=LAM0, mu=0.0, entry=None, lat=None):
    q, Q, R = data["q"], data["Q"], data["R"]
    N = len(q)
    K = len(ladder)
    lad = np.asarray(ladder)
    lat = data["lat"] if (lat is None and "lat" in data) else (lat if lat is not None else None)

    cur = np.zeros(N, dtype=np.int32) if entry is None else np.asarray(entry, np.int32).copy()
    policy.reset()

    idx = np.arange(N)
    choice = lad[cur]
    r = R[idx, choice]
    cost = COSTS[choice].astype(np.float32)
    latency = (lat[idx, choice] if lat is not None else LATENCIES[choice]).astype(np.float32)
    first_q, first_cost = Q[idx, choice].copy(), cost.copy()

    active = np.ones(N, bool)
    stages = np.ones(N, np.int32)

    # A policy may expose an absolute next-rung function (used by the unified
    # cascade-routing baseline, which can skip rungs).  Everything else keeps the
    # original one-rung-at-a-time behaviour.
    target_fn = getattr(policy, "target_fn", None)

    while active.any():
        if target_fn is not None:
            tgt = np.asarray(target_fn(q, r, cur, lam, mu), dtype=np.int32)
            tgt = np.clip(tgt, cur, K - 1)
            cont = active & (tgt > cur)
        else:
            cont = active & (cur < K - 1) & policy.should_continue(q, r, cur, lam, mu)
            tgt = np.minimum(cur + 1, K - 1)
        if not cont.any():
            break
        cur[cont] = tgt[cont]
        choice[cont] = lad[cur[cont]]
        ci = choice[cont]
        r[cont] = R[cont, ci]
        cost[cont] += COSTS[ci]
        latency[cont] += (lat[cont, ci] if lat is not None else LATENCIES[ci])
        stages[cont] += 1
        active = cont

    quality = Q[idx, choice].astype(np.float32)
    return CascadeResult(
        quality=quality, cost=cost.astype(np.float32), latency=latency.astype(np.float32),
        stages=stages, choice=choice, first_quality=first_q, first_cost=first_cost,
        escalated=stages > 1,
    )


def run_router(Qhat, data, ladder=LADDER, lam=LAM0, mu=0.0):
    """Depth-1 routing: choose ONE model from predicted qualities, pay one call.

    This is the honest competitor to a cascade: it has the same information at
    t=0 (the query) but cannot look at any answer before deciding.

    `Qhat` must have one column per rung, in the same order as `ladder`.
    """
    lad = np.asarray(ladder)
    c, l = COSTS[lad], LATENCIES[lad]
    U = np.asarray(Qhat) - lam * c[None] - mu * l[None]
    j = U.argmax(1)
    choice = lad[j]
    idx = np.arange(len(choice))
    quality = data["Q"][idx, choice].astype(np.float32)
    cost = COSTS[choice].astype(np.float32)
    latency = (data["lat"][idx, choice] if "lat" in data else LATENCIES[choice]).astype(np.float32)
    return CascadeResult(
        quality=quality, cost=cost, latency=latency, stages=np.ones(len(choice), np.int32),
        choice=choice, first_quality=quality.copy(), first_cost=cost.copy(),
        escalated=np.zeros(len(choice), bool),
    )


def router_curve(Qhat, data, lambdas, ladder=LADDER, mu=0.0):
    return np.asarray([(float(run_router(Qhat, data, ladder, lam, mu).cost.mean()),
                        float(run_router(Qhat, data, ladder, lam, mu).quality.mean()))
                       for lam in lambdas])


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def summarize(res: CascadeResult, data, ladder=LADDER, lam=LAM0, mu=0.0):
    Q = data["Q"]
    s = res.summary()
    # futility: paid for an escalation that did not improve the answer
    esc = res.escalated
    s["futility_rate"] = float((res.quality[esc] <= res.first_quality[esc] + 0.01).mean()) if esc.any() else 0.0
    # missed escalation: stopped, but a later rung would have been much better
    U = Q[:, list(ladder)]
    # A policy may skip rungs (unified routing), and some ladders are not sorted
    # (onboarding inserts a new model in the middle), so map the chosen model id
    # to its position in the ladder instead of assuming `stages - 1` is the rung.
    pos = {int(m): i for i, m in enumerate(ladder)}
    rung_idx = np.asarray([pos[int(c)] for c in res.choice])
    best_ahead = np.full(len(Q), -np.inf)
    for j in range(len(ladder)):
        best_ahead = np.where(j > rung_idx, np.maximum(best_ahead, U[:, j]), best_ahead)
    stopped = ~esc
    s["missed_rate"] = float((res.quality[stopped] < best_ahead[stopped] - 0.10).mean()) if stopped.any() else 0.0
    s["utility"] = float((res.quality - lam * res.cost - mu * res.latency).mean())
    s["regret_router"] = float((oracle_router_utility(Q, ladder, lam, mu).mean() - s["utility"]))
    s["regret_cascade"] = float((oracle_cascade_utility(Q, ladder, lam, mu).mean() - s["utility"]))
    return s
