"""
data.py -- a synthetic "LLM cascade world" with explicit headroom and detectability.

Why a new world?
----------------
The routing prototype generated responses as a deterministic function of the judge
score, which makes any verifier trivially perfect.  Cascading lives or dies on the
*verifier*, so we need two knobs that the old world did not have:

    headroom (h)        how much of a query's quality is driven by a hidden,
                        per-(query, model) component that a router cannot see
                        from the query alone.  h=0 -> routing is enough.

    detectability (k)   how much of that hidden component leaks into the response
                        embedding.  k=0 -> the cascade cannot know when to
                        escalate;  k=1 -> the failure is obvious in the answer.

The 2-D grid (h, k) is the phase diagram: where is cascading worth doing at all,
and where does a world model beat a supervised verifier?

World structure
---------------
  * 5 task types, 5 LLMs (4-rung ladder + 1 held-out specialist).
  * per query: task t, visible difficulty d, hidden idio vector u (8-d),
    shared failure factor g.
  * quality:
        logit_shared = 7 * (CAP[m, t] - d) + 1
        logit_idio   = h * 1.2 * (rho*g + sqrt(1-rho^2) * u . w_m)
        logit        = logit_shared + logit_idio  [- overthink on the frontier model]
        Q            = clip(sigmoid(logit) + noise, 0, 1)
  * response embedding:
        R[m] = task_style + model_style
             + base * (Q_shared - 0.5) * q_dir          # quality signal
             + k * idio * (Q_idio - 0.5) * q_dir_idio   # hidden failure evidence
             + noise
  * per-model samples: independent draws whose noise scale grows as quality drops,
    which gives a self-consistency baseline something real to measure.

The response is *upstream* of the judge score in the sense that R carries evidence
about the hidden component; the query q does not.  That is what makes a sequential
cascade potentially better than a one-shot router.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np

# ---------------------------------------------------------------------------
# world constants
# ---------------------------------------------------------------------------
TASKS = ["factual_qa", "summarization", "code", "math", "creative"]
TASK_LABELS = {
    "factual_qa": "Factual QA",
    "summarization": "Summarization",
    "code": "Coding",
    "math": "Maths",
    "creative": "Creative",
}

MODEL_NAMES = [
    "small-8B",         # 0  cheap rung
    "mid-70B",          # 1
    "large-70B",        # 2
    "frontier-XL",      # 3  expensive rung
    "code-specialist",  # 4  held out for onboarding
]

# Relative $/call and seconds/call (synthetic but explicit). Reported with every benchmark.
COSTS = np.array([1.0, 4.0, 8.0, 16.0, 6.0], dtype=np.float32)      # relative $ per call
LATENCIES = np.array([0.35, 0.80, 1.40, 2.60, 1.10], dtype=np.float32)  # seconds per call

# Capability matrix CAP[model, task]. This is the "model configuration/profile" the
# synthetic world uses; real deployments would replace this with logged model scores.
#                        fact  summ  code  math  creative
CAP = np.array([
    [0.88, 0.78, 0.25, 0.15, 0.58],   # small: cheap, weak on code/math
    [0.94, 0.88, 0.58, 0.48, 0.78],   # mid
    [0.97, 0.93, 0.85, 0.80, 0.88],   # large
    [0.99, 0.97, 0.94, 0.93, 0.95],   # frontier: strong everywhere, very expensive
    [0.90, 0.85, 0.92, 0.55, 0.50],   # specialist: strong at code only
], dtype=np.float32)

LADDER = [0, 1, 2, 3]     # cheap -> expensive
SPECIALIST = 4
COST_NORM = COSTS / COSTS.max()

# Default cost weight.  Calibrated so that rung 0 -> rung 1 (delta cost 3) is
# worth paying when the expected quality gain is ~0.06+.  At lam = 0.3 the first
# escalation would need a +0.9 gain, which nothing in this world delivers, so
# *every* policy (even the oracle) degenerates to "never escalate".  The Pareto
# experiments sweep lam anyway; this is just the default operating point.
LAM0 = 0.02

D_Q, D_R = 32, 16
D_IDIO = 8
N_SAMPLES = 5             # samples per (query, model) for self-consistency


@dataclass
class WorldConfig:
    """Knobs of the synthetic world.  Defaults are a 'realistic middle'."""
    headroom: float = 1.0        # h  -- hidden per-(query, model) quality variation
    detectability: float = 0.70  # k  -- how visible that variation is in R
    rho: float = 0.50            # correlation of failures across models
    overthink: float = 1.50      # frontier penalty on easy queries
    q_noise: float = 0.60        # query-embedding noise
    r_noise: float = 0.40        # response-embedding noise
    diff_scale: float = 3.0      # how far difficulty moves q
    base_signal: float = 1.60    # strength of the shared quality signal in R
    idio_signal: float = 1.60    # strength of the hidden failure signal in R
    unc_gain: float = 0.55       # sample dispersion grows as quality drops
    conf_scale: float = 0.35     # nuisance confidence signal, independent of Q
    seed: int = 0

    def with_(self, **kw):
        return replace(self, **kw)


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class World:
    """Fixed random structure of the simulated world."""

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.centers = rng.normal(size=(len(TASKS), D_Q)) * 1.5
        self.diff_dir = _unit(rng.normal(size=D_Q))
        self.task_resp = rng.normal(size=(len(TASKS), D_R))
        self.model_resp = rng.normal(size=(len(MODEL_NAMES), D_R)) * 0.9
        self.q_dir = _unit(rng.normal(size=D_R))          # shared quality direction
        self.q_dir_idio = _unit(rng.normal(size=D_R))     # hidden failure direction
        self.w_idio = _unit(rng.normal(size=(len(MODEL_NAMES), D_IDIO)))  # per-model signature
        self.w_shared = _unit(rng.normal(size=D_IDIO))    # shared trap direction


def generate(world: World, n: int, seed: int, cfg: WorldConfig | None = None,
              stratify_tasks: bool = False) -> dict:
    """Simulate n queries, each answered by every model (as in RouterBench logs).

    `stratify_tasks=True` makes task counts as even as possible (used for test/val
    splits so per-category metrics are stable and comparable).
    """
    cfg = cfg or WorldConfig()
    rng = np.random.default_rng(seed)

    if stratify_tasks:
        base = np.arange(n) % len(TASKS)
        rng.shuffle(base)
        task = base.astype(np.int64)
    else:
        task = rng.integers(0, len(TASKS), n)
    d = rng.uniform(0.1, 0.9, n)
    u = rng.normal(size=(n, D_IDIO))            # hidden, NOT visible in q
    g = rng.normal(size=n)                      # shared failure factor, hidden

    # visible query embedding: task cluster + a global difficulty direction
    q = (world.centers[task]
         + world.diff_dir * ((d - 0.5) * cfg.diff_scale)[:, None]
         + cfg.q_noise * rng.normal(size=(n, D_Q)))

    # --- quality ---------------------------------------------------------
    logit_sh = 7.0 * (CAP[:, task].T - d[:, None]) + 1.0          # (n, M)
    idio = (cfg.rho * g[:, None]
            + np.sqrt(max(0.0, 1.0 - cfg.rho ** 2)) * (u @ world.w_idio.T))
    logit_id = cfg.headroom * 1.2 * idio
    logit = logit_sh + logit_id
    # frontier over-thinks trivial queries -> quality is not monotone in cost
    logit[:, 3] -= cfg.overthink * np.maximum(0.0, 0.35 - d)
    Q = np.clip(_sigmoid(logit) + 0.03 * rng.normal(size=logit.shape), 0.0, 1.0)

    # --- response embedding ---------------------------------------------
    Q_sh = _sigmoid(logit_sh)
    Q_id = _sigmoid(4.0 * logit_id)                                # ~0.5 centred
    R = (0.8 * world.task_resp[task][:, None, :]
         + 0.5 * world.model_resp[None, :, :]
         + cfg.base_signal * (Q_sh - 0.5)[..., None] * world.q_dir
         + cfg.detectability * cfg.idio_signal * (Q_id - 0.5)[..., None] * world.q_dir_idio
         + cfg.r_noise * rng.normal(size=(n, len(MODEL_NAMES), D_R)))

    # per-model samples: noisier when the answer is worse (self-consistency signal)
    # + a per-(query, model) 'confidence' nuisance that is INDEPENDENT of quality.
    # Without that nuisance, sample dispersion is an almost perfect read-out of
    # 1 - Q by construction, and self-consistency becomes an unrealistic oracle
    # for cascading that no trained verifier can beat.  Real LLMs are confidently
    # wrong often enough that dispersion is only a noisy proxy.
    conf = rng.normal(size=(n, len(MODEL_NAMES)))
    sample_scale = 0.25 * cfg.r_noise + cfg.unc_gain * (1.0 - Q) + cfg.conf_scale * np.abs(conf)
    Rs = (R[:, :, None, :]
          + sample_scale[..., None, None] * rng.normal(size=(n, len(MODEL_NAMES), N_SAMPLES, D_R)))

    lat = LATENCIES[None, :] * np.exp(0.15 * rng.normal(size=(n, len(MODEL_NAMES))))

    return dict(
        q=q.astype(np.float32), Q=Q.astype(np.float32), R=R.astype(np.float32),
        Rs=Rs.astype(np.float32), lat=lat.astype(np.float32),
        task=task.astype(np.int64), d=d.astype(np.float32), u=u.astype(np.float32), g=g.astype(np.float32),
        logit=logit.astype(np.float32), logit_sh=logit_sh.astype(np.float32),
        logit_id=logit_id.astype(np.float32),
    )


def standardize(train: dict, *others: dict, d_r: int = D_R):
    """Z-score query and response embeddings with TRAIN statistics only."""
    qm, qs = train["q"].mean(0), train["q"].std(0) + 1e-6
    rm = train["R"].reshape(-1, d_r).mean(0)
    rs = train["R"].reshape(-1, d_r).std(0) + 1e-6

    out = []
    for ds in (train, *others):
        ds = dict(ds)
        ds["q"] = ((ds["q"] - qm) / qs).astype(np.float32)
        ds["R"] = ((ds["R"] - rm) / rs).astype(np.float32)
        ds["Rs"] = ((ds["Rs"] - rm) / rs).astype(np.float32)
        out.append(ds)
    return out


def make_datasets(cfg: WorldConfig | None = None, n_train: int = 3000, n_val: int = 1500,
                  n_test: int = 3000, seed: int = 0) -> dict:
    """Generate train / val / test from the same world structure.

    Val/test are task-stratified so every one of the five reported categories has
    enough queries for paired CIs; train is sampled naturally.
    """
    cfg = cfg or WorldConfig()
    world = World(seed=cfg.seed)
    tr = generate(world, n_train, seed * 1000 + 1, cfg, stratify_tasks=False)
    va = generate(world, n_val, seed * 1000 + 2, cfg, stratify_tasks=True)
    te = generate(world, n_test, seed * 1000 + 3, cfg, stratify_tasks=True)
    tr, va, te = standardize(tr, va, te)
    return dict(train=tr, val=va, test=te, cfg=cfg, world=world)


def task_name(task_id: int) -> str:
    """Map an integer task id to the reporting category name."""
    return TASKS[int(task_id)]


def category_counts(ds: dict) -> dict:
    """Per-split query counts for the five reported categories."""
    return {
        split: {TASK_LABELS[t]: int((ds[split]["task"] == i).sum())
                for i, t in enumerate(TASKS)}
        for split in ("train", "val", "test") if split in ds
    }


def slice_by_task(ds: dict, task_id: int) -> dict:
    """Return a view of one split's arrays restricted to one task category."""
    mask = np.asarray(ds["task"]) == int(task_id)
    out = {}
    for k, v in ds.items():
        if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == len(mask):
            out[k] = v[mask]
        else:
            out[k] = v
    out["task"] = np.full(int(mask.sum()), int(task_id), dtype=np.int64)
    return out


def description() -> dict:
    """Static model/configuration manifest for the README and results JSON."""
    return dict(
        tasks=[dict(id=i, name=TASKS[i], label=TASK_LABELS[TASKS[i]],
                    capability=[float(x) for x in CAP[:, i]])
               for i in range(len(TASKS))],
        ladder=[dict(id=int(m), name=MODEL_NAMES[int(m)],
                     cost=float(COSTS[int(m)]), latency=float(LATENCIES[int(m)]),
                     capabilities={TASK_LABELS[TASKS[t]]: float(CAP[int(m), t])
                                   for t in range(len(TASKS))})
                for m in LADDER],
        held_out=dict(id=int(SPECIALIST), name=MODEL_NAMES[int(SPECIALIST)],
                      cost=float(COSTS[int(SPECIALIST)]),
                      latency=float(LATENCIES[int(SPECIALIST)])),
        utility="Q - lambda * cost - mu * latency",
        headroom="hidden per-(query,model) quality variation invisible to the query router",
        detectability="how much of that hidden variation leaks into the answer embedding",
    )


# ---------------------------------------------------------------------------
# cheap descriptive helpers used by the diagnostics notebook
# ---------------------------------------------------------------------------
def headroom_stats(batch: dict, ladder=LADDER) -> dict:
    """How much does the best rung beat the cheapest rung, and is it predictable?"""
    Q = batch["Q"][:, ladder]
    best_next = Q[:, 1:].max(1) - Q[:, 0]
    return dict(
        mean_gain=float(best_next.mean()),
        frac_help=float((best_next > 0.05).mean()),
        p95_gain=float(np.percentile(best_next, 95)),
        std_gain=float(best_next.std()),
    )


def response_sufficiency(batch: dict) -> float:
    """R^2 of a linear probe from the *true* response embedding to quality.

    This is an upper bound on what any predict-then-verify cascade can achieve
    from these embeddings.
    """
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score

    R, Q = batch["R"], batch["Q"]
    n, m, d = R.shape
    X = np.concatenate([R.reshape(-1, d), np.eye(m)[np.tile(np.arange(m), n)]], 1)
    y = Q.reshape(-1)
    half = len(X) // 2
    reg = Ridge(alpha=1.0).fit(X[:half], y[:half])
    return float(r2_score(y[half:], reg.predict(X[half:])))
