"""
external_baselines.py -- published cascade methods, adapted to the offline
synthetic world used in this repository.

The point of this module is *named* comparison, not novelty.  Every method here
is an offline analogue of a published cascade:

    FrugalGPT   Chen, Zaharia & Zou (2023)      scorer-gated cascade
    AutoMix     Aggarwal et al. (2023)          self-verification cascade
    MoT         Yue et al. (2024)               sample-agreement cascade
    Unified     Dekoninck et al. (2025)         cascade-routing hybrid

Because the repository stores embeddings rather than text, the prompt-level
parts of those papers are replaced by their closest faithful analogue on
`(q, R, Rs, Q)`.  The adaptations are deliberate and are documented in the
README and notebook 04; none of these should be read as a reproduction of the
published prompt-level system.

All methods plug into the same `cascade.Policy` interface and therefore use the
same decision rollout, validation tuning, label budget and test split as JEPA.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

import data as D
import models as Mo
import train_jepa as T
import baselines as B
import cascade as C


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------
def _sigmoid_mse(p, aux, x, y):
    """MSE on a sigmoid output: used for [0,1] quality and binary labels."""
    return jnp.mean((jax.nn.sigmoid(Mo.mlp(p, x))[:, 0] - y) ** 2)


def _split(n, seed, val_frac=0.2):
    idx = np.random.default_rng(seed).permutation(n)
    cut = max(1, int((1 - val_frac) * n))
    return idx[:cut], idx[cut:]


# ---------------------------------------------------------------------------
# FrugalGPT: one answer scorer, escalate when the answer looks bad
# ---------------------------------------------------------------------------
class FrugalGPT:
    """Scorer-gated cascade (FrugalGPT, Chen et al. 2023).

    The scorer predicts the quality of the answer you already have.  A single
    threshold decides whether to escalate.  Both the scorer and its threshold
    get exactly the same label budget / early-stopping treatment as the JEPA
    verifier; the only difference is the representation (raw features here).
    """

    def __init__(self, kind="ridge", d_q=None, d_r=None, hid=128, seed=0, alpha=1.0):
        self.kind, self.d_q, self.d_r = kind, d_q, d_r
        self.hid, self.seed, self.alpha = hid, seed, alpha
        if kind == "ridge":
            self.scorer = B.RidgeVerifier(alpha=alpha)
        elif kind == "mlp":
            self.scorer = B.MLPVerifier(d_q, d_r, hid=hid, seed=seed)
        else:
            raise ValueError(f"unknown FrugalGPT scorer kind: {kind}")

    def fit(self, q, r, y, steps=900, lr=3e-3, wd=1e-3, val_frac=0.2):
        if self.kind == "mlp":
            self.scorer.fit(q, r, y, steps=steps, lr=lr, wd=wd, val_frac=val_frac)
        else:
            self.scorer.fit(q, r, y)
        return self

    def predict(self, q, r):
        return np.asarray(self.scorer.predict(q, r)).reshape(-1)


def frugalgpt_score(model):
    """Escalation score: negative predicted quality (bias = -threshold)."""
    def fn(q, r, cur, lam, mu):
        return -model.predict(q, r)
    return fn


# ---------------------------------------------------------------------------
# AutoMix: self-verification / meta-verifier
# ---------------------------------------------------------------------------
def build_automix_rows(data, ladder):
    """Rows (q, r, dispersion, quality) for every rung of a split."""
    q, R, Q = data["q"], data["R"], data["Q"]
    qs, rs, ds, ys = [], [], [], []
    for m in ladder:
        disp = B.consistency_dispersion(data, int(m))
        qs.append(q)
        rs.append(R[:, int(m)])
        ds.append(disp[:, None])
        ys.append(Q[:, int(m)])
    return dict(q=np.concatenate(qs, 0), r=np.concatenate(rs, 0),
                d=np.concatenate(ds, 0), y=np.concatenate(ys, 0).astype(np.float32))


def automix_features(q, r, d):
    d = np.asarray(d, np.float32)
    if d.ndim == 1:
        d = d[:, None]
    return np.concatenate([np.asarray(q, np.float32), np.asarray(r, np.float32),
                           d.astype(np.float32)], 1)


class AutoMix:
    """Learned meta-verifier: P(answer correct | q, r, sample dispersion).

    AutoMix (Aggarwal et al. 2023) uses the cheap model's own verification to
    decide whether to escalate.  With embeddings, the closest analogue is a
    small meta-verifier that sees both the answer content and the agreement of
    resampled answers.  The POMDP/decreasing thresholds of the paper are
    approximated by the same validation-tuned additive bias used by every other
    policy in this repo (documented limitation).
    """

    def __init__(self, d_q, d_r, hid=128, seed=0):
        self.d_q, self.d_r, self.hid, self.seed = d_q, d_r, hid, seed
        self.p = Mo.init_mlp(jax.random.PRNGKey(seed + 31), d_q + d_r + 1, hid, 1,
                             out_scale=0.05)
        self.val_mse = None
        self.val_r2 = None

    def fit(self, data, ladder, steps=900, lr=3e-3, wd=1e-3, seed=0, val_frac=0.2):
        rows = build_automix_rows(data, ladder)
        X = automix_features(rows["q"], rows["r"], rows["d"])
        y = rows["y"]
        tr, va = _split(len(y), seed + 41, val_frac)
        self.p, v = T.fit_params_val(
            _sigmoid_mse, self.p, {}, (X[tr], y[tr]), (X[va], y[va]),
            steps, min(256, len(tr)), lr, wd, seed)
        pred = np.asarray(jax.nn.sigmoid(Mo.mlp(self.p, jnp.asarray(X[va]))))[:, 0]
        self.val_mse = float(v)
        self.val_r2 = T._r2(y[va], pred)
        return self

    def predict(self, q, r, d):
        X = automix_features(q, r, d)
        return np.asarray(jax.nn.sigmoid(Mo.mlp(self.p, jnp.asarray(X))))[:, 0]


def _dispersion_matrix(data, ladder):
    return np.stack([B.consistency_dispersion(data, int(m)) for m in ladder], 1)


class AutoMixPolicy(C.Policy):
    """AutoMix-style stopping; `label_free=True` uses only sample dispersion."""

    def __init__(self, model, ladder, bias=0.0, label_free=False):
        self.model, self.ladder = model, list(ladder)
        self.bias, self.label_free = float(bias), bool(label_free)
        self.name = "automix-nolabel" if label_free else "automix"
        self.disp = None

    def bind(self, ds):
        self.disp = _dispersion_matrix(ds, self.ladder)

    def reset(self):
        pass

    def with_bias(self, b):
        p = AutoMixPolicy(self.model, self.ladder, b, self.label_free)
        p.disp = self.disp
        return p

    def escalation_score(self, q, r, cur, lam, mu):
        cur = np.asarray(cur)
        d = self.disp[np.arange(len(cur)), cur]
        if self.label_free:
            return d + self.bias
        return -self.model.predict(q, r, d) + self.bias


# ---------------------------------------------------------------------------
# Mixture-of-Thoughts: sample agreement
# ---------------------------------------------------------------------------
def sample_agreement(data, m):
    """Mean pairwise cosine agreement of the S resamples for model m.

    MoT (Yue et al. 2024) draws several reasoning paths and escalates when they
    disagree.  With continuous embeddings, the natural analogue is pairwise
    cosine agreement; a value near 1 means all samples say the same thing.
    """
    X = np.asarray(data["Rs"][:, int(m)], dtype=np.float64)   # (N, S, d)
    S = X.shape[1]
    if S < 2:
        return np.ones(len(X), np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-9)
    sim = np.einsum("nsd,ntd->nst", X, X)
    iu = np.triu_indices(S, 1)
    return sim[:, iu[0], iu[1]].mean(1)


class MoTPolicy(C.Policy):
    """Escalate when resampled answers disagree (label-free)."""

    name = "mot"

    def __init__(self, ladder, bias=0.0):
        self.ladder, self.bias = list(ladder), float(bias)
        self.agree = None

    def bind(self, ds):
        self.agree = np.stack([sample_agreement(ds, int(m)) for m in self.ladder], 1)

    def reset(self):
        pass

    def with_bias(self, b):
        p = MoTPolicy(self.ladder, b)
        p.agree = self.agree
        return p

    def escalation_score(self, q, r, cur, lam, mu):
        cur = np.asarray(cur)
        return -self.agree[np.arange(len(cur)), cur] + self.bias


# ---------------------------------------------------------------------------
# Unified cascade routing (simplified)
# ---------------------------------------------------------------------------
class UnifiedCascade(C.Policy):
    """Cascade-routing hybrid (Dekoninck et al. 2025, simplified).

    At every rung the policy compares stopping with jumping to *any* later
    rung, using a query-only router for the target model and a verifier for the
    answer already in hand.  The implementation is a per-query choice between
    routing and continuing; it is not the full theoretical formulation in the
    paper, and is labelled as such.
    """

    def __init__(self, route_fn, quality_fn, ladder, bias=0.0):
        self.route_fn, self.quality_fn = route_fn, quality_fn
        self.ladder, self.bias = list(ladder), float(bias)
        self.name = "unified"

    def reset(self):
        pass

    def with_bias(self, b):
        return UnifiedCascade(self.route_fn, self.quality_fn, self.ladder, b)

    def _best_target(self, q, r, cur, lam, mu):
        lad = np.asarray(self.ladder)
        cur = np.asarray(cur, np.int32)
        n, K = len(cur), len(lad)
        qh = np.asarray(self.route_fn(q), dtype=np.float64)          # (N, K)
        qc = np.asarray(self.quality_fn(q, r), dtype=np.float64).reshape(-1)
        c = D.COSTS[lad].astype(np.float64)
        best = np.full(n, -1e9, np.float64)
        best_j = cur.copy()
        for j in range(K):
            mask = j > cur
            if not mask.any():
                continue
            # Same incremental-cost convention as `cascade.DeltaPolicy`.
            score = qh[mask, j] - qc[mask] - lam * (c[j] - c[cur[mask]])
            better = score > best[mask]
            idx = np.where(mask)[0]
            best[idx[better]] = score[better]
            best_j[idx[better]] = j
        return best, best_j

    def escalation_score(self, q, r, cur, lam, mu):
        best, _ = self._best_target(q, r, cur, lam, mu)
        return best + self.bias

    def target_fn(self, q, r, cur, lam, mu):
        best, best_j = self._best_target(q, r, cur, lam, mu)
        out = np.asarray(cur, np.int32).copy()
        ok = (best + self.bias) > 0
        out[ok] = best_j[ok]
        return out


# ---------------------------------------------------------------------------
# HybridLLM: binary "can the small model handle this query?" router
# ---------------------------------------------------------------------------
class HybridLLM:
    """Binary small-model-sufficient router (Ding et al. 2024).

    The paper trains a router that predicts whether the small model is good
    enough, then sends the rest to the large model.  Here the label is
    `Q_small >= Q_large` on the logged queries, the router is a ridge or MLP
    classifier on the query embedding, and its threshold is tuned on validation
    for utility.  This is a depth-1 router, not a cascade, and is reported in
    the router table rather than counted as a cascade win.
    """

    def __init__(self, kind="ridge", d_q=None, hid=64, seed=0, alpha=1.0):
        self.kind, self.d_q, self.hid, self.seed, self.alpha = kind, d_q, hid, seed, alpha
        self.p = None
        if kind == "mlp":
            self.p = Mo.init_mlp(jax.random.PRNGKey(seed + 71), d_q, hid, 1,
                                 out_scale=0.05)

    def fit(self, q, Q, cheap=0, fallback=3, steps=700, lr=3e-3, wd=1e-3,
            val_frac=0.2):
        y = (Q[:, int(cheap)] >= Q[:, int(fallback)]).astype(np.float32)
        if self.kind == "ridge":
            from sklearn.linear_model import Ridge
            self.scorer = Ridge(alpha=self.alpha).fit(q, y)
        else:
            tr, va = _split(len(y), self.seed + 73, val_frac)
            self.p, _ = T.fit_params_val(
                _sigmoid_mse, self.p, {}, (q[tr], y[tr]), (q[va], y[va]),
                steps, min(256, len(tr)), lr, wd, self.seed)
            pred = np.asarray(jax.nn.sigmoid(Mo.mlp(self.p, jnp.asarray(q[va]))))[:, 0]
            self.val_r2 = T._r2(y[va], pred)
        return self

    def predict_proba(self, q):
        if self.kind == "ridge":
            return np.clip(np.asarray(self.scorer.predict(q)).reshape(-1), 0.0, 1.0)
        return np.asarray(jax.nn.sigmoid(Mo.mlp(self.p, jnp.asarray(q))))[:, 0]
