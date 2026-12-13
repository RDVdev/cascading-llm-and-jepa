"""
baselines.py -- the routers and verifiers a cascade has to beat.

All of them produce either per-model quality predictions (depth-1 routers) or a
predicted quality *gain* for a transition (cascade stoppers), so they plug into
exactly the same decision rule as the JEPA model.

Fairness notes
--------------
* every learned baseline uses the same label budget and the same early-stopping
  protocol as the JEPA heads;
* ridge versions are included because the synthetic query embedding has a large
  linear component -- if a linear model matches JEPA, the representation is not
  doing any work.
"""
from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from sklearn.linear_model import Ridge

import models as Mo
import train_jepa as T


# ---------------------------------------------------------------------------
# feature builders for the raw (non-JEPA) baselines
# ---------------------------------------------------------------------------
def qr_features(q, r):
    return np.concatenate([q, r], 1).astype(np.float32)


def delta_features(q, r, m, n_models):
    q = np.asarray(q)
    m_arr = np.asarray(m)
    if m_arr.ndim == 0:                       # a single model id -> broadcast
        m_arr = np.full(len(q), int(m_arr), np.int32)
    return np.concatenate([q, r, np.eye(n_models, dtype=np.float32)[m_arr]], 1).astype(np.float32)


def _r2(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(1 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9))


# ---------------------------------------------------------------------------
# depth-1 routers
# ---------------------------------------------------------------------------
class RidgeRouter:
    name = "ridge-router"

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, q, Q):
        self.m = Ridge(alpha=self.alpha).fit(q, Q)
        return self

    def predict(self, q):
        return self.m.predict(q)


def _multi_loss(p, aux, x, Y):
    return jnp.mean((jax.nn.sigmoid(Mo.mlp(p, x)) - Y) ** 2)


class MLPRouter:
    name = "mlp-router"

    def __init__(self, d_q, n_models, hid=128, seed=0):
        self.seed = seed
        self.p = Mo.init_mlp(jax.random.PRNGKey(seed), d_q, hid, n_models)

    def fit(self, q, Q, steps=1500, lr=2e-3, wd=1e-3, val_frac=0.2):
        n = len(q)
        idx = np.random.default_rng(self.seed + 3).permutation(n)
        cut = max(1, int((1 - val_frac) * n))
        tr, va = idx[:cut], idx[cut:]
        self.p, v = T.fit_params_val(_multi_loss, self.p, {}, (q[tr], Q[tr]), (q[va], Q[va]),
                                     steps, min(256, cut), lr, wd, self.seed)
        self.val_mse = float(v)
        return self

    def predict(self, q):
        return np.asarray(jax.nn.sigmoid(Mo.mlp(self.p, jnp.asarray(q))))


# ---------------------------------------------------------------------------
# quality verifiers (classic FrugalGPT-style scorer)
# ---------------------------------------------------------------------------
class RidgeVerifier:
    name = "ridge-verifier"

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, q, r, y):
        self.m = Ridge(alpha=self.alpha).fit(qr_features(q, r), y)
        return self

    def predict(self, q, r):
        return self.m.predict(qr_features(q, r))


def _one_loss(p, aux, x, y):
    return jnp.mean((Mo.mlp(p, x)[:, 0] - y) ** 2)


def _one_bin_loss(p, aux, x, y):
    return jnp.mean((jax.nn.sigmoid(Mo.mlp(p, x))[:, 0] - y) ** 2)


class MLPVerifier:
    name = "mlp-verifier"

    def __init__(self, d_q, d_r, hid=128, seed=0):
        self.seed = seed
        self.p = Mo.init_mlp(jax.random.PRNGKey(seed), d_q + d_r, hid, 1)

    def fit(self, q, r, y, steps=900, lr=3e-3, wd=1e-3, val_frac=0.2):
        X = qr_features(q, r)
        n = len(X)
        idx = np.random.default_rng(self.seed + 5).permutation(n)
        cut = max(1, int((1 - val_frac) * n))
        tr, va = idx[:cut], idx[cut:]
        self.p, v = T.fit_params_val(_one_bin_loss, self.p, {}, (X[tr], y[tr]), (X[va], y[va]),
                                     steps, min(256, cut), lr, wd, self.seed)
        self.val_mse = float(v)
        return self

    def predict(self, q, r):
        return np.asarray(jax.nn.sigmoid(Mo.mlp(self.p, jnp.asarray(qr_features(q, r)))))[:, 0]


# ---------------------------------------------------------------------------
# delta (value-of-continuation) baselines
# ---------------------------------------------------------------------------
class RidgeDelta:
    name = "ridge-delta"

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, q, R, Q, ladder, n_labels=None, subset_seed=0):
        rows = T._subset(T.build_delta_rows(q, R, Q, ladder), n_labels, subset_seed)
        X = delta_features(rows["q"], rows["r"], rows["m"], Q.shape[1])
        self.m = Ridge(alpha=self.alpha).fit(X, rows["y"])
        return self

    def fit_rows(self, X, y):
        self.m = Ridge(alpha=self.alpha).fit(X, y)
        return self

    def predict(self, q, r, m, n_models):
        return self.m.predict(delta_features(q, r, m, n_models))


class MLPDelta:
    name = "mlp-delta"

    def __init__(self, d_q, d_r, n_models, hid=128, seed=0):
        self.seed, self.n_models = seed, n_models
        self.p = Mo.init_mlp(jax.random.PRNGKey(seed + 1), d_q + d_r + n_models, hid, 1,
                             out_scale=0.05)

    def fit(self, q, R, Q, ladder, n_labels=None, subset_seed=0, steps=900, lr=3e-3,
            wd=1e-3, val_frac=0.2):
        rows = T._subset(T.build_delta_rows(q, R, Q, ladder), n_labels, subset_seed)
        X = delta_features(rows["q"], rows["r"], rows["m"], self.n_models)
        return self.fit_rows(X, rows["y"], steps, lr, wd, val_frac)

    def fit_rows(self, X, y, steps=900, lr=3e-3, wd=1e-3, val_frac=0.2):
        n = len(X)
        idx = np.random.default_rng(self.seed + 9).permutation(n)
        cut = max(1, int((1 - val_frac) * n))
        tr, va = idx[:cut], idx[cut:]
        self.p, v = T.fit_params_val(_one_loss, self.p, {}, (X[tr], y[tr]), (X[va], y[va]),
                                     steps, min(256, cut), lr, wd, self.seed)
        self.val_mse = float(v)
        self.val_r2 = _r2(y[va], np.asarray(Mo.mlp(self.p, jnp.asarray(X[va])))[:, 0])
        return self

    def predict(self, q, r, m, n_models):
        X = delta_features(q, r, m, n_models)
        return np.asarray(Mo.mlp(self.p, jnp.asarray(X)))[:, 0]


# ---------------------------------------------------------------------------
# self-consistency (no training at all)
# ---------------------------------------------------------------------------
def consistency_dispersion(data, m):
    """Mean sample dispersion for model m, per query (higher -> more uncertain)."""
    Rs = data["Rs"][:, m]                     # (N, S, d)
    return Rs.std(1).mean(1)


def fit_explicit_delta(kind, q, r, m, y, d_q, d_r, n_models, seed=0):
    """Fit a delta model on explicit rows (used for onboarding a new model)."""
    X = delta_features(q, r, m, n_models)
    if kind == "ridge":
        return RidgeDelta().fit_rows(X, y), X
    mdl = MLPDelta(d_q, d_r, n_models, seed=seed)
    mdl.fit_rows(X, y)
    return mdl, X
