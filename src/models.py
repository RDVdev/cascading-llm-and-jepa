"""
models.py -- a JEPA-style latent world model for LLM cascades (pure-functional JAX).

The state of the cascade after stage k is (query, current answer).  Both live in
the *same* space as the target: the response embedding.  That is what makes the
JEPA setup coherent here (unlike routing, where the target added a whole new
modality that the EMA target encoder never learned).

    z_k       = E(q, r_k)                       state latent (shared encoder)
    z_{k+1}   = T(z_k, e_j)                     what would model j answer next?
    z_final   = G(z_k)                          what does the final answer look like?

Heads trained *after* the self-supervised stage:

    Q(q, r_k)              quality of the answer you already have
    Delta(z_k, e_j)        E[Q_j - Q_k]  -> cost-aware stopping
    Energy(z_k, e_j)       predicted transition error -> epistemic uncertainty
    Route(z_cold, e_j)     model quality from the cold start (the depth-1 router)

The model embedding e_m is the onboarding interface: a new LLM is one new vector.
"""
from __future__ import annotations

import copy
import numpy as np
import jax
import jax.numpy as jnp


# ---------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------
def init_mlp(key, i, h, o, out_scale: float = 1.0):
    k1, k2 = jax.random.split(key)
    return dict(
        w1=jax.random.normal(k1, (i, h)) * np.sqrt(2.0 / i),
        b1=jnp.zeros(h),
        w2=jax.random.normal(k2, (h, o)) * np.sqrt(2.0 / h) * out_scale,
        b2=jnp.zeros(o),
    )


def mlp(p, x):
    return jax.nn.gelu(x @ p["w1"] + p["b1"]) @ p["w2"] + p["b2"]


def layer_norm(x):
    return (x - x.mean(-1, keepdims=True)) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-5)


# ---------------------------------------------------------------------------
# pure functions (parameters are passed in explicitly so they can be frozen)
# ---------------------------------------------------------------------------
def encode_state(sp, q, r):
    return layer_norm(mlp(sp, jnp.concatenate([q, r], -1)))


def transition(tp, z, emb):
    return mlp(tp, jnp.concatenate([z, emb], -1))


def goal_predict(gp, z):
    return mlp(gp, z)


def state_recon(rp, z):
    """Decode the response back out of the latent state.

    This is the 'sufficiency' term.  Without it a JEPA trained to predict the
    NEXT response throws away everything about the current answer that is not
    predictable in the next one -- including the idiosyncratic failure evidence
    that makes a cascade better than a router.  See NOTE in train_jepa.py.
    """
    return mlp(rp, z)


def quality_head(qp, z):
    return jax.nn.sigmoid(mlp(qp, z))[:, 0]


def delta_head(dp, z, emb):
    return mlp(dp, jnp.concatenate([z, emb], -1))[:, 0]


def energy_head(ep, z, emb):
    return mlp(ep, jnp.concatenate([z, emb], -1))[:, 0]


def route_head(rp, z, emb):
    return jax.nn.sigmoid(mlp(rp, jnp.concatenate([z, emb], -1)))[:, 0]


def vicreg(z, eps=1e-4):
    """Anti-collapse: every latent dimension's std >= 1, off-diagonals decorrelated."""
    z = z - z.mean(0)
    std = jnp.sqrt(z.var(0) + eps)
    var_loss = jax.nn.relu(1 - std).mean()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = cov - jnp.diag(jnp.diag(cov))
    return var_loss + (off ** 2).sum() / z.shape[1]


def latent_diagnostics(z):
    """Collapse monitor: mean per-dim std and effective rank."""
    z = np.asarray(z)
    z = z - z.mean(0)
    s = np.linalg.svd(z, compute_uv=False)
    p = s / np.maximum(s.sum(), 1e-12)
    return float(z.std(0).mean()), float(np.exp(-(p * np.log(p + 1e-12)).sum()))


# jitted entry points
_state_j = jax.jit(encode_state)
_trans_j = jax.jit(transition)
_goal_j = jax.jit(goal_predict)
_q_j = jax.jit(quality_head)
_delta_j = jax.jit(delta_head)
_energy_j = jax.jit(energy_head)
_route_j = jax.jit(route_head)


def _batch(x):
    x = jnp.asarray(x, dtype=jnp.float32)
    return x[None, :] if x.ndim == 1 else x


def _midx(m, n):
    return jnp.full((n,), int(m), dtype=jnp.int32) if np.isscalar(m) else jnp.asarray(m, dtype=jnp.int32)


# ---------------------------------------------------------------------------
# the model container
# ---------------------------------------------------------------------------
class CascadeWorldModel:
    def __init__(self, n_models: int, d_q: int, d_r: int, d_lat: int = 64,
                 d_emb: int = 16, hid: int = 128, seed: int = 0):
        k = jax.random.split(jax.random.PRNGKey(seed), 9)
        st = init_mlp(k[0], d_q + d_r, hid, d_lat)
        self.P = dict(
            state=st,
            tgt=jax.tree_util.tree_map(jnp.array, st),          # EMA copy, same shapes
            emb=jax.random.normal(k[1], (n_models, d_emb)) * 0.5,
            trans=init_mlp(k[2], d_lat + d_emb, hid, d_lat),
            goal=init_mlp(k[3], d_lat, hid, d_lat),
            rec=init_mlp(k[8], d_lat, hid, d_r),                # sufficiency decoder
            qh=init_mlp(k[4], d_lat, hid, 1),
            dh=init_mlp(k[5], d_lat + d_emb, hid, 1, out_scale=0.05),
            eh=init_mlp(k[6], d_lat + d_emb, hid, 1),
            route=init_mlp(k[7], d_lat + d_emb, hid, 1),
        )
        self.n_models, self.d_q, self.d_r = n_models, d_q, d_r
        self.d_lat, self.d_emb, self.hid = d_lat, d_emb, hid

    # -- state ------------------------------------------------------------
    def state(self, q, r=None):
        q = _batch(q)
        r = jnp.zeros((q.shape[0], self.d_r)) if r is None else _batch(r)
        return np.asarray(_state_j(self.P["state"], q, r))

    def state_tgt(self, q, r):
        q, r = _batch(q), _batch(r)
        return np.asarray(_state_j(self.P["tgt"], q, r))

    # -- world model ------------------------------------------------------
    def transition(self, q, r, m):
        z = _batch(self.state(q, r))
        return np.asarray(_trans_j(self.P["trans"], z, self.P["emb"][_midx(m, z.shape[0])]))

    def goal(self, q, r):
        z = _batch(self.state(q, r))
        return np.asarray(_goal_j(self.P["goal"], z))

    def reconstruct(self, q, r):
        """Decode the current answer from its latent state (for walkthroughs).

        This is the stage-1 sufficiency decoder: if `z` can rebuild `r`, the
        latent state carries answer-specific information the query alone lacks.
        """
        z = _batch(self.state(q, r))
        return np.asarray(state_recon(self.P["rec"], jnp.asarray(z)))

    def distance(self, q, r):
        """Latent disagreement between the current answer and the predicted final answer."""
        z = self.state(q, r)
        g = self.goal(q, r)
        return np.linalg.norm(g - z, axis=1)

    # -- heads ------------------------------------------------------------
    def quality(self, q, r):
        z = _batch(self.state(q, r))
        return np.asarray(_q_j(self.P["qh"], z))

    def delta(self, q, r, m):
        z = _batch(self.state(q, r))
        return np.asarray(_delta_j(self.P["dh"], z, self.P["emb"][_midx(m, z.shape[0])]))

    def energy(self, q, r, m):
        z = _batch(self.state(q, r))
        return np.asarray(_energy_j(self.P["eh"], z, self.P["emb"][_midx(m, z.shape[0])]))

    def route_all(self, q, models=None):
        models = list(range(self.n_models)) if models is None else list(models)
        z = self.state(q, None)
        return np.stack([np.asarray(_route_j(self.P["route"], z, self.P["emb"][_midx(m, z.shape[0])]))
                         for m in models], axis=1)

    # -- utilities --------------------------------------------------------
    def clone(self):
        return copy.deepcopy(self)

    def n_params(self, keys=("state", "trans", "goal", "emb", "rec", "qh", "dh", "eh", "route")):
        return int(sum(np.size(v) for k in keys for v in jax.tree_util.tree_leaves(self.P[k])))

    def score_capabilities(self, task_caps: np.ndarray) -> dict:
        """Agreement between learned model embeddings and the true capability rows.

        With 5 models there are only 10 model pairs, so this is a sanity check,
        not a result.  Note that canonical correlation is *not* usable here: the
        embedding (5 x 16) spans R^5, so CCA is trivially 1.0 regardless of what
        was learned.  We instead compare the two 5x5 similarity matrices.
        """
        E = np.asarray(self.P["emb"], dtype=np.float64)
        E = (E - E.mean(0)) / (E.std(0) + 1e-9)
        C = np.asarray(task_caps, dtype=np.float64)
        C = (C - C.mean(0)) / (C.std(0) + 1e-9)
        sim_e = np.corrcoef(E)
        sim_c = np.corrcoef(C)
        iu = np.triu_indices(len(E), 1)
        a, b = sim_e[iu], sim_c[iu]
        ar = np.argsort(np.argsort(a)).astype(np.float64)
        br = np.argsort(np.argsort(b)).astype(np.float64)
        rho = float(np.corrcoef(ar, br)[0, 1]) if np.std(ar) > 0 and np.std(br) > 0 else 0.0
        return dict(pairwise_spearman=rho, n_pairs=int(len(a)))
