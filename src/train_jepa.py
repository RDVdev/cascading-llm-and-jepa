"""
train_jepa.py -- training stages for the cascade world model (JAX).

Stage 1   self-supervised trajectory JEPA  (query + response embeddings, NO labels)
            * transition:  T(z_k, e_j)  ->  z_j          for every pair k < j
            * goal:        G(z_k)       ->  z_final
            * EMA target encoder, VICReg anti-collapse
Stage 1b  energy head: predict log transition error from (z_k, e_j) alone
Stage 2   three small heads on a labelled subset (backbone frozen):
            * Q(z)            quality of the answer you already have
            * Delta(z_k, e_j) E[Q_j - Q_k]      -> cost-aware stopping
            * Route(z_cold,m) quality from the cold start (depth-1 router)
Adapt     add a new LLM as ONE 16-d embedding vector
"""
from __future__ import annotations

import copy
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp
import models as Mo

LAM_REG = 0.10
LAM_REC = 0.50
TAU = 0.99


# ---------------------------------------------------------------------------
# adam + generic loops
# ---------------------------------------------------------------------------
def adam_init(p):
    z = jax.tree_util.tree_map(jnp.zeros_like, p)
    return dict(m=z, v=jax.tree_util.tree_map(jnp.zeros_like, p), t=jnp.array(0.0))


def adam_update(p, g, st, lr, wd, b1=0.9, b2=0.999, eps=1e-8):
    t = st["t"] + 1
    m = jax.tree_util.tree_map(lambda m, g: b1 * m + (1 - b1) * g, st["m"], g)
    v = jax.tree_util.tree_map(lambda v, g: b2 * v + (1 - b2) * g * g, st["v"], g)
    p = jax.tree_util.tree_map(
        lambda p, m, v: p - lr * ((m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + eps) + wd * p),
        p, m, v)
    return p, dict(m=m, v=v, t=t)


@partial(jax.jit, static_argnums=(0,))
def _step(loss_fn, params, st, aux, batch, lr, wd):
    loss, g = jax.value_and_grad(loss_fn)(params, aux, *batch)
    params, st = adam_update(params, g, st, lr, wd)
    return params, st, loss


@partial(jax.jit, static_argnums=(0,))
def _eval_loss(loss_fn, params, aux, *data):
    return loss_fn(params, aux, *data)


def fit_params(loss_fn, params, aux, data, steps, bs, lr, wd=1e-4, seed=0):
    """Minibatch Adam, fixed number of steps."""
    rng, st = np.random.default_rng(seed), adam_init(params)
    for _ in range(steps):
        idx = rng.integers(0, len(data[0]), bs) if bs else slice(None)
        params, st, _ = _step(loss_fn, params, st, aux,
                              tuple(jnp.asarray(d[idx]) for d in data), lr, wd)
    return params


def fit_params_val(loss_fn, params, aux, train_data, val_data, steps, bs, lr,
                   wd=0.0, seed=0, eval_every=25):
    """Minibatch Adam with early stopping on a held-out split (returns best params)."""
    rng, st = np.random.default_rng(seed), adam_init(params)
    best, best_v = params, np.inf
    for i in range(steps):
        idx = rng.integers(0, len(train_data[0]), bs) if bs else slice(None)
        params, st, _ = _step(loss_fn, params, st, aux,
                              tuple(jnp.asarray(d[idx]) for d in train_data), lr, wd)
        if (i + 1) % eval_every == 0 or i == steps - 1:
            v = float(_eval_loss(loss_fn, params, aux, *[jnp.asarray(d) for d in val_data]))
            if np.isfinite(v) and v < best_v:
                best_v, best = v, params
    return best, best_v


# ---------------------------------------------------------------------------
# row builders
# ---------------------------------------------------------------------------
def _cat(xs):
    return np.concatenate(xs, 0).astype(np.float32)


def build_transition_rows(q, R, ladder):
    """(query, from-response, target-model, to-response) for every pair + goal rows."""
    N, dr = len(q), R.shape[-1]
    K = len(ladder)
    zero = np.zeros((N, dr), np.float32)
    QS, RS, MS, TS = [], [], [], []
    for a in range(-1, K - 1):
        ra = zero if a < 0 else R[:, ladder[a]]
        for b in range(a + 1, K):
            QS.append(q)
            RS.append(ra)
            MS.append(np.full(N, ladder[b], np.int32))
            TS.append(R[:, ladder[b]])
    GQ, GR, GT = [], [], []
    for a in range(-1, K - 1):
        ra = zero if a < 0 else R[:, ladder[a]]
        GQ.append(q)
        GR.append(ra)
        GT.append(R[:, ladder[-1]])
    return dict(q=_cat(QS), r=_cat(RS), m=np.concatenate(MS),
                tgt=_cat(TS), gq=_cat(GQ), gr=_cat(GR), gt=_cat(GT))


def build_quality_rows(q, R, Q, ladder):
    K = len(ladder)
    return dict(q=_cat([q] * K), r=_cat([R[:, ladder[a]] for a in range(K)]),
                y=_cat([Q[:, ladder[a]] for a in range(K)]))


def build_route_rows(q, Q, ladder):
    M = len(ladder)
    eye = np.eye(M, dtype=np.float32)
    return dict(q=_cat([q] * M), m=np.repeat(np.asarray(ladder, np.int32), len(q)),
                y=_cat([Q[:, m] for m in ladder])), eye


def build_delta_rows(q, R, Q, ladder):
    K = len(ladder)
    QS, RS, MS, YS = [], [], [], []
    for a in range(K):
        for b in range(a + 1, K):
            QS.append(q)
            RS.append(R[:, ladder[a]])
            MS.append(np.full(len(q), ladder[b], np.int32))
            YS.append(Q[:, ladder[b]] - Q[:, ladder[a]])
    return dict(q=_cat(QS), r=_cat(RS), m=np.concatenate(MS), y=_cat(YS))


def _subset(data, n, seed):
    if n is None or n >= len(data["q"]):
        return data
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(data["q"]), n, replace=False)
    return {k: v[idx] for k, v in data.items()}


# ---------------------------------------------------------------------------
# losses
# ---------------------------------------------------------------------------
def make_stage1_loss(lam_rec: float = LAM_REC, lam_reg: float = LAM_REG):
    """Factory so the loss weights are baked in at trace time (jit-safe).

    NOTE (the central modelling result): a plain next-response JEPA is trained
    to predict an answer it cannot know -- the next model's idiosyncratic
    failure is independent noise.  The MSE-optimal state therefore discards
    that direction, and the discarded direction is exactly what a cascade needs
    in order to know when to escalate (see notebooks/01, probe on logit_id).
    The reconstruction term keeps the current answer recoverable from z, so the
    information survives the bottleneck.
    """
    def loss(tr, aux, qb, rb, mb, tb, gq, gr, gt):
        z = Mo.encode_state(tr["state"], qb, rb)
        zhat = Mo.transition(tr["trans"], z, tr["emb"][mb])
        zt = jax.lax.stop_gradient(Mo.encode_state(aux["tgt"], qb, tb))
        zg = Mo.goal_predict(tr["goal"], z)
        zgt = jax.lax.stop_gradient(Mo.encode_state(aux["tgt"], gq, gt))
        mse = jnp.mean((zhat - zt) ** 2) + jnp.mean((zg - zgt) ** 2)
        rec = Mo.state_recon(tr["rec"], z)
        mask = (jnp.abs(rb).sum(1) > 0).astype(jnp.float32)
        rec_loss = jnp.sum(mask * ((rec - rb) ** 2).mean(1)) / (mask.sum() + 1e-6)
        return (mse + lam_rec * rec_loss
                + lam_reg * (Mo.vicreg(z) + Mo.vicreg(zhat) + Mo.vicreg(zg)))
    return loss


@jax.jit
def _stage1_parts(tr, aux, qb, rb, mb, tb, gq, gr, gt):
    z = Mo.encode_state(tr["state"], qb, rb)
    zhat = Mo.transition(tr["trans"], z, tr["emb"][mb])
    zt = jax.lax.stop_gradient(Mo.encode_state(aux["tgt"], qb, tb))
    zg = Mo.goal_predict(tr["goal"], z)
    zgt = jax.lax.stop_gradient(Mo.encode_state(aux["tgt"], gq, gt))
    rec = Mo.state_recon(tr["rec"], z)
    mask = (jnp.abs(rb).sum(1) > 0).astype(jnp.float32)
    rl = jnp.sum(mask * ((rec - rb) ** 2).mean(1)) / (mask.sum() + 1e-6)
    return (jnp.mean((zhat - zt) ** 2), jnp.mean((zg - zgt) ** 2), rl)


def energy_loss(eh, aux, feats, target):
    return jnp.mean((Mo.mlp(eh, feats)[:, 0] - target) ** 2)


def qhead_loss(qh, aux, feats, y):
    return jnp.mean((jax.nn.sigmoid(Mo.mlp(qh, feats))[:, 0] - y) ** 2)


def dhead_loss(dh, aux, feats, y):
    return jnp.mean((Mo.mlp(dh, feats)[:, 0] - y) ** 2)


def route_loss(rh, aux, feats, y):
    return jnp.mean((jax.nn.sigmoid(Mo.mlp(rh, feats))[:, 0] - y) ** 2)


@jax.jit
def _ema(tgt, ctx):
    return jax.tree_util.tree_map(lambda t, c: TAU * t + (1 - TAU) * c, tgt, ctx)


# ---------------------------------------------------------------------------
# stage 1: self-supervised trajectory JEPA
# ---------------------------------------------------------------------------
def stage1_pretrain(model, q, R, ladder, epochs=20, bs=256, lr=2e-3, seed=0,
                    verbose=False, lam_rec=LAM_REC, lam_reg=LAM_REG,
                    zero_source_response=False):
    rows = build_transition_rows(q, R, ladder)
    if zero_source_response:
        # Query-only state config: keep response targets, remove answer evidence
        # from the state input (stage 1 is still self-supervised, no labels).
        rows["r"] = np.zeros_like(rows["r"])
        rows["gr"] = np.zeros_like(rows["gr"])
    tr = {k: model.P[k] for k in ("state", "trans", "goal", "emb", "rec")}
    aux, st = {"tgt": model.P["tgt"]}, adam_init(tr)
    loss_fn = make_stage1_loss(lam_rec=lam_rec, lam_reg=lam_reg)

    rng = np.random.default_rng(seed)
    hist = dict(loss=[], trans=[], goal=[], rec=[], std=[], rank=[])
    n = len(rows["q"])

    for ep in range(epochs):
        perm = rng.permutation(n)
        tot = 0.0
        nb = 0
        for i in range(0, n - bs + 1, bs):
            b = perm[i:i + bs]
            bg = rng.integers(0, len(rows["gq"]), len(b))
            batch = (jnp.asarray(rows["q"][b]), jnp.asarray(rows["r"][b]),
                     jnp.asarray(rows["m"][b]), jnp.asarray(rows["tgt"][b]),
                     jnp.asarray(rows["gq"][bg]), jnp.asarray(rows["gr"][bg]),
                     jnp.asarray(rows["gt"][bg]))
            tr, st, loss = _step(loss_fn, tr, st, aux, batch, lr, 1e-4)
            aux = {"tgt": _ema(aux["tgt"], tr["state"])}
            tot += float(loss)
            nb += 1
        # diagnostics on a fixed subsample of real stage-0 responses
        sub = min(2048, len(q))
        z = Mo.encode_state(tr["state"], jnp.asarray(q[:sub]), jnp.asarray(R[:sub, ladder[0]]))
        std, rank = Mo.latent_diagnostics(z)
        # held-in components (cheap, one batch)
        b = perm[:bs]
        # Clipped to the batch length so tiny external datasets do not create
        # goal-target shape mismatches.
        bg = rng.integers(0, len(rows["gq"]), len(b))
        te, ge, rl = _stage1_parts(tr, aux, jnp.asarray(rows["q"][b]), jnp.asarray(rows["r"][b]),
                                   jnp.asarray(rows["m"][b]), jnp.asarray(rows["tgt"][b]),
                                   jnp.asarray(rows["gq"][bg]), jnp.asarray(rows["gr"][bg]),
                                   jnp.asarray(rows["gt"][bg]))
        hist["loss"].append(tot / max(nb, 1))
        hist["trans"].append(float(te))
        hist["goal"].append(float(ge))
        hist["rec"].append(float(rl))
        hist["std"].append(std)
        hist["rank"].append(rank)
        if verbose:
            print(f"  ep {ep+1:02d}/{epochs}  loss {hist['loss'][-1]:.4f}  "
                  f"trans {te:.4f}  goal {ge:.4f}  rec {rl:.4f}  std {std:.3f}  rank {rank:.1f}",
                  flush=True)

    model.P = {**model.P, **tr, **aux}
    return hist


# ---------------------------------------------------------------------------
# stage 1b: energy
# ---------------------------------------------------------------------------
def fit_energy(model, q, R, ladder, steps=700, lr=2e-3, seed=0):
    rows = build_transition_rows(q, R, ladder)
    P = model.P
    z = np.asarray(Mo.encode_state(P["state"], jnp.asarray(rows["q"]), jnp.asarray(rows["r"])))
    zhat = np.asarray(Mo.transition(P["trans"], jnp.asarray(z), P["emb"][jnp.asarray(rows["m"])]))
    zt = np.asarray(Mo.encode_state(P["tgt"], jnp.asarray(rows["q"]), jnp.asarray(rows["tgt"])))
    err = ((zhat - zt) ** 2).mean(1)
    feats = np.concatenate([z, np.asarray(P["emb"])[rows["m"]]], 1).astype(np.float32)
    y = np.log(err + 1e-6).astype(np.float32)

    n = len(y)
    idx = np.random.default_rng(seed).permutation(n)
    cut = int(0.8 * n)
    tr_i, va_i = idx[:cut], idx[cut:]
    eh, v = fit_params_val(energy_loss, P["eh"], {}, (feats[tr_i], y[tr_i]),
                           (feats[va_i], y[va_i]), steps, min(256, cut), lr, 1e-4, seed)
    model.P = {**P, "eh": eh}
    pred = np.asarray(Mo.mlp(eh, jnp.asarray(feats[va_i])))[:, 0]
    corr = float(np.corrcoef(pred, y[va_i])[0, 1]) if len(va_i) > 2 else 0.0
    return dict(val_mse=float(v), log_err_corr=corr, mean_err=float(err.mean()))


# ---------------------------------------------------------------------------
# stage 2: heads
# ---------------------------------------------------------------------------
def _features(model, q, r):
    q = jnp.asarray(q)
    r = jnp.zeros((q.shape[0], model.d_r)) if r is None else jnp.asarray(r)
    return np.asarray(Mo.encode_state(model.P["state"], q, r))


def _emb_features(model, z, m):
    return np.concatenate([z, np.asarray(model.P["emb"])[m]], 1).astype(np.float32)


def _r2(y, p):
    y, p = np.asarray(y), np.asarray(p)
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - p) ** 2).sum() / max(ss, 1e-9))


def fit_quality_head(model, q, R, Q, ladder, n_labels=None, steps=800, lr=3e-3,
                     wd=1e-3, seed=0, subset_seed=0, val_frac=0.2):
    rows = _subset(build_quality_rows(q, R, Q, ladder), n_labels, subset_seed)
    feats = _features(model, rows["q"], rows["r"])
    y = rows["y"]
    n = len(y)
    idx = np.random.default_rng(seed + 7).permutation(n)
    cut = max(1, int((1 - val_frac) * n))
    tr_i, va_i = idx[:cut], idx[cut:]
    qh, v = fit_params_val(qhead_loss, model.P["qh"], {}, (feats[tr_i], y[tr_i]),
                           (feats[va_i], y[va_i]), steps, min(256, cut), lr, wd, seed)
    model.P = {**model.P, "qh": qh}
    pred = np.asarray(jax.nn.sigmoid(Mo.mlp(qh, jnp.asarray(feats[va_i]))))[:, 0]
    return dict(val_mse=float(v), val_r2=_r2(y[va_i], pred),
                val_mae=float(np.abs(pred - y[va_i]).mean()))


def fit_route_head(model, q, Q, ladder, n_labels=None, steps=800, lr=3e-3,
                   wd=1e-3, seed=0, subset_seed=0, val_frac=0.2):
    rows, _ = build_route_rows(q, Q, ladder)
    rows = _subset(rows, n_labels, subset_seed)
    z0 = _features(model, rows["q"], None)
    feats = _emb_features(model, z0, rows["m"])
    y = rows["y"]
    n = len(y)
    idx = np.random.default_rng(seed + 11).permutation(n)
    cut = max(1, int((1 - val_frac) * n))
    tr_i, va_i = idx[:cut], idx[cut:]
    rh, v = fit_params_val(route_loss, model.P["route"], {}, (feats[tr_i], y[tr_i]),
                           (feats[va_i], y[va_i]), steps, min(256, cut), lr, wd, seed)
    model.P = {**model.P, "route": rh}
    pred = np.asarray(jax.nn.sigmoid(Mo.mlp(rh, jnp.asarray(feats[va_i]))))[:, 0]
    return dict(val_mse=float(v), val_r2=_r2(y[va_i], pred))


def fit_delta_head(model, q, R, Q, ladder, n_labels=None, steps=900, lr=3e-3,
                   wd=1e-3, seed=0, subset_seed=0, val_frac=0.2):
    rows = _subset(build_delta_rows(q, R, Q, ladder), n_labels, subset_seed)
    za = _features(model, rows["q"], rows["r"])
    feats = _emb_features(model, za, rows["m"])
    y = rows["y"]
    n = len(y)
    idx = np.random.default_rng(seed + 13).permutation(n)
    cut = max(1, int((1 - val_frac) * n))
    tr_i, va_i = idx[:cut], idx[cut:]
    dh, v = fit_params_val(dhead_loss, model.P["dh"], {}, (feats[tr_i], y[tr_i]),
                           (feats[va_i], y[va_i]), steps, min(256, cut), lr, wd, seed)
    model.P = {**model.P, "dh": dh}
    pred = np.asarray(Mo.mlp(dh, jnp.asarray(feats[va_i])))[:, 0]
    return dict(val_mse=float(v), val_r2=_r2(y[va_i], pred),
                val_mae=float(np.abs(pred - y[va_i]).mean()))


# ---------------------------------------------------------------------------
# onboarding: one new embedding vector
# ---------------------------------------------------------------------------
def adapt_loss(par, aux, qk, zn, ygain):
    z = Mo.encode_state(aux["state"], qk, aux["r_prev"])
    e = jnp.broadcast_to(par["e"][None], (z.shape[0], par["e"].shape[0]))
    zhat = Mo.transition(aux["trans"], z, e)
    dq = Mo.delta_head(aux["dh"], z, e)
    return jnp.mean((zhat - zn) ** 2) + jnp.mean((dq - ygain) ** 2)


def fit_model_embedding(model, q_k, r_prev, r_new, q_prev, q_new, slot=None,
                        steps=500, lr=3e-2, seed=0):
    """Fit ONE embedding vector for a new model from k logged queries.

    The target latent comes from the frozen EMA target encoder; the quality-gain
    target comes from the logged judge scores of the predecessor and the new
    model.  Nothing else in the network is touched.

    slot=None appends the vector (new model id), otherwise the vector overwrites
    an existing row (used to onboard a held-out model into its reserved slot).
    """
    P = model.P
    zn = np.asarray(Mo.encode_state(P["tgt"], jnp.asarray(q_k), jnp.asarray(r_new)))
    aux = dict(state=P["state"], trans=P["trans"], dh=P["dh"], r_prev=jnp.asarray(r_prev))
    data = (jnp.asarray(q_k), jnp.asarray(zn), jnp.asarray(q_new - q_prev))
    par = fit_params(adapt_loss, {"e": P["emb"].mean(0)}, aux, data, steps, None, lr, 0.0, seed)

    new = model.clone()
    emb = np.asarray(P["emb"]).copy()
    if slot is None:
        emb = np.concatenate([emb, np.asarray(par["e"])[None]], 0)
        new.n_models = model.n_models + 1
    else:
        emb[slot] = np.asarray(par["e"])
    new.P = {**P, "emb": jnp.asarray(emb)}
    return new


def adapt_new_model(model, q_k, r_prev, r_new, q_prev, q_new, steps=500, lr=3e-2, seed=0):
    """Backwards-compatible wrapper: append a new model id."""
    return fit_model_embedding(model, q_k, r_prev, r_new, q_prev, q_new,
                               slot=None, steps=steps, lr=lr, seed=seed)
