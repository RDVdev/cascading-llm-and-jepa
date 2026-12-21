"""
jepa_pipeline.py -- configurable JEPA cascade scoring and threshold sweep.

All choices live in `experiment_config.JEPAConfig`: encoders, answer mode,
stage-1 pretraining, cross-fitted heads, rank normalisation and endpoint rule.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import KFold

import models as Mo
import train_jepa as T

from core.encoders import encode_texts
from experiment_config import JEPAConfig

LADDER = [0, 1]          # 0 = SLM, 1 = LLM
BACKBONE_KEYS = ("state", "tgt", "emb", "trans", "goal", "rec", "eh", "route")


def _head_response(R: np.ndarray, d_r: int, mode: str) -> np.ndarray:
    if mode == "slm":
        return R[:, 0, :]
    if mode == "none":
        return np.zeros((R.shape[0], d_r), np.float32)
    if mode == "llm":
        return R[:, 1, :]
    raise ValueError(f"unknown answer_mode {mode!r}; use 'slm', 'none' or 'llm'")


def build_escalation_scores(d, cfg: JEPAConfig, verbose: bool | None = None):
    """Fit JEPA (self-supervised on all rows) + leak-free OOF labelled heads."""
    verbose = cfg.stage1_epochs > 0 if verbose is None else verbose
    seed = cfg.head_seed

    q, q_info = encode_texts(d["query_texts"], cfg.query_encoder)
    # Preserve the original GSM8K behaviour (separate fits with equal output
    # dimensions). For short-label datasets where the two vocabularies give
    # different dimensions, refit jointly so r0/r1 share one response space.
    r0, r_info = encode_texts(d["slm_resp"], cfg.response_encoder)
    r1, r1_info = encode_texts(d["llm_resp"], cfg.response_encoder)
    if r0.shape[1] != r1.shape[1]:
        n = len(d["slm_resp"])
        r_both, r_info = encode_texts(
            list(d["slm_resp"]) + list(d["llm_resp"]), cfg.response_encoder
        )
        r0, r1 = r_both[:n], r_both[n:]
    R = np.stack([r0, r1], 1).astype(np.float32)            # (N, 2, d_r)
    Q = np.stack([d["q_slm"], d["q_llm"]], 1).astype(np.float32)

    base = Mo.CascadeWorldModel(
        n_models=2, d_q=q.shape[1], d_r=R.shape[-1],
        d_lat=cfg.d_lat, d_emb=cfg.d_emb, hid=cfg.hid, seed=seed,
    )
    hist = T.stage1_pretrain(
        base, q, R, LADDER,
        epochs=cfg.stage1_epochs, bs=cfg.stage1_bs, lr=cfg.stage1_lr,
        lam_rec=cfg.lam_rec, lam_reg=cfg.lam_reg, seed=cfg.stage1_seed,
        zero_source_response=not cfg.stage1_use_answers,
        verbose=verbose,
    )
    if verbose:
        print(f"  stage-1 final loss {hist['loss'][-1]:.4f}")

    head_r = _head_response(R, R.shape[-1], cfg.answer_mode)
    delta_oof = np.full(len(q), np.nan)
    folds = KFold(n_splits=cfg.n_folds, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(folds.split(q)):
        # Fresh heads per fold; copy only the self-supervised backbone.
        fold_model = Mo.CascadeWorldModel(
            n_models=2, d_q=q.shape[1], d_r=R.shape[-1],
            d_lat=cfg.d_lat, d_emb=cfg.d_emb, hid=cfg.hid, seed=seed,
        )
        for key in BACKBONE_KEYS:
            fold_model.P[key] = base.P[key]
        T.fit_quality_head(
            fold_model, q[tr], R[tr], Q[tr], LADDER,
            steps=cfg.head_steps, lr=cfg.head_lr, wd=cfg.head_wd,
            val_frac=cfg.head_val_frac, seed=seed + k,
        )
        T.fit_delta_head(
            fold_model, q[tr], R[tr], Q[tr], LADDER,
            steps=cfg.head_steps, lr=cfg.head_lr, wd=cfg.head_wd,
            val_frac=cfg.head_val_frac, seed=seed + k,
        )
        # m=1 is the strong (LLM) target whose accuracy gain we predict.
        delta_oof[te] = fold_model.delta(q[te], head_r[te], 1)

    if not np.isfinite(delta_oof).all():
        raise RuntimeError("JEPA cross-fitting produced non-finite scores")

    denom = len(delta_oof) + cfg.score_denominator_offset
    scores = rankdata(delta_oof, method=cfg.rank_method) / denom
    info = dict(
        stage1_loss=float(hist["loss"][-1]),
        query_encoder=q_info,
        response_encoder=r_info,
        answer_mode=cfg.answer_mode,
        stage1_use_answers=cfg.stage1_use_answers,
        d_text=q.shape[1],
        epochs=cfg.stage1_epochs,
        n_folds=cfg.n_folds,
    )
    return scores, info


def sweep(scores, d, thresholds, cfg: JEPAConfig):
    """Cascade: always pay for the SLM, then pay for the LLM only on escalate."""
    scores = np.asarray(scores, float)
    th = np.asarray(thresholds, float)[None, :]
    esc = (scores[:, None] >= th) if cfg.escalate_on_equal else (scores[:, None] > th)
    cost = (d["cost_slm"][:, None] + np.where(esc, d["cost_llm"][:, None], 0.0)).mean(0)
    acc = np.where(esc, d["q_llm"][:, None], d["q_slm"][:, None]).mean(0)
    return cost, acc, esc.mean(0)
