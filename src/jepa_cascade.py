"""
jepa_cascade.py -- JEPA world-model cascade on RouterBench GSM8K.

This is deliberately the *initial* JEPA experiment: it reuses the two existing
makers untouched -- ``models.CascadeWorldModel`` and ``train_jepa`` -- and adds
only the glue needed to run them on logged GSM8K data.

    z      = E(query, SLM answer)
    gain   = delta(z, e_LLM)          predicted accuracy gain from escalating

The escalation threshold is swept to trace cost against accuracy.  A cut-off
at 0 escalates everything; a high cut-off stops at the SLM.  Head predictions
are out-of-fold (5-fold cross-fitting), so no correctness label used to fit a
head is reused when evaluating that head.

No utility, no regret: the only score exported is the escalation propensity in
[0, 1] (empirical CDF of the learned gain).
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold
from scipy.stats import rankdata

import models as Mo
import train_jepa as T

from routerbench_gsm8k import SLM, LLM

LADDER = [0, 1]          # 0 = SLM (Mistral), 1 = LLM (GPT-4)
D_TEXT = 48


def text_features(texts, n_comp=D_TEXT, seed=0):
    """Offline, deterministic text -> vector map (no downloaded embeddings)."""
    vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2),
                          sublinear_tf=True, min_df=2)
    X = vec.fit_transform([t if t else " " for t in texts])
    n_comp = min(n_comp, min(X.shape) - 1)
    return TruncatedSVD(n_components=max(n_comp, 1), random_state=seed).fit_transform(X).astype(np.float32)


def build_escalation_scores(d, epochs=12, bs=512, n_folds=5, seed=0, verbose=False):
    """Fit JEPA on all rows (self-supervised) + cross-fitted heads; return scores."""
    q = text_features(d["query_texts"], seed=seed)
    r0 = text_features(d["slm_resp"], seed=seed)
    r1 = text_features(d["llm_resp"], seed=seed)
    R = np.stack([r0, r1], 1).astype(np.float32)           # (N, 2, d_r)
    Q = np.stack([d["q_slm"], d["q_llm"]], 1).astype(np.float32)

    # Stage 1 is self-supervised (no correctness labels), so it may use all rows.
    base = Mo.CascadeWorldModel(n_models=2, d_q=q.shape[1], d_r=R.shape[-1],
                                d_lat=64, d_emb=16, seed=seed)

    hist = T.stage1_pretrain(base, q, R, LADDER, epochs=epochs, bs=bs,
                             lr=2e-3, seed=seed, verbose=verbose)
    if verbose:
        print(f"  stage-1 final loss {hist['loss'][-1]:.4f}")

    delta_oof = np.full(len(q), np.nan)
    folds = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(folds.split(q)):
        # Fresh prediction heads per fold: copy the pretrained backbone, but do not
        # carry fitted head weights across folds (which would leak held-out labels).
        fold_model = Mo.CascadeWorldModel(n_models=2, d_q=q.shape[1], d_r=R.shape[-1],
                                          d_lat=64, d_emb=16, seed=seed)
        for key in ("state", "tgt", "emb", "trans", "goal", "rec", "eh", "route"):
            fold_model.P[key] = base.P[key]
        T.fit_quality_head(fold_model, q[tr], R[tr], Q[tr], LADDER,
                           steps=650, lr=3e-3, seed=seed + k)
        T.fit_delta_head(fold_model, q[tr], R[tr], Q[tr], LADDER,
                         steps=650, lr=3e-3, seed=seed + k)
        delta_oof[te] = fold_model.delta(q[te], R[te, 0, :], 1)

    if not np.isfinite(delta_oof).all():
        raise RuntimeError("JEPA cross-fitting produced non-finite scores")

    # Empirical CDF -> a threshold in [0, 1] with the same meaning as RouteLLM's.
    # Use (n+1) so scores lie in (0, 1), making threshold=1.0 escalate none and
    # threshold=0.0 escalate all (consistent with RouteLLM's >= threshold rule).
    scores = rankdata(delta_oof, method="average") / (len(delta_oof) + 1)
    info = dict(stage1_loss=float(hist["loss"][-1]), d_text=q.shape[1],
                epochs=epochs, n_folds=n_folds)
    return scores, info


def sweep(scores, d, thresholds):
    """Cascade: always pay for the SLM, then pay for the LLM only on escalate."""
    scores = np.asarray(scores, float)
    th = np.asarray(thresholds, float)[None, :]
    esc = scores[:, None] >= th
    cost = (d["cost_slm"][:, None] + np.where(esc, d["cost_llm"][:, None], 0.0)).mean(0)
    acc = np.where(esc, d["q_llm"][:, None], d["q_slm"][:, None]).mean(0)
    return cost, acc, esc.mean(0)
