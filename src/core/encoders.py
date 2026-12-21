"""
encoders.py -- offline, deterministic text encoders selected by config.

Supported kinds:
  tfidf_svd      word TF-IDF -> TruncatedSVD (current GSM8K default)
  tfidf_dense    word TF-IDF dense vectors
  hashing_svd    HashingVectorizer -> TruncatedSVD
  char_tfidf_svd character n-gram TF-IDF -> TruncatedSVD
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import (
    HashingVectorizer, TfidfVectorizer,
)

from experiment_config import EncoderConfig


def _clean(texts) -> list[str]:
    return [t if t else " " for t in texts]


def _tfidf_matrix(texts, cfg: EncoderConfig, analyzer: str):
    kwargs = dict(
        max_features=cfg.max_features,
        ngram_range=cfg.ngram_range,
        sublinear_tf=cfg.sublinear_tf,
        analyzer=analyzer,
        min_df=cfg.min_df,
    )
    for min_df in (cfg.min_df, 1):
        kwargs["min_df"] = min_df
        try:
            X = TfidfVectorizer(**kwargs).fit_transform(_clean(texts))
        except ValueError:
            continue
        # A single surviving term (short label answers like A/B/C/D) is not
        # enough for SVD. Prefer a richer character-ngram fallback.
        if X.shape[1] > 1:
            return X
    fallback = dict(kwargs, analyzer="char_wb", ngram_range=(2, 3), min_df=1)
    return TfidfVectorizer(**fallback).fit_transform(_clean(texts))


def encode_texts(texts, cfg: EncoderConfig):
    """Return (N, D) float32 features and an info dict."""
    kind = cfg.kind
    if kind in ("tfidf_svd", "char_tfidf_svd"):
        analyzer = "char_wb" if kind == "char_tfidf_svd" else cfg.analyzer
        X = _tfidf_matrix(texts, cfg, analyzer)
    elif kind == "tfidf_dense":
        X = _tfidf_matrix(texts, cfg, cfg.analyzer)
        arr = X.toarray().astype(np.float32)
        return arr, dict(kind=kind, dim=arr.shape[1], raw_features=X.shape[1])
    elif kind == "hashing_svd":
        X = HashingVectorizer(
            n_features=cfg.max_features,
            ngram_range=cfg.ngram_range,
            analyzer=cfg.analyzer,
            alternate_sign=False,
            norm="l2",
        ).fit_transform(_clean(texts))
    else:
        raise ValueError(f"unknown encoder kind {kind!r}")

    if X.shape[1] <= 1:
        # Degenerate vocabulary: keep the single raw feature; SVD cannot reduce it.
        arr = X.toarray().astype(np.float32)
        return arr, dict(kind=kind, dim=arr.shape[1], raw_features=X.shape[1])

    n_comp = min(cfg.n_components, min(X.shape) - 1, X.shape[1])
    n_comp = max(1, n_comp)
    if n_comp >= X.shape[1]:
        arr = X.toarray().astype(np.float32)
        return arr, dict(kind=kind, dim=arr.shape[1], raw_features=X.shape[1])
    Z = TruncatedSVD(n_components=n_comp, random_state=cfg.seed).fit_transform(X)
    return Z.astype(np.float32), dict(kind=kind, dim=n_comp, raw_features=X.shape[1])
