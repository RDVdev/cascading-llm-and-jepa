"""
routereval.py -- routers ported from the RouterEval benchmark.

Reference
---------
Ling et al., "RouterEval: A Comprehensive Benchmark for Routing LLMs to Explore
Model-level Scaling Up in LLMs", EMNLP 2025 (arXiv:2503.10657),
https://github.com/MilkThink-Lab/RouterEval

The upstream repository evaluates routing on text embeddings with torch and
RoBERTa encoders.  This repository has no text, only a query embedding `q`, so
the routers below are the vector-space core of the corresponding RouterEval
baselines:

    LinearRouter      Ridge / linear multi-label router  (MLPR_LinearR/linear)
    MLPRouter         MLP multi-label router             (MLPR_LinearR/FNN)
    KNNRouter         cosine k-nearest-neighbour router  (PRKnn-knn)
    ClusterRouter     KMeans cluster-mean router         (C-RoBERTa-cluster)
    A3MRouter         similarity-weighted kNN ensemble   (A3M-router)
    RORouter          r_o: always pick the best single model
    RandomRouter      random router baseline
    OracleRouter      true-quality upper bound

The text encoders (RoBERTa-MLC / C-RoBERTa) are replaced by the existing
query embedding.  That is a limitation of the offline adaptation, not a claim
that the text results reproduce.

`router_metrics` implements the three numbers RouterEval reports: mean chosen
quality `mu`, the fraction of the best-single-model quality `Vr`, and routing
entropy `Ep`.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors

import baselines as B
import data as D


# ---------------------------------------------------------------------------
# routers.  fit(q, Q_ladder) and predict(q) -> (N, K) predicted qualities.
# ---------------------------------------------------------------------------
class LinearRouter(B.RidgeRouter):
    """Linear multi-label router (RouterEval MLPR_LinearR/linear)."""
    name = "routereval-linear"


class MLPRouter(B.MLPRouter):
    """MLP multi-label router (RouterEval MLPR_LinearR/FNN)."""
    name = "routereval-mlp"


class KNNRouter:
    """Cosine kNN: average the neighbour correctness scores, pick the argmax.

    Mirrors RouterEval's PRKnn-knn: the neighbour labels are per-model scores,
    and the prediction is their mean over the k nearest training queries.
    """

    name = "routereval-knn"

    def __init__(self, k=5):
        self.k = int(k)

    def fit(self, q, Q):
        self.Q = np.asarray(Q, np.float64)
        self.nn = NearestNeighbors(n_neighbors=min(self.k, len(q)), metric="cosine")
        self.nn.fit(np.asarray(q, np.float64))
        return self

    def predict(self, q):
        _, idx = self.nn.kneighbors(np.asarray(q, np.float64))
        return self.Q[idx].mean(1)


class A3MRouter:
    """Similarity-weighted kNN ensemble (RouterEval A3M-router).

    RouterEval's A3M script retrieves the k most similar training queries and
    combines their per-model performance.  We use an inverse-distance weighted
    mean instead of a plain mean so the closest neighbours dominate.
    """

    name = "routereval-a3m"

    def __init__(self, k=5, temperature=0.1):
        self.k = int(k)
        self.temperature = float(temperature)

    def fit(self, q, Q):
        self.Q = np.asarray(Q, np.float64)
        self.nn = NearestNeighbors(n_neighbors=min(self.k, len(q)), metric="cosine")
        self.nn.fit(np.asarray(q, np.float64))
        return self

    def predict(self, q):
        dist, idx = self.nn.kneighbors(np.asarray(q, np.float64))
        # cosine distance in [0, 2]; convert to a smooth similarity weight
        w = np.exp(-dist / max(self.temperature, 1e-6))
        w = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
        return np.einsum("nk,nkm->nm", w, self.Q[idx])


class ClusterRouter:
    """KMeans on the query embedding; one mean quality vector per cluster.

    This is the vector-space analogue of RouterEval's C-RoBERTa-cluster: the
    cluster is formed on the query representation and every query in a cluster
    gets the cluster's mean model performance.
    """

    name = "routereval-cluster"

    def __init__(self, n_clusters=3, seed=0):
        self.n_clusters = int(n_clusters)
        self.seed = int(seed)

    def fit(self, q, Q):
        q = np.asarray(q, np.float64)
        k = max(1, min(self.n_clusters, len(q)))
        self.km = KMeans(n_clusters=k, n_init=10, random_state=self.seed).fit(q)
        lab = self.km.labels_
        self.cluster_Q = np.stack([np.asarray(Q, np.float64)[lab == c].mean(0)
                                   if np.any(lab == c) else np.asarray(Q, np.float64).mean(0)
                                   for c in range(k)], 0)
        return self

    def predict(self, q):
        lab = self.km.predict(np.asarray(q, np.float64))
        return self.cluster_Q[lab]


class RORouter:
    """r_o: pick the single model with the best mean training quality."""

    name = "routereval-r_o"

    def fit(self, q, Q):
        self.best = int(np.asarray(Q, np.float64).mean(0).argmax())
        self.K = np.asarray(Q).shape[1]
        return self

    def predict(self, q):
        out = np.zeros((len(q), self.K), np.float64)
        # A deterministic router puts all mass on one model.  A large finite score
        # (rather than one-hot) keeps `run_router`'s argmax well-defined and makes
        # the softmax routing entropy exactly zero.
        out[:, self.best] = 1e6
        return out


class RandomRouter:
    """Random scores; run_router then picks a random model per query."""

    name = "routereval-random"

    def __init__(self, seed=0):
        self.seed = int(seed)

    def fit(self, q, Q):
        self.K = np.asarray(Q).shape[1]
        return self

    def predict(self, q):
        return np.random.default_rng(self.seed).random((len(q), self.K))


class OracleRouter:
    """True-quality router (upper bound, never a competitor)."""

    name = "routereval-oracle"

    def __init__(self, Q):
        self.Q = np.asarray(Q, np.float64)

    def predict(self, q):
        return self.Q


# ---------------------------------------------------------------------------
# RouterEval metrics
# ---------------------------------------------------------------------------
def routing_entropy(Qhat) -> float:
    """Average Shannon entropy (base 2) of the per-query routing distribution.

    RouterEval's `Ep` is the entropy of the predicted model distribution.  We
    turn predicted qualities into a distribution with a softmax; Qhat columns
    are already in the same [0, 1] quality units.
    """
    z = np.asarray(Qhat, np.float64)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    p = p / np.maximum(p.sum(1, keepdims=True), 1e-12)
    ent = -(p * np.log2(np.maximum(p, 1e-12))).sum(1)
    return float(ent.mean())


def router_metrics(Qhat, data, ladder, lam=0.0, mu=0.0) -> dict:
    """RouterEval-style `mu`, `Vr`, `Ep` plus cost / utility.

    `mu` is the mean quality of the chosen model (RouterEval's mu), `Vr` is
    that quality divided by the best single model's mean quality, and `Ep` is
    the routing entropy.  The weights `lam` and `mu` are the same cost /
    latency weights used everywhere else in this repository.
    """
    lad = np.asarray(ladder)
    Qhat = np.asarray(Qhat, np.float64)
    c = np.asarray([D.COSTS[m] for m in lad], np.float64)
    l = np.asarray([D.LATENCIES[m] for m in lad], np.float64)
    choice_idx = np.argmax(Qhat - lam * c[None] - mu * l[None], 1)
    choice = lad[choice_idx]
    Q = np.asarray(data["Q"], np.float64)
    idx = np.arange(len(Q))
    quality = float(Q[idx, choice].mean())
    cost = float(c[choice_idx].mean())
    latency = float((data["lat"][idx, choice] if "lat" in data else l[choice_idx]).mean())
    utility = float((Q[idx, choice] - lam * c[choice_idx] - mu * l[choice_idx]).mean())
    best_single = float(max(Q[:, int(m)].mean() for m in lad))
    return dict(utility=utility, quality=quality, cost=cost, latency=latency,
                mu=quality, Vr=quality / max(best_single, 1e-9),
                Ep=routing_entropy(Qhat), best_single=best_single)


def choice_for_threshold(prob, cheap=0, fallback=3, theta=0.5):
    """HybridLLM routing: cheap when the sufficiency probability clears theta."""
    prob = np.asarray(prob, np.float64)
    return np.where(prob >= float(theta), int(cheap), int(fallback))


def entropy_of_binary(prob) -> float:
    p = np.clip(np.asarray(prob, np.float64), 1e-6, 1 - 1e-6)
    ent = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return float(ent.mean())
