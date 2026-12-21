"""RouteLLM BERT router scoring, configured by RouterConfig."""
from __future__ import annotations

import os

os.environ.setdefault("OPENAI_API_KEY", "dummy")  # routellm imports an OpenAI client at import time

import numpy as np
import torch

from routellm.routers.routers import BERTRouter

from experiment_config import RouterConfig


def load_router(cfg: RouterConfig):
    return BERTRouter(str(cfg.checkpoint.resolve()))


def strong_win_rates(router, prompts, batch_size: int = 64):
    """Batched equivalent of BERTRouter.calculate_strong_win_rate."""
    out = []
    tok, model = router.tokenizer, router.model
    model.eval()
    for i in range(0, len(prompts), batch_size):
        batch = list(prompts[i:i + batch_size])
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            logits = model(**enc).logits.numpy()
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        out.append(1.0 - p[:, -2:].sum(axis=1))
    return np.concatenate(out).astype(np.float64)


def sweep(scores, d, thresholds):
    """(cost, accuracy, escalation_rate) for each decision threshold."""
    scores = np.asarray(scores, float)
    th = np.asarray(thresholds, float)[None, :]
    esc = scores[:, None] >= th
    cost = np.where(esc, d["cost_llm"][:, None], d["cost_slm"][:, None]).mean(0)
    acc = np.where(esc, d["q_llm"][:, None], d["q_slm"][:, None]).mean(0)
    return cost, acc, esc.mean(0)
