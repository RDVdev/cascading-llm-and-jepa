"""
routellm_baseline.py -- the ONLY external baseline: RouteLLM's BERT router.

The checkpoint (``routellm/bert_gpt4_augmented``) is downloaded locally, so no
network or API key is needed at run time.  RouteLLM returns a strong-model win
rate in [0, 1]; we threshold it to choose GPT-4 (escalate) or Mistral (stay),
and sweep the threshold to trace the cost-accuracy curve.

Important provenance: the BERT router was trained on RouteLLM's augmented
preference data for the **GPT-4 (strong) vs Mixtral (weak)** pair.  Here we
evaluate it on RouterBench's **GPT-4 vs Mistral** pair; it is a transferred
scorer, not a router trained on Mistral.  Nothing else about RouteLLM is used
-- no other baselines, no utility or regret.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENAI_API_KEY", "dummy")  # routellm imports an OpenAI client at import time

import numpy as np
import torch

from routellm.routers.routers import BERTRouter

DEFAULT_CKPT = os.path.join(os.path.dirname(__file__), "..", "data", "bert_gpt4_augmented")


def load_router(checkpoint=DEFAULT_CKPT):
    return BERTRouter(os.path.abspath(checkpoint))


def strong_win_rates(router, prompts, batch_size=64):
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
    esc = scores[:, None] >= th                      # (N, T)
    cost = np.where(esc, d["cost_llm"][:, None], d["cost_slm"][:, None]).mean(0)
    acc = np.where(esc, d["q_llm"][:, None], d["q_slm"][:, None]).mean(0)
    return cost, acc, esc.mean(0)
