"""
routerbench_gsm8k.py -- load RouterBench's GSM8K slice and recompute honest costs.

Only the two-model routing pair is used:

    SLM  mistralai/mistral-7b-chat     (0.20 / 0.20  $ per 1M in/out tokens)
    LLM  gpt-4-1106-preview            (10   / 30    $ per 1M in/out tokens)

RouterBench logs a fractional correctness score per model (mean of 4 graders),
so "accuracy" here is the mean of that score -- the same convention as the paper.
The logged ``<model>|total_cost`` is kept only as a cross-check: GPT-4's logged
value already matches real list prices with cl100k_base, while Mistral's is
understated because RouterBench counts its tokens with GPT's tokenizer.  We
therefore recompute both costs from the response text with each model's own
tokenizer and real prices.
"""
from __future__ import annotations

import ast
import os

import numpy as np
import pandas as pd

SLM = "mistralai/mistral-7b-chat"
LLM = "gpt-4-1106-preview"
ALT_LLM = "gpt-3.5-turbo-1106"

# $ per 1M tokens (input, output)
PRICES = {
    SLM: (0.20, 0.20),
    LLM: (10.0, 30.0),
    ALT_LLM: (1.0, 2.0),
}
GPT_MODELS = (LLM, ALT_LLM)

HERE = os.path.dirname(__file__)
DATA_DIR = os.path.join(HERE, "..", "data")
DEFAULT_DATA = os.path.join(DATA_DIR, "routerbench_5shot.pkl")
FALLBACK_DATA = os.path.join(DATA_DIR, "routerbench_0shot.pkl")
MISTRAL_TOK = os.path.join(DATA_DIR, "mistral_tokenizer.model.v1")


def as_list(x):
    """RouterBench stores prompt/response as a stringified list of strings."""
    if isinstance(x, list):
        return [str(s) for s in x]
    if isinstance(x, str) and x[:1] == "[" and x[-1:] == "]":
        try:
            v = ast.literal_eval(x)
            if isinstance(v, (list, tuple)):
                return [str(s) for s in v]
        except (ValueError, SyntaxError):
            pass
    return [str(x)]


def last_text(x):
    parts = as_list(x)
    return parts[-1] if parts else ""


class TokenCounters:
    """Lazy tokenizers so importing this module never pulls heavy deps."""

    def __init__(self, mistral_tok_path=MISTRAL_TOK):
        self._mistral = None
        self._mistral_path = mistral_tok_path
        self._tiktoken = None

    def count(self, text: str, model: str) -> int:
        if model == SLM:
            if self._mistral is None:
                from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
                tok = MistralTokenizer.from_file(self._mistral_path)
                self._mistral = tok.instruct_tokenizer.tokenizer
            return len(self._mistral.encode(text, bos=True, eos=False))
        if self._tiktoken is None:
            import tiktoken
            self._tiktoken = tiktoken.get_encoding("cl100k_base")
        return len(self._tiktoken.encode(text))

    def query_cost(self, row, model: str) -> float:
        cin, cout = PRICES[model]
        nin = sum(self.count(s, model) for s in as_list(row["prompt"]))
        nout = sum(self.count(s, model) for s in as_list(row[f"{model}|model_response"]))
        return (nin * cin + nout * cout) / 1e6


def load_gsm8k(path=DEFAULT_DATA, llm=LLM, n=None):
    """Return a dict of aligned numpy arrays for the GSM8K rows only."""
    requested = path
    path = os.path.abspath(path)
    if not os.path.exists(path) and os.path.abspath(requested) == os.path.abspath(DEFAULT_DATA) and os.path.exists(FALLBACK_DATA):
        # The full 5-shot RouterBench file is large and may be stored locally only.
        # Fall back to the 0-shot file when present so a fresh clone can still run.
        print(f"NOTE: {os.path.basename(DEFAULT_DATA)} not found; using {os.path.basename(FALLBACK_DATA)} instead.")
        path = os.path.abspath(FALLBACK_DATA)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"RouterBench dataset not found at {path}. "
            f"Place routerbench_5shot.pkl (preferred) or routerbench_0shot.pkl in {os.path.abspath(DATA_DIR)}."
        )
    df = pd.read_pickle(path)
    g = df[df["eval_name"].astype(str).str.startswith("grade-school-math")]
    g = g.reset_index(drop=True)
    if n is not None:
        g = g.iloc[:n].reset_index(drop=True)
    if "oracle_model_to_route_to" not in g.columns:
        raise ValueError("expected RouterBench column 'oracle_model_to_route_to'")

    counters = TokenCounters()
    cost_slm = np.array([counters.query_cost(r, SLM) for _, r in g.iterrows()], np.float64)
    cost_llm = np.array([counters.query_cost(r, llm) for _, r in g.iterrows()], np.float64)
    stored_slm = g[f"{SLM}|total_cost"].to_numpy(float)
    stored_llm = g[f"{llm}|total_cost"].to_numpy(float)

    return dict(
        path=path,
        llm=llm,
        n=len(g),
        sample_id=g["sample_id"].astype(str).to_numpy(),
        query_texts=[last_text(p) for p in g["prompt"]],
        slm_resp=[last_text(r) for r in g[f"{SLM}|model_response"]],
        llm_resp=[last_text(r) for r in g[f"{llm}|model_response"]],
        q_slm=g[SLM].to_numpy(float),
        q_llm=g[llm].to_numpy(float),
        cost_slm=cost_slm,
        cost_llm=cost_llm,
        stored_slm=stored_slm,
        stored_llm=stored_llm,
        oracle=g["oracle_model_to_route_to"].astype(str).to_numpy(),
    )


def setup_notes(d) -> str:
    """Provenance / sanity numbers printed and written alongside the results."""
    ratio_slm = d["cost_slm"].mean() / max(d["stored_slm"].mean(), 1e-12)
    ratio_llm = d["cost_llm"].mean() / max(d["stored_llm"].mean(), 1e-12)
    qs, ql = d["q_slm"], d["q_llm"]
    both = (qs >= 0.5) & (ql >= 0.5)
    saved = (qs >= 0.5) & (ql < 0.5)
    gained = (qs < 0.5) & (ql >= 0.5)
    return (
        f"dataset: {d['path']}  (eval_name starts with 'grade-school-math')\n"
        f"rows: {d['n']}   SLM: {SLM}   LLM: {d['llm']}\n"
        f"accuracy convention: mean fractional grader score (RouterBench)\n"
        f"mean accuracy: SLM {qs.mean():.4f}  LLM {ql.mean():.4f}\n"
        f"mean recomputed $/query: SLM {d['cost_slm'].mean():.6f}  "
        f"LLM {d['cost_llm'].mean():.6f}\n"
        f"cost cross-check (recomputed / stored): SLM {ratio_slm:.2f}x  "
        f"LLM {ratio_llm:.2f}x  (1.0 = no 10x scaling issue in this file)\n"
        f"label overlap: both correct {int(both.sum())}, "
        f"SLM correct & LLM wrong {int(saved.sum())}, "
        f"SLM wrong & LLM correct {int(gained.sum())}\n"
    )
