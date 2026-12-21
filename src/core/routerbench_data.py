"""
routerbench_data.py -- generic RouterBench loader and honest cost recompute.

One loader for all five dataset folders. The eval_name selector, model pair,
data file and tokenizers come from `experiment_config.CONFIG`, not hard-coded.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_config import CostConfig, DatasetSpec, selector_mask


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
    """Lazy, model-specific tokenizers configured in CostConfig."""

    def __init__(self, cfg: CostConfig):
        self.cfg = cfg
        self._mistral = {}
        self._tiktoken = None

    def count(self, text: str, model: str) -> int:
        kind = self.cfg.tokenizer_kind.get(model, "tiktoken")
        if kind == "mistral":
            if model not in self._mistral:
                from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
                tok = MistralTokenizer.from_file(str(self.cfg.tokenizer_path[model]))
                self._mistral[model] = tok.instruct_tokenizer.tokenizer
            return len(self._mistral[model].encode(text, bos=True, eos=False))
        if kind == "tiktoken":
            if self._tiktoken is None:
                import tiktoken
                self._tiktoken = tiktoken.get_encoding(self.cfg.tiktoken_encoding)
            return len(self._tiktoken.encode(text))
        if kind == "chars":
            return len(text)
        raise ValueError(f"unknown tokenizer kind {kind!r} for model {model!r}")

    def query_cost(self, row, model: str) -> float:
        cin, cout = self.cfg.prices[model]
        nin = sum(self.count(s, model) for s in as_list(row["prompt"]))
        nout = sum(self.count(s, model) for s in as_list(row[f"{model}|model_response"]))
        return (nin * cin + nout * cout) / 1e6


def resolve_path(spec: DatasetSpec, data_dir: Path | str) -> Path:
    p = Path(spec.data_file)
    if not p.is_absolute():
        p = Path(data_dir) / p
    return p.resolve()


def load_dataset(spec: DatasetSpec, cost_cfg: CostConfig, data_dir: Path | str,
                 n: int | None = None):
    """Return aligned arrays for the rows selected by the dataset spec."""
    path = resolve_path(spec, data_dir)
    if not path.exists():
        hint = (
            f" Supply a RouterBench-format pickle at {path} (see README)."
            if spec.availability == "external" else
            " Run `python scripts/setup_data.py` first."
        )
        raise FileNotFoundError(f"dataset file not found: {path}.{hint}")
    df = pd.read_pickle(path)
    if "eval_name" not in df.columns:
        raise ValueError(f"{path} has no 'eval_name' column")
    mask = selector_mask(spec, df["eval_name"].to_numpy())
    g = df[mask].reset_index(drop=True)
    if n is not None:
        g = g.iloc[:n].reset_index(drop=True)
    if g.empty:
        sample = sorted({str(x) for x in df["eval_name"].astype(str).unique()})[:25]
        raise ValueError(
            f"no rows matched selector for {spec.key!r} in {path}. "
            f"Expected names={spec.eval_names}, prefixes={spec.eval_prefixes}, regex={spec.eval_regex!r}. "
            f"Available eval_name samples: {sample}"
        )

    required = [
        "sample_id", "prompt", "oracle_model_to_route_to",
        spec.slm, spec.llm,
        f"{spec.slm}|model_response", f"{spec.llm}|model_response",
        f"{spec.slm}|total_cost", f"{spec.llm}|total_cost",
    ]
    missing = [c for c in required if c not in g.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    counters = TokenCounters(cost_cfg)
    cost_slm = np.array([counters.query_cost(r, spec.slm) for _, r in g.iterrows()], np.float64)
    cost_llm = np.array([counters.query_cost(r, spec.llm) for _, r in g.iterrows()], np.float64)

    return dict(
        key=spec.key,
        title=spec.title,
        availability=spec.availability,
        notes=spec.notes,
        path=str(path),
        slm=spec.slm,
        llm=spec.llm,
        n=len(g),
        sample_id=g["sample_id"].astype(str).to_numpy(),
        query_texts=[last_text(p) for p in g["prompt"]],
        slm_resp=[last_text(r) for r in g[f"{spec.slm}|model_response"]],
        llm_resp=[last_text(r) for r in g[f"{spec.llm}|model_response"]],
        q_slm=g[spec.slm].to_numpy(float),
        q_llm=g[spec.llm].to_numpy(float),
        cost_slm=cost_slm,
        cost_llm=cost_llm,
        stored_slm=g[f"{spec.slm}|total_cost"].to_numpy(float),
        stored_llm=g[f"{spec.llm}|total_cost"].to_numpy(float),
        oracle=g["oracle_model_to_route_to"].astype(str).to_numpy(),
    )


def setup_notes(d, config) -> str:
    """Provenance and sanity numbers written with the results."""
    ratio_slm = d["cost_slm"].mean() / max(d["stored_slm"].mean(), 1e-12)
    ratio_llm = d["cost_llm"].mean() / max(d["stored_llm"].mean(), 1e-12)
    qs, ql = d["q_slm"], d["q_llm"]
    both = (qs >= 0.5) & (ql >= 0.5)
    saved = (qs >= 0.5) & (ql < 0.5)
    gained = (qs < 0.5) & (ql >= 0.5)
    j = config.jepa
    return (
        f"dataset: {d['title']} [{d['key']}]  {d['path']}\n"
        f"selector: names={config.dataset(d['key']).eval_names} "
        f"prefixes={config.dataset(d['key']).eval_prefixes} "
        f"regex={config.dataset(d['key']).eval_regex!r}\n"
        f"rows: {d['n']}   SLM: {d['slm']}   LLM: {d['llm']}\n"
        f"accuracy convention: mean fractional grader score (RouterBench)\n"
        f"mean accuracy: SLM {qs.mean():.4f}  LLM {ql.mean():.4f}\n"
        f"mean recomputed $/query: SLM {d['cost_slm'].mean():.6f}  "
        f"LLM {d['cost_llm'].mean():.6f}\n"
        f"cost cross-check (recomputed / stored): SLM {ratio_slm:.2f}x  "
        f"LLM {ratio_llm:.2f}x  (1.0 = no 10x scaling issue in this file)\n"
        "RouteLLM checkpoint provenance: routellm/bert_gpt4_augmented was trained "
        "on GPT-4/Mixtral and is evaluated here on GPT-4/Mistral\n"
        f"JEPA config: query_encoder={j.query_encoder.kind} "
        f"response_encoder={j.response_encoder.kind} "
        f"answer_mode={j.answer_mode} stage1_epochs={j.stage1_epochs} "
        f"n_folds={j.n_folds}\n"
        f"label overlap: both correct {int(both.sum())}, "
        f"SLM correct & LLM wrong {int(saved.sum())}, "
        f"SLM wrong & LLM correct {int(gained.sum())}\n"
    )
