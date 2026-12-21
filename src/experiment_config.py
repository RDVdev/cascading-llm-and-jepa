"""
experiment_config.py -- the single place to configure every experiment.

Edit `CONFIG` here, or override dotted fields from one notebook cell with
`apply_overrides`. Every dataset folder, notebook and `src/run_all.py` reads this
same object, so one change propagates everywhere.

Key configurable groups
-----------------------
* datasets       : which RouterBench pickle and eval_name selector to use
* jepa.encoders  : query/response encoders (tfidf_svd, tfidf_dense, hashing_svd,
                   char_tfidf_svd)
* jepa.answer_mode : slm (current cascade), none (query-only), llm (diagnostic)
* jepa.stage1_*  : self-supervised JEPA pretraining
* jepa.head_*    : labelled quality/delta heads and cross-fitting
* router         : RouteLLM checkpoint, batch size, threshold grid
* cost           : model prices and tokenizers
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import json
import re
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

SLM = "mistralai/mistral-7b-chat"
LLM = "gpt-4-1106-preview"
ALT_LLM = "gpt-3.5-turbo-1106"


def _p(path: str | Path) -> Path:
    return Path(path)


@dataclass
class EncoderConfig:
    """Offline, deterministic text -> vector configuration."""

    kind: str = "tfidf_svd"          # tfidf_svd | tfidf_dense | hashing_svd | char_tfidf_svd
    max_features: int = 8000
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 2
    n_components: int = 48
    seed: int = 0
    sublinear_tf: bool = True
    analyzer: str = "word"           # word | char | char_wb


@dataclass
class JEPAConfig:
    """All JEPA training choices, including encoders and answer/stage modes."""

    query_encoder: EncoderConfig = field(default_factory=EncoderConfig)
    response_encoder: EncoderConfig = field(default_factory=EncoderConfig)

    # slm: E(query, SLM answer) -- deployable cascade (current implementation)
    # none: E(query, zeros) -- query-only routing state
    # llm: E(query, LLM answer) -- diagnostic upper bound; leaks the LLM answer
    answer_mode: str = "slm"

    # stage1 always sees response text: it is self-supervised and uses no labels.
    stage1_use_answers: bool = True
    stage1_embed_models: bool = True

    d_lat: int = 64
    d_emb: int = 16
    hid: int = 128
    stage1_epochs: int = 12
    stage1_bs: int = 512
    stage1_lr: float = 2e-3
    lam_rec: float = 0.50
    lam_reg: float = 0.10
    stage1_seed: int = 0

    n_folds: int = 5
    head_steps: int = 650
    head_lr: float = 3e-3
    head_wd: float = 1e-3
    head_val_frac: float = 0.2
    head_seed: int = 0

    rank_method: str = "average"
    # score = rank / (n + score_denominator_offset); offset 1 => endpoints (0,1)
    score_denominator_offset: int = 1
    escalate_on_equal: bool = True


@dataclass
class RouterConfig:
    checkpoint: Path = DATA_DIR / "bert_gpt4_augmented"
    batch_size: int = 64
    threshold_start: float = 0.0
    threshold_end: float = 1.0
    n_thresholds: int = 21


@dataclass
class CostConfig:
    prices: dict[str, tuple[float, float]] = field(default_factory=lambda: {
        SLM: (0.20, 0.20), LLM: (10.0, 30.0), ALT_LLM: (1.0, 2.0),
    })
    tokenizer_kind: dict[str, str] = field(default_factory=lambda: {
        SLM: "mistral", LLM: "tiktoken", ALT_LLM: "tiktoken",
    })
    tokenizer_path: dict[str, Path] = field(default_factory=lambda: {
        SLM: DATA_DIR / "mistral_tokenizer.model.v1",
    })
    tiktoken_encoding: str = "cl100k_base"


@dataclass
class DatasetSpec:
    key: str
    title: str
    data_file: Path
    eval_names: tuple[str, ...] = ()
    eval_prefixes: tuple[str, ...] = ()
    eval_regex: str | None = None
    slm: str = SLM
    llm: str = LLM
    availability: str = "local"       # local | external
    notes: str = ""


def _dataset_specs() -> dict[str, DatasetSpec]:
    return {
        "gsm8k": DatasetSpec(
            key="gsm8k",
            title="RouterBench GSM8K",
            data_file=DATA_DIR / "routerbench_5shot.pkl",
            eval_names=("grade-school-math",),
            notes="5-shot paper setting; 7,450 rows.",
        ),
        "mmlu": DatasetSpec(
            key="mmlu",
            title="RouterBench MMLU (all subjects)",
            data_file=DATA_DIR / "routerbench_5shot.pkl",
            eval_prefixes=("mmlu-",),
            notes="All mmlu-* eval_names pooled; 14,042 rows in the 5-shot file.",
        ),
        "humaneval": DatasetSpec(
            key="humaneval",
            title="HumanEval (external exact dataset)",
            data_file=DATA_DIR / "routerbench_humaneval.pkl",
            eval_names=("humaneval",),
            eval_prefixes=("humaneval-",),
            availability="external",
            notes="The public RouterBench pickle has no humaneval rows. Supply a RouterBench-format pickle with eval_name == 'humaneval'.",
        ),
        "ifeval": DatasetSpec(
            key="ifeval",
            title="IFEval (external exact dataset)",
            data_file=DATA_DIR / "routerbench_ifeval.pkl",
            eval_names=("ifeval",),
            eval_prefixes=("ifeval-",),
            availability="external",
            notes="The public RouterBench pickle has no ifeval rows. Supply a RouterBench-format pickle with eval_name == 'ifeval'.",
        ),
        "creative_writing": DatasetSpec(
            key="creative_writing",
            title="Creative Writing (external exact dataset)",
            data_file=DATA_DIR / "routerbench_creative_writing.pkl",
            eval_names=("creative_writing", "creative-writing", "creative writing"),
            eval_prefixes=("creative_writing-", "creative-writing-"),
            availability="external",
            notes="The public RouterBench pickle has no creative-writing rows. Supply a RouterBench-format pickle with the exact eval_name above.",
        ),
    }


@dataclass
class ExperimentConfig:
    datasets: dict[str, DatasetSpec] = field(default_factory=_dataset_specs)
    active_dataset: str = "gsm8k"

    jepa: JEPAConfig = field(default_factory=JEPAConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    cost: CostConfig = field(default_factory=CostConfig)

    results_dir: Path = RESULTS_DIR
    data_dir: Path = DATA_DIR
    skip_missing_datasets: bool = True
    dataset_order: tuple[str, ...] = (
        "gsm8k", "mmlu", "humaneval", "ifeval", "creative_writing",
    )
    run_name: str = "aiq"

    def dataset(self, key: str | None = None) -> DatasetSpec:
        key = key or self.active_dataset
        if key not in self.datasets:
            raise KeyError(f"unknown dataset {key!r}; choose from {list(self.datasets)}")
        return self.datasets[key]

    def thresholds(self):
        import numpy as np
        return np.linspace(self.router.threshold_start, self.router.threshold_end,
                           self.router.n_thresholds)

    def to_dict(self) -> dict[str, Any]:
        def conv(x):
            if isinstance(x, Path):
                return str(x)
            if isinstance(x, dict):
                return {k: conv(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [conv(v) for v in x]
            return x
        return conv(asdict(self))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path


CONFIG = ExperimentConfig()


def apply_overrides(config: ExperimentConfig, overrides: dict[str, Any]) -> ExperimentConfig:
    """Set dotted fields, e.g. {'jepa.answer_mode': 'none'}.

    Works for dataclass attributes and dict keys, so both
    ``datasets.gsm8k.data_file`` and ``cost.prices`` are valid overrides.
    """
    def get(obj, key):
        if isinstance(obj, dict):
            if key not in obj:
                raise AttributeError(f"unknown config key {key!r}")
            return obj[key]
        if not hasattr(obj, key):
            raise AttributeError(f"unknown config field {key!r}")
        return getattr(obj, key)

    def set_(obj, key, value):
        if isinstance(obj, dict):
            obj[key] = value
        else:
            setattr(obj, key, value)

    for dotted, value in overrides.items():
        parts = dotted.split(".")
        obj = config
        for part in parts[:-1]:
            obj = get(obj, part)
        last = parts[-1]
        old = get(obj, last)
        if isinstance(old, Path):
            value = Path(value)
        set_(obj, last, value)
    return config


def selector_mask(spec: DatasetSpec, eval_names) -> "Any":
    """Boolean mask for exact names, prefixes and/or regex (numpy array)."""
    import numpy as np
    e = np.asarray([str(x) for x in eval_names])
    mask = np.zeros(len(e), dtype=bool)
    for name in spec.eval_names:
        mask |= e == name
    for prefix in spec.eval_prefixes:
        mask |= np.array([x.startswith(prefix) for x in e])
    if spec.eval_regex:
        rx = re.compile(spec.eval_regex)
        mask |= np.array([bool(rx.search(x)) for x in e])
    return mask
