# JEPA cascade vs RouteLLM — five benchmarks, one configurable implementation

A deliberately small comparison: **JEPA cascade** against **RouteLLM only**, run
separately on five benchmarks:

| key | benchmark | source | status |
|---|---|---|---|
| `gsm8k` | RouterBench GSM8K | `routerbench_5shot.pkl`, `eval_name=grade-school-math` | runs offline after setup |
| `mmlu` | RouterBench MMLU | all `mmlu-*` rows in `routerbench_5shot.pkl` | runs offline after setup |
| `humaneval` | HumanEval | exact external pickle | needs `data/routerbench_humaneval.pkl` |
| `ifeval` | IFEval | exact external pickle | needs `data/routerbench_ifeval.pkl` |
| `creative_writing` | Creative Writing | exact external pickle | needs `data/routerbench_creative_writing.pkl` |

For each benchmark, every threshold for both methods gives one `(cost, accuracy)`
point. The cost–accuracy Pareto frontier is plotted and **AIQ** (area under that
frontier, cost normalised by LLM-only) is the reported metric. No utility, no
regret, no other baselines. The three external benchmarks are **not** replaced
by proxies: HumanEval is not MBPP, IFEval is not MT-Bench, and creative writing
is not MT-Bench.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/setup_data.py       # exact 5-shot pickle + RouteLLM checkpoint
python src/run_all.py              # all five; external ones skipped if absent
```

Single benchmark:

```bash
python src/benchmarks/gsm8k/run.py
python src/benchmarks/mmlu/run.py
python src/benchmarks/humaneval/run.py                 # after supplying its pickle
python src/run_aiq.py                                  # legacy GSM8K command
```

The canonical single-benchmark path is `src/benchmarks/<key>/run.py`. The older
`src/run_aiq.py` command still works: it now uses the same configurable core,
writes `results/gsm8k/`, and also copies the artifacts into `results/` for
backwards compatibility.

Or open one of the five notebooks:

```text
notebooks/gsm8k.ipynb
notebooks/mmlu.ipynb
notebooks/humaneval.ipynb
notebooks/ifeval.ipynb
notebooks/creative_writing.ipynb
```

Each notebook has **one first code cell** for configuration. Change any value
there, run all cells, and both the notebook and the `src/` entry points use the
new configuration.

## One config file / one cell

Everything configurable lives in `src/experiment_config.py` as `CONFIG`:

- **dataset selector**: data file, exact `eval_names`, `eval_prefixes`, regex,
  SLM/LLM names, model pair;
- **JEPA encoders**: `query_encoder` and `response_encoder` with `kind`
  (`tfidf_svd`, `tfidf_dense`, `hashing_svd`, `char_tfidf_svd`), dimensions,
  n-grams, `min_df`, seed;
- **what the model sees**: `answer_mode`
  - `slm` — `E(query, SLM answer)`: the deployable cascade (default),
  - `none` — `E(query, zeros)`: query-only routing state,
  - `llm` — `E(query, LLM answer)`: diagnostic upper bound; leaks the strong
    answer and is not deployable;
  - `stage1_use_answers` controls whether self-supervised stage 1 sees response
    text (it still uses no correctness labels);
- **JEPA training**: latent/embedding/hidden sizes, stage-1 epochs, batch size,
  learning rate, reconstruction and VICReg weights, seed;
- **labelled heads**: fold count, steps, learning rate, weight decay,
  validation fraction, seed, and fresh-head-per-fold cross-fitting;
- **score/threshold**: rank method, `(n + offset)` normalisation (offset `1`
  keeps scores in `(0, 1)` so threshold `1.0` escalates none), and the
  `>= threshold` rule;
- **RouteLLM**: checkpoint, batch size, threshold grid;
- **cost**: prices and per-model tokenizers;
- **run control**: results directory, skip-missing flag, dataset order.

The notebook cell applies dotted overrides with `apply_overrides`:

```python
OVERRIDES = {
    "jepa.answer_mode": "none",
    "jepa.query_encoder.kind": "char_tfidf_svd",
    "jepa.stage1_epochs": 6,
    "jepa.n_folds": 5,
    "router.n_thresholds": 11,
}
cfg = apply_overrides(deepcopy(CONFIG), OVERRIDES)
```

Equivalent from the command line:

```bash
python src/run_all.py --overrides overrides.json
python src/run_all.py --datasets gsm8k mmlu --quick
python src/run_all.py --print-config
```

## Five implementations

Each folder has its own runnable implementation and README:

```text
src/benchmarks/gsm8k/{run.py,README.md}
src/benchmarks/mmlu/{run.py,README.md}
src/benchmarks/humaneval/{run.py,README.md}
src/benchmarks/ifeval/{run.py,README.md}
src/benchmarks/creative_writing/{run.py,README.md}
```

`src/core/` holds the shared, configurable implementation: `encoders.py`,
`routerbench_data.py`, `jepa_pipeline.py`, `routellm_pipeline.py`, `aiq.py`,
`runner.py`. `src/train_jepa.py` gained only two optional config arguments
(`lam_reg`, `zero_source_response`); the model definition and training logic are
otherwise unchanged.

## Exact external datasets

The public `withmartian/routerbench` pickle has GSM8K, all MMLU subjects, MBPP,
MT-Bench, etc., but **no** `humaneval`, `ifeval`, or creative-writing rows. For
those three, supply a RouterBench-format pickle at:

```text
data/routerbench_humaneval.pkl
data/routerbench_ifeval.pkl
data/routerbench_creative_writing.pkl
```

Required columns: `sample_id`, `prompt`, `eval_name`,
`oracle_model_to_route_to`, the two model score columns
(`mistralai/mistral-7b-chat`, `gpt-4-1106-preview`), and
`<model>|model_response` / `<model>|total_cost` for both. Prompts and responses
may be strings or stringified lists of strings. Expected `eval_name` values are
listed in `src/experiment_config.py` and each benchmark README. Validate a file
before running:

```bash
python scripts/validate_external_data.py humaneval
python scripts/validate_external_data.py ifeval --path my_file.pkl
```

If a different model pair is used in an external file, override
`datasets.<key>.llm`, `cost.prices` and `cost.tokenizer_path` in the config.

## Outputs

```text
results/gsm8k/{aiq_table.csv,aiq_table.md,cost_accuracy_pareto.png,setup_notes.txt,config.json,jepa_info.json}
results/mmlu/...
results/humaneval/...   # after the external pickle is supplied
results/ifeval/...
results/creative_writing/...
```

`setup_notes.txt` records provenance, selector, row count, model pair, cost
cross-check, config summary and label overlap. `config.json` records the exact
effective configuration used. The historical `results/aiq_table.*` paths remain
as GSM8K copies written by `python src/run_aiq.py`.

### Current results

| benchmark | rows | RouteLLM AIQ | JEPA cascade AIQ |
|---|---:|---:|---:|
| GSM8K | 7,450 | 0.5352 | 0.5425 |
| MMLU | 14,042 | 0.7031 | 0.6906 |
| HumanEval | external pickle required | — | — |
| IFEval | external pickle required | — | — |
| Creative Writing | external pickle required | — | — |

## Setup and provenance

- **Exact 5-shot data:** `scripts/setup_data.py` downloads
  `withmartian/routerbench::routerbench_5shot.pkl` and verifies SHA256
  `fbd7d3d16fba2759a18fa0ad44409d3e0e92ba80d03d90827eed1a6d084c9ffe`. The GSM8K
  selector is `eval_name=grade-school-math` (7,450 rows); MMLU pools all
  `mmlu-*` rows (14,042 rows). The default run does not silently substitute the
  0-shot pickle. `data/routerbench_0shot.pkl` is tracked only as reference data.
- **Router checkpoint:** the same script downloads official
  `routellm/bert_gpt4_augmented` config/tokenizer/weights into
  `data/bert_gpt4_augmented/`; `model.safetensors` SHA256 is
  `e2a92240bad1c7fb9befbf021a62fad5feb1e2a3990d53a28d160a39bb1cac7b`.
- **Pair:** SLM `mistralai/mistral-7b-chat`, LLM `gpt-4-1106-preview`.
  RouteLLM's BERT checkpoint was **trained on GPT-4/Mixtral** and is
  **evaluated here on GPT-4/Mistral**: it is a transferred scorer, not a router
  trained on Mistral.
- **Accuracy:** mean fractional grader score (RouterBench convention).
- **Cost:** recomputed from `prompt` + `<model>|model_response` with each
  model's own tokenizer (Mistral SentencePiece, GPT `cl100k_base`) and real
  prices ($/1M in/out: 0.20/0.20, 10/30). Logged `total_cost` is kept only as a
  cross-check.
- **JEPA:** stage 1 is self-supervised on all rows; quality/delta heads are
  cross-fitted with a fresh head per fold. Each fold's head sees only that
  fold's training labels and scores only held-out rows.

## Verification status

See `results/VERIFICATION.md` for the clean-clone setup test, full run outputs,
endpoint checks and external-dataset status.
