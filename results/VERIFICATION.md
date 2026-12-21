# Verification (2026-12-21)

## 1. Single configuration drives everything

- `src/experiment_config.py` is the single source of truth (`CONFIG`), with
  dotted overrides via `apply_overrides()`.
- Each of the five notebooks (`gsm8k`, `mmlu`, `humaneval`, `ifeval`,
  `creative_writing`) has one first code cell for all overrides.
- `src/run_all.py`, `src/run_aiq.py`, and `src/benchmarks/*/run.py` use the same
  `CONFIG`. `python src/run_all.py --print-config` prints the effective config.
- Verified all 30 Python files and all 6 notebooks parse/compile; each new
  notebook's config cell was executed successfully.
- Verified a JSON override actually changes a run (`jepa.answer_mode=none`,
  1 stage-1 epoch, 10 `head_steps`, 3 thresholds).

## 2. Full results generated with the final code

| benchmark | rows | RouteLLM AIQ | JEPA cascade AIQ | artifacts |
|---|---:|---:|---:|---|
| `gsm8k` | 7,450 | 0.5352 | 0.5425 | `results/gsm8k/`, plus legacy `results/aiq_table.*` |
| `mmlu` | 14,042 | 0.7031 | 0.6906 | `results/mmlu/` |
| `humaneval` | — | — | — | exact external pickle not supplied |
| `ifeval` | — | — | — | exact external pickle not supplied |
| `creative_writing` | — | — | — | exact external pickle not supplied |

Both completed tables have 42 rows (21 thresholds per method from `0.00` to
`1.00`). Endpoint checks:

- threshold `0.0`: escalated fraction `1.0` for both methods;
- threshold `1.0`: escalated fraction `0.0` for both methods.

`setup_notes.txt` records the RouteLLM model-pair provenance:
`bert_gpt4_augmented` was trained on **GPT-4/Mixtral** and is evaluated here on
**GPT-4/Mistral**. `config.json` records the exact effective config;
`jepa_info.json` records encoder dimensions, answer mode and stage-1 loss.

Logs: `results/gsm8k_final_run.log`, `results/mmlu_run.log`.

Known harmless shutdown message on Windows after artifacts are written:
`AttributeError: '_thread.RLock' object has no attribute '_recursion_count'` in
`multiprocess.resource_tracker`. It does not affect results.

## 3. External exact-dataset adapters

The public RouterBench pickle contains no `humaneval`, `ifeval`, or
creative-writing rows, so no proxy datasets were substituted. Each adapter was
smoke-tested end-to-end with a 40-row synthetic pickle using the exact
RouterBench schema and the configured `eval_name`:

- `src/benchmarks/humaneval/run.py` — completed;
- `src/benchmarks/ifeval/run.py` — completed;
- `src/benchmarks/creative_writing/run.py` — completed.

These smoke runs were written to a temporary directory and are **not** reported
as benchmark results. `scripts/validate_external_data.py` correctly reports a
missing file with the expected path and schema pointer.

## 4. Clean-clone reproducibility

A fresh clone was created from the current HEAD with all working-tree fixes
applied as a patch, then:

```bash
python scripts/setup_data.py
python src/run_all.py --quick --datasets gsm8k --overrides clean_compare.json
```

Setup downloaded and verified:

- `withmartian/routerbench::routerbench_5shot.pkl`, SHA256
  `fbd7d3d16fba2759a18fa0ad44409d3e0e92ba80d03d90827eed1a6d084c9ffe`;
- `routellm/bert_gpt4_augmented/model.safetensors`, SHA256
  `e2a92240bad1c7fb9befbf021a62fad5feb1e2a3990d53a28d160a39bb1cac7b`.

The clean-clone quick run matched the working-tree quick run byte-for-byte for
`aiq_table.csv`, `cost_accuracy_pareto.png` and `jepa_info.json`; the markdown
table matched apart from the dataset path header. AIQ was `0.5370` (RouteLLM)
and `0.5442` (JEPA cascade) in both. The clean clone also reported the expected
`SKIPPED (external file absent)` messages for all three external benchmarks.
