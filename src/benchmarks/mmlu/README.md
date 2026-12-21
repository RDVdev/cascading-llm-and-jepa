# MMLU implementation

Runs the JEPA cascade vs RouteLLM on all RouterBench `mmlu-*` eval_names pooled
together (14,042 rows in `routerbench_5shot.pkl`).

```bash
python scripts/setup_data.py
python src/benchmarks/mmlu/run.py
# or: python notebooks/mmlu.ipynb
```

To restrict subjects, change `datasets.mmlu.eval_prefixes` (or set
`eval_names`/`eval_regex`) in `src/experiment_config.py` or in the notebook
config cell. Outputs go to `results/mmlu/`.
