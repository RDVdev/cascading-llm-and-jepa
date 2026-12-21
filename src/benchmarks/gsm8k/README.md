# GSM8K implementation

Runs the JEPA cascade vs RouteLLM on RouterBench's `grade-school-math` slice
(7,450 rows in `routerbench_5shot.pkl`).

```bash
python scripts/setup_data.py
python src/benchmarks/gsm8k/run.py
# or: python notebooks/gsm8k.ipynb
```

All configuration is in `src/experiment_config.py`. The notebook's first code
cell applies overrides to the same `CONFIG` object; no modelling code is edited
here. Outputs go to `results/gsm8k/`.
