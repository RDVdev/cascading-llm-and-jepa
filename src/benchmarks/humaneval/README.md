# HumanEval implementation (exact dataset)

The public `withmartian/routerbench` pickle does **not** contain a `humaneval`
slice. We do not substitute MBPP or another proxy. Supply an exact HumanEval
RouterBench-format pickle at:

```
data/routerbench_humaneval.pkl
```

Required columns (same schema as `routerbench_5shot.pkl`):

- `sample_id`, `prompt`, `eval_name`, `oracle_model_to_route_to`
- `mistralai/mistral-7b-chat`, `gpt-4-1106-preview` — fractional correctness
  scores (mean grader score)
- `mistralai/mistral-7b-chat|model_response`, `gpt-4-1106-preview|model_response`
- `mistralai/mistral-7b-chat|total_cost`, `gpt-4-1106-preview|total_cost`

Set `eval_name` to `humaneval` (or `humaneval-*`). Prompts and responses may be
plain strings or stringified lists of strings.

```bash
python scripts/validate_external_data.py humaneval
python src/benchmarks/humaneval/run.py
# or: python notebooks/humaneval.ipynb
```

Outputs go to `results/humaneval/`. `python src/run_all.py` skips this dataset
with a clear message until the file exists.
