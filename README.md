# JEPA cascade vs RouteLLM — RouterBench GSM8K (initial experiment)

A deliberately small comparison: **JEPA cascade** against **RouteLLM only**, on
RouterBench's GSM8K slice. Each method is run at every threshold it supports;
every run yields one `(cost, accuracy)` point. The cost–accuracy Pareto frontier
is plotted and **AIQ** (area under that frontier, cost normalised by LLM-only)
is the single reported metric. No utility, no regret, no other baselines.

## Reproduce

```bash
pip install -r requirements.txt
python src/run_aiq.py
```

Or run `notebooks/combined_src.ipynb`, which contains every `src/` file as one
cell per file and displays the AIQ tables and the Pareto figure inline.

`--data` selects a different RouterBench pickle, `--llm gpt-3.5-turbo-1106`
swaps the strong model, `--epochs` changes JEPA pretraining, and `--quick`
runs on the first 600 rows for a smoke test. The large data files and router
checkpoints live in `data/` locally and are gitignored; place them there before
running (see Setup). Once present, the run is fully offline.

## Outputs (the only two results)

- `results/aiq_table.csv` / `results/aiq_table.md` — every threshold for both
  methods with cost, accuracy and escalation rate, plus the AIQ summary.
- `results/cost_accuracy_pareto.png` — cost vs accuracy, all operating points
  and both Pareto frontiers.

`results/setup_notes.txt` records the data provenance and sanity checks.

## Setup

- **Data:** The reported run uses `data/routerbench_5shot.pkl` (Hugging Face
  `withmartian/routerbench`), filtered to `eval_name` beginning
  `grade-school-math` -> 7,450 rows. The 0-shot and 5-shot RouterBench files
  contain identical GSM8K rows; the 5-shot file is used to match the paper's
  reported setting. The 5-shot pickle is not committed because of size; place it
  in `data/` to reproduce the reported artifacts exactly. If it is missing,
  `run_aiq.py` falls back to `data/routerbench_0shot.pkl` when available and
  prints a note.
- **Pair:** SLM `mistralai/mistral-7b-chat`, LLM `gpt-4-1106-preview`.
- **Accuracy:** mean fractional grader score (RouterBench convention), matching
  the paper's 0.411 / 0.658 figures.
- **Cost:** recomputed per query from `prompt` + `<model>|model_response` with
  each model's own tokenizer (Mistral SentencePiece, GPT `cl100k_base`) and real
  prices ($/1M in/out: 0.20/0.20, 10/30). The logged `total_cost` is kept only
  as a cross-check: in this file GPT-4 matches exactly (no 10x issue), Mistral
  is understated ~1.16x because RouterBench counts its tokens with GPT's
  tokenizer.
- **RouteLLM:** the official `bert_gpt4_augmented` router checkpoint is expected
  under `data/bert_gpt4_augmented/` (config/tokenizer files are tracked; large
  weights may need to be present locally). The router scores each prompt;
  thresholds `0.0 .. 1.0` in 0.05 steps choose GPT-4 vs Mistral. Route to the
  LLM if win-rate >= threshold.
- **JEPA:** the original `models.py` + `train_jepa.py` are kept unchanged.
  Offline TF-IDF/SVD features represent query and answers; stage-1 JEPA is
  self-supervised on all rows (no correctness labels), then quality/delta heads
  are fitted with 5-fold cross-fitting. For each fold the prediction heads are
  freshly initialized and trained only on that fold's training split, then used
  to score the held-out split. The learned gain from escalating to the LLM is
  ranked to `(0, 1)` and swept over the same thresholds, so threshold `1.0`
  escalates none and threshold `0.0` escalates all. The cascade always pays for
  the SLM and pays for the LLM only on escalation.

## Code layout

Kept from the initial JEPA work: `src/models.py`, `src/train_jepa.py`,
`src/cascade.py` (plus `src/data.py` reduced to a constants stub).

New minimal path: `src/routerbench_gsm8k.py` (loader + cost recompute),
`src/routellm_baseline.py`, `src/jepa_cascade.py`, `src/aiq.py`,
`src/run_aiq.py`. The earlier C1–C10 synthetic benchmark, notebooks and
multi-baseline reporting were removed.
