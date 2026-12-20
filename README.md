# JEPA cascade vs RouteLLM — RouterBench GSM8K (initial experiment)

A deliberately small comparison: **JEPA cascade** against **RouteLLM only**, on
RouterBench's GSM8K slice. Each method is run at every threshold it supports;
every run yields one `(cost, accuracy)` point. The cost–accuracy Pareto frontier
is plotted and **AIQ** (area under that frontier, cost normalised by LLM-only)
is the single reported metric. No utility, no regret, no other baselines.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/setup_data.py   # one-time download of the exact offline inputs
python src/run_aiq.py
```

Or run `notebooks/combined_src.ipynb`, which contains every `src/` file as one
cell per file and displays the AIQ tables and the Pareto figure inline.

`--data` selects a different RouterBench pickle, `--llm gpt-3.5-turbo-1106`
swaps the strong model, `--epochs` changes JEPA pretraining, and `--quick`
runs on the first 600 rows for a smoke test. The exact input files are
downloaded once by `scripts/setup_data.py` (see Setup); after that, the run is
fully offline.

### Clean-clone verification (2026-12-20)

A fresh clone without `data/routerbench_5shot.pkl` or router weights was
verified with:

```bash
pip install -r requirements.txt
python scripts/setup_data.py
python src/run_aiq.py
```

The clone run used all 7,450 GSM8K rows and produced AIQ **0.5352** (RouteLLM)
and **0.5423** (JEPA cascade). Its `results/aiq_table.csv` was byte-for-byte
identical to the committed table (SHA256
`1b549061bd6b9f18dfcf2771872e7de2d39a693673e8fa442b365e824c0713aa`), and the
markdown table and Pareto PNG matched apart from the dataset path recorded in
the header. This confirms the default command is reproducible from a clean
clone once the documented setup step is run.

## Outputs (the only two results)

- `results/aiq_table.csv` / `results/aiq_table.md` — every threshold for both
  methods with cost, accuracy and escalation rate, plus the AIQ summary.
- `results/cost_accuracy_pareto.png` — cost vs accuracy, all operating points
  and both Pareto frontiers.

`results/setup_notes.txt` records the data provenance and sanity checks.

## Setup

- **Data (exact 5-shot source):** The reported run uses
  `data/routerbench_5shot.pkl`, downloaded by `scripts/setup_data.py` from
  Hugging Face dataset `withmartian/routerbench`, file `routerbench_5shot.pkl`
  (SHA256 `fbd7d3d16fba2759a18fa0ad44409d3e0e92ba80d03d90827eed1a6d084c9ffe`).
  The script verifies the checksum; the default run requires this exact file and
  does not silently substitute the 0-shot pickle. The GSM8K slice is filtered to
  `eval_name` beginning `grade-school-math` -> 7,450 rows. The 5-shot file is
  used to match the paper's reported setting; although the 0-shot and 5-shot
  GSM8K rows are identical, only the 5-shot file is accepted by the default
  command. `data/routerbench_0shot.pkl` is tracked only as reference data.
- **Pair:** SLM `mistralai/mistral-7b-chat`, LLM `gpt-4-1106-preview`.
- **Accuracy:** mean fractional grader score (RouterBench convention), matching
  the paper's 0.411 / 0.658 figures.
- **Cost:** recomputed per query from `prompt` + `<model>|model_response` with
  each model's own tokenizer (Mistral SentencePiece, GPT `cl100k_base`) and real
  prices ($/1M in/out: 0.20/0.20, 10/30). The logged `total_cost` is kept only
  as a cross-check: in this file GPT-4 matches exactly (no 10x issue), Mistral
  is understated ~1.16x because RouterBench counts its tokens with GPT's
  tokenizer.
- **RouteLLM:** `scripts/setup_data.py` downloads the official
  `routellm/bert_gpt4_augmented` config, tokenizer and
  `model.safetensors` (SHA256
  `e2a92240bad1c7fb9befbf021a62fad5feb1e2a3990d53a28d160a39bb1cac7b`)
  into `data/bert_gpt4_augmented/`. The router scores each prompt; thresholds
  `0.0 .. 1.0` in 0.05 steps choose GPT-4 vs Mistral. Route to the LLM if
  win-rate >= threshold. **Model pair:** the BERT checkpoint was trained on
  RouteLLM's augmented preference data for **GPT-4 (strong) vs Mixtral
  (weak)**; this experiment evaluates it on RouterBench's **GPT-4 vs Mistral**
  pair. It is therefore a transferred scorer, not a router trained on Mistral.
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
