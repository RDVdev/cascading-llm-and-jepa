# AIQ table — RouterBench MMLU (all subjects)

dataset: RouterBench MMLU (all subjects) [mmlu]  C:\Users\devan\OneDrive - Research.iiit.ac.in - IIIT Hyderabad\Desktop\research\supply chain research\cascading-llm-and-jepa\data\routerbench_5shot.pkl
selector: names=() prefixes=('mmlu-',) regex=None
rows: 14042   SLM: mistralai/mistral-7b-chat   LLM: gpt-4-1106-preview
accuracy convention: mean fractional grader score (RouterBench)
mean accuracy: SLM 0.5227  LLM 0.8252
mean recomputed $/query: SLM 0.000199  LLM 0.008823
cost cross-check (recomputed / stored): SLM 1.13x  LLM 1.00x  (1.0 = no 10x scaling issue in this file)
RouteLLM checkpoint provenance: routellm/bert_gpt4_augmented was trained on GPT-4/Mixtral and is evaluated here on GPT-4/Mistral
JEPA config: query_encoder=tfidf_svd response_encoder=tfidf_svd answer_mode=slm stage1_epochs=12 n_folds=5
label overlap: both correct 6747, SLM correct & LLM wrong 593, SLM wrong & LLM correct 4840

## Config (single source: src/experiment_config.py)
- JEPA query encoder: `tfidf_svd` (dim=48, seed=0)
- JEPA response encoder: `tfidf_svd` (dim=48)
- answer_mode: `slm`; stage1_use_answers=True
- stage1: epochs=12, bs=512, lr=0.002, lam_rec=0.5, lam_reg=0.1
- heads: folds=5, steps=650, lr=0.003, wd=0.001, val_frac=0.2
- scores: rank/n+offset, offset=1, escalate_on_equal=True
- thresholds: 21 from 0.0 to 1.0

## AIQ (area under cost-accuracy Pareto frontier)

| method | AIQ | frontier points |
|---|---:|---:|
| RouteLLM | 0.7031 | 11 |
| JEPA cascade | 0.6906 | 21 |

## All thresholds

| method | threshold | cost $/query | cost (LLM=1) | accuracy | escalated |
|---|---:|---:|---:|---:|---:|
| RouteLLM | 0.000 | 0.008823 | 1.0000 | 0.8252 | 1.000 |
| RouteLLM | 0.050 | 0.008823 | 1.0000 | 0.8252 | 1.000 |
| RouteLLM | 0.100 | 0.008823 | 1.0000 | 0.8252 | 1.000 |
| RouteLLM | 0.150 | 0.008823 | 1.0000 | 0.8252 | 1.000 |
| RouteLLM | 0.200 | 0.008823 | 1.0000 | 0.8252 | 1.000 |
| RouteLLM | 0.250 | 0.008823 | 1.0000 | 0.8252 | 1.000 |
| RouteLLM | 0.300 | 0.008823 | 1.0000 | 0.8252 | 1.000 |
| RouteLLM | 0.350 | 0.008823 | 1.0000 | 0.8252 | 1.000 |
| RouteLLM | 0.400 | 0.008823 | 1.0000 | 0.8252 | 1.000 |
| RouteLLM | 0.450 | 0.008481 | 0.9612 | 0.8227 | 0.988 |
| RouteLLM | 0.500 | 0.008481 | 0.9612 | 0.8227 | 0.988 |
| RouteLLM | 0.550 | 0.006540 | 0.7412 | 0.7909 | 0.879 |
| RouteLLM | 0.600 | 0.005959 | 0.6753 | 0.7792 | 0.845 |
| RouteLLM | 0.650 | 0.005890 | 0.6675 | 0.7769 | 0.836 |
| RouteLLM | 0.700 | 0.005571 | 0.6314 | 0.7709 | 0.812 |
| RouteLLM | 0.750 | 0.004035 | 0.4573 | 0.7146 | 0.586 |
| RouteLLM | 0.800 | 0.001845 | 0.2092 | 0.5970 | 0.255 |
| RouteLLM | 0.850 | 0.001079 | 0.1223 | 0.5595 | 0.119 |
| RouteLLM | 0.900 | 0.000403 | 0.0456 | 0.5292 | 0.026 |
| RouteLLM | 0.950 | 0.000199 | 0.0225 | 0.5227 | 0.000 |
| RouteLLM | 1.000 | 0.000199 | 0.0225 | 0.5227 | 0.000 |
| JEPA cascade | 0.000 | 0.009022 | 1.0225 | 0.8252 | 1.000 |
| JEPA cascade | 0.050 | 0.008732 | 0.9896 | 0.8173 | 0.950 |
| JEPA cascade | 0.100 | 0.008432 | 0.9557 | 0.8074 | 0.900 |
| JEPA cascade | 0.150 | 0.007957 | 0.9018 | 0.7953 | 0.850 |
| JEPA cascade | 0.200 | 0.007469 | 0.8465 | 0.7831 | 0.800 |
| JEPA cascade | 0.250 | 0.007081 | 0.8025 | 0.7722 | 0.750 |
| JEPA cascade | 0.300 | 0.006612 | 0.7494 | 0.7594 | 0.700 |
| JEPA cascade | 0.350 | 0.006077 | 0.6887 | 0.7457 | 0.650 |
| JEPA cascade | 0.400 | 0.005713 | 0.6475 | 0.7323 | 0.600 |
| JEPA cascade | 0.450 | 0.005194 | 0.5887 | 0.7183 | 0.550 |
| JEPA cascade | 0.500 | 0.004631 | 0.5249 | 0.7042 | 0.500 |
| JEPA cascade | 0.550 | 0.003932 | 0.4457 | 0.6911 | 0.450 |
| JEPA cascade | 0.600 | 0.003275 | 0.3712 | 0.6765 | 0.400 |
| JEPA cascade | 0.650 | 0.002895 | 0.3281 | 0.6584 | 0.350 |
| JEPA cascade | 0.700 | 0.002485 | 0.2817 | 0.6426 | 0.300 |
| JEPA cascade | 0.750 | 0.002084 | 0.2362 | 0.6248 | 0.250 |
| JEPA cascade | 0.800 | 0.001750 | 0.1983 | 0.6065 | 0.200 |
| JEPA cascade | 0.850 | 0.001369 | 0.1552 | 0.5888 | 0.150 |
| JEPA cascade | 0.900 | 0.001019 | 0.1155 | 0.5685 | 0.100 |
| JEPA cascade | 0.950 | 0.000605 | 0.0686 | 0.5488 | 0.050 |
| JEPA cascade | 1.000 | 0.000199 | 0.0225 | 0.5227 | 0.000 |
