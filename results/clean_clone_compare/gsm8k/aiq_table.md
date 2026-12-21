# AIQ table — RouterBench GSM8K

dataset: RouterBench GSM8K [gsm8k]  C:\Users\devan\OneDrive - Research.iiit.ac.in - IIIT Hyderabad\Desktop\research\supply chain research\cascading-llm-and-jepa\data\routerbench_5shot.pkl
selector: names=('grade-school-math',) prefixes=() regex=None
rows: 600   SLM: mistralai/mistral-7b-chat   LLM: gpt-4-1106-preview
accuracy convention: mean fractional grader score (RouterBench)
mean accuracy: SLM 0.4163  LLM 0.6592
mean recomputed $/query: SLM 0.000106  LLM 0.008458
cost cross-check (recomputed / stored): SLM 1.16x  LLM 1.00x  (1.0 = no 10x scaling issue in this file)
RouteLLM checkpoint provenance: routellm/bert_gpt4_augmented was trained on GPT-4/Mixtral and is evaluated here on GPT-4/Mistral
JEPA config: query_encoder=tfidf_svd response_encoder=tfidf_svd answer_mode=slm stage1_epochs=12 n_folds=5
label overlap: both correct 220, SLM correct & LLM wrong 2, SLM wrong & LLM correct 351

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
| RouteLLM | 0.5370 | 13 |
| JEPA cascade | 0.5442 | 21 |

## All thresholds

| method | threshold | cost $/query | cost (LLM=1) | accuracy | escalated |
|---|---:|---:|---:|---:|---:|
| RouteLLM | 0.000 | 0.008458 | 1.0000 | 0.6592 | 1.000 |
| RouteLLM | 0.050 | 0.008458 | 1.0000 | 0.6592 | 1.000 |
| RouteLLM | 0.100 | 0.008458 | 1.0000 | 0.6592 | 1.000 |
| RouteLLM | 0.150 | 0.008458 | 1.0000 | 0.6592 | 1.000 |
| RouteLLM | 0.200 | 0.008458 | 1.0000 | 0.6592 | 1.000 |
| RouteLLM | 0.250 | 0.008458 | 1.0000 | 0.6592 | 1.000 |
| RouteLLM | 0.300 | 0.008446 | 0.9985 | 0.6587 | 0.998 |
| RouteLLM | 0.350 | 0.008409 | 0.9942 | 0.6579 | 0.993 |
| RouteLLM | 0.400 | 0.008018 | 0.9480 | 0.6450 | 0.945 |
| RouteLLM | 0.450 | 0.006995 | 0.8270 | 0.6088 | 0.823 |
| RouteLLM | 0.500 | 0.004990 | 0.5899 | 0.5621 | 0.582 |
| RouteLLM | 0.550 | 0.002883 | 0.3408 | 0.5046 | 0.322 |
| RouteLLM | 0.600 | 0.001241 | 0.1468 | 0.4483 | 0.130 |
| RouteLLM | 0.650 | 0.000592 | 0.0700 | 0.4283 | 0.057 |
| RouteLLM | 0.700 | 0.000233 | 0.0275 | 0.4192 | 0.015 |
| RouteLLM | 0.750 | 0.000171 | 0.0202 | 0.4171 | 0.007 |
| RouteLLM | 0.800 | 0.000129 | 0.0153 | 0.4167 | 0.002 |
| RouteLLM | 0.850 | 0.000106 | 0.0125 | 0.4163 | 0.000 |
| RouteLLM | 0.900 | 0.000106 | 0.0125 | 0.4163 | 0.000 |
| RouteLLM | 0.950 | 0.000106 | 0.0125 | 0.4163 | 0.000 |
| RouteLLM | 1.000 | 0.000106 | 0.0125 | 0.4163 | 0.000 |
| JEPA cascade | 0.000 | 0.008564 | 1.0125 | 0.6592 | 1.000 |
| JEPA cascade | 0.050 | 0.008174 | 0.9664 | 0.6488 | 0.950 |
| JEPA cascade | 0.100 | 0.007767 | 0.9183 | 0.6412 | 0.900 |
| JEPA cascade | 0.150 | 0.007350 | 0.8690 | 0.6317 | 0.850 |
| JEPA cascade | 0.200 | 0.006932 | 0.8196 | 0.6212 | 0.800 |
| JEPA cascade | 0.250 | 0.006493 | 0.7676 | 0.6079 | 0.750 |
| JEPA cascade | 0.300 | 0.006059 | 0.7163 | 0.5975 | 0.700 |
| JEPA cascade | 0.350 | 0.005619 | 0.6643 | 0.5817 | 0.650 |
| JEPA cascade | 0.400 | 0.005221 | 0.6173 | 0.5713 | 0.600 |
| JEPA cascade | 0.450 | 0.004785 | 0.5658 | 0.5625 | 0.550 |
| JEPA cascade | 0.500 | 0.004375 | 0.5172 | 0.5529 | 0.500 |
| JEPA cascade | 0.550 | 0.003963 | 0.4686 | 0.5421 | 0.450 |
| JEPA cascade | 0.600 | 0.003558 | 0.4207 | 0.5296 | 0.400 |
| JEPA cascade | 0.650 | 0.003135 | 0.3707 | 0.5162 | 0.350 |
| JEPA cascade | 0.700 | 0.002705 | 0.3198 | 0.5075 | 0.300 |
| JEPA cascade | 0.750 | 0.002252 | 0.2662 | 0.4929 | 0.250 |
| JEPA cascade | 0.800 | 0.001824 | 0.2156 | 0.4813 | 0.200 |
| JEPA cascade | 0.850 | 0.001374 | 0.1624 | 0.4608 | 0.150 |
| JEPA cascade | 0.900 | 0.000923 | 0.1092 | 0.4467 | 0.100 |
| JEPA cascade | 0.950 | 0.000521 | 0.0616 | 0.4308 | 0.050 |
| JEPA cascade | 1.000 | 0.000106 | 0.0125 | 0.4163 | 0.000 |
