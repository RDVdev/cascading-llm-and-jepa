# AIQ table — RouterBench GSM8K

dataset: RouterBench GSM8K [gsm8k]  C:\Users\devan\OneDrive - Research.iiit.ac.in - IIIT Hyderabad\Desktop\research\supply chain research\cascading-llm-and-jepa\data\routerbench_5shot.pkl
selector: names=('grade-school-math',) prefixes=() regex=None
rows: 7450   SLM: mistralai/mistral-7b-chat   LLM: gpt-4-1106-preview
accuracy convention: mean fractional grader score (RouterBench)
mean accuracy: SLM 0.4115  LLM 0.6588
mean recomputed $/query: SLM 0.000108  LLM 0.008547
cost cross-check (recomputed / stored): SLM 1.16x  LLM 1.00x  (1.0 = no 10x scaling issue in this file)
RouteLLM checkpoint provenance: routellm/bert_gpt4_augmented was trained on GPT-4/Mixtral and is evaluated here on GPT-4/Mistral
JEPA config: query_encoder=tfidf_svd response_encoder=tfidf_svd answer_mode=slm stage1_epochs=12 n_folds=5
label overlap: both correct 2708, SLM correct & LLM wrong 38, SLM wrong & LLM correct 4411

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
| RouteLLM | 0.5352 | 15 |
| JEPA cascade | 0.5425 | 21 |

## All thresholds

| method | threshold | cost $/query | cost (LLM=1) | accuracy | escalated |
|---|---:|---:|---:|---:|---:|
| RouteLLM | 0.000 | 0.008547 | 1.0000 | 0.6588 | 1.000 |
| RouteLLM | 0.050 | 0.008547 | 1.0000 | 0.6588 | 1.000 |
| RouteLLM | 0.100 | 0.008547 | 1.0000 | 0.6588 | 1.000 |
| RouteLLM | 0.150 | 0.008547 | 1.0000 | 0.6588 | 1.000 |
| RouteLLM | 0.200 | 0.008546 | 0.9999 | 0.6588 | 1.000 |
| RouteLLM | 0.250 | 0.008545 | 0.9998 | 0.6587 | 1.000 |
| RouteLLM | 0.300 | 0.008533 | 0.9983 | 0.6584 | 0.998 |
| RouteLLM | 0.350 | 0.008468 | 0.9907 | 0.6563 | 0.990 |
| RouteLLM | 0.400 | 0.008159 | 0.9546 | 0.6474 | 0.951 |
| RouteLLM | 0.450 | 0.007044 | 0.8241 | 0.6145 | 0.816 |
| RouteLLM | 0.500 | 0.005154 | 0.6030 | 0.5622 | 0.588 |
| RouteLLM | 0.550 | 0.002925 | 0.3422 | 0.4971 | 0.324 |
| RouteLLM | 0.600 | 0.001452 | 0.1698 | 0.4524 | 0.152 |
| RouteLLM | 0.650 | 0.000712 | 0.0833 | 0.4303 | 0.068 |
| RouteLLM | 0.700 | 0.000361 | 0.0423 | 0.4186 | 0.028 |
| RouteLLM | 0.750 | 0.000199 | 0.0233 | 0.4144 | 0.010 |
| RouteLLM | 0.800 | 0.000136 | 0.0159 | 0.4126 | 0.003 |
| RouteLLM | 0.850 | 0.000112 | 0.0131 | 0.4116 | 0.000 |
| RouteLLM | 0.900 | 0.000108 | 0.0127 | 0.4115 | 0.000 |
| RouteLLM | 0.950 | 0.000108 | 0.0127 | 0.4115 | 0.000 |
| RouteLLM | 1.000 | 0.000108 | 0.0127 | 0.4115 | 0.000 |
| JEPA cascade | 0.000 | 0.008656 | 1.0127 | 0.6588 | 1.000 |
| JEPA cascade | 0.050 | 0.008246 | 0.9648 | 0.6496 | 0.950 |
| JEPA cascade | 0.100 | 0.007827 | 0.9157 | 0.6400 | 0.900 |
| JEPA cascade | 0.150 | 0.007410 | 0.8670 | 0.6292 | 0.850 |
| JEPA cascade | 0.200 | 0.006988 | 0.8175 | 0.6181 | 0.800 |
| JEPA cascade | 0.250 | 0.006556 | 0.7670 | 0.6074 | 0.750 |
| JEPA cascade | 0.300 | 0.006126 | 0.7168 | 0.5965 | 0.700 |
| JEPA cascade | 0.350 | 0.005695 | 0.6663 | 0.5860 | 0.650 |
| JEPA cascade | 0.400 | 0.005270 | 0.6165 | 0.5752 | 0.600 |
| JEPA cascade | 0.450 | 0.004842 | 0.5665 | 0.5638 | 0.550 |
| JEPA cascade | 0.500 | 0.004409 | 0.5158 | 0.5520 | 0.500 |
| JEPA cascade | 0.550 | 0.003992 | 0.4671 | 0.5393 | 0.450 |
| JEPA cascade | 0.600 | 0.003565 | 0.4171 | 0.5266 | 0.400 |
| JEPA cascade | 0.650 | 0.003136 | 0.3669 | 0.5141 | 0.350 |
| JEPA cascade | 0.700 | 0.002708 | 0.3168 | 0.5012 | 0.300 |
| JEPA cascade | 0.750 | 0.002276 | 0.2663 | 0.4879 | 0.250 |
| JEPA cascade | 0.800 | 0.001843 | 0.2156 | 0.4730 | 0.200 |
| JEPA cascade | 0.850 | 0.001411 | 0.1651 | 0.4589 | 0.150 |
| JEPA cascade | 0.900 | 0.000981 | 0.1148 | 0.4444 | 0.100 |
| JEPA cascade | 0.950 | 0.000548 | 0.0641 | 0.4294 | 0.050 |
| JEPA cascade | 1.000 | 0.000108 | 0.0127 | 0.4115 | 0.000 |
