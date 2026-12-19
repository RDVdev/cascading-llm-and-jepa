# AIQ table

dataset: C:\Users\devan\OneDrive - Research.iiit.ac.in - IIIT Hyderabad\Desktop\research\supply chain research\cascading-llm-and-jepa\data\routerbench_5shot.pkl  (eval_name starts with 'grade-school-math')
rows: 600   SLM: mistralai/mistral-7b-chat   LLM: gpt-4-1106-preview
accuracy convention: mean fractional grader score (RouterBench)
mean accuracy: SLM 0.4163  LLM 0.6592
mean recomputed $/query: SLM 0.000106  LLM 0.008458
cost cross-check (recomputed / stored): SLM 1.16x  LLM 1.00x  (1.0 = no 10x scaling issue in this file)
label overlap: both correct 220, SLM correct & LLM wrong 2, SLM wrong & LLM correct 351

## AIQ (area under cost-accuracy Pareto frontier)

| method | AIQ | frontier points |
|---|---:|---:|
| RouteLLM | 0.5377 | 4 |
| JEPA cascade | 0.5453 | 5 |

## All thresholds

| method | threshold | cost $/query | cost (LLM=1) | accuracy | escalated |
|---|---:|---:|---:|---:|---:|
| RouteLLM | 0.000 | 0.008458 | 1.0000 | 0.6592 | 1.000 |
| RouteLLM | 0.250 | 0.008458 | 1.0000 | 0.6592 | 1.000 |
| RouteLLM | 0.500 | 0.004990 | 0.5899 | 0.5621 | 0.582 |
| RouteLLM | 0.750 | 0.000171 | 0.0202 | 0.4171 | 0.007 |
| RouteLLM | 1.000 | 0.000106 | 0.0125 | 0.4163 | 0.000 |
| JEPA cascade | 0.000 | 0.008564 | 1.0125 | 0.6592 | 1.000 |
| JEPA cascade | 0.250 | 0.006516 | 0.7703 | 0.6096 | 0.750 |
| JEPA cascade | 0.500 | 0.004397 | 0.5199 | 0.5592 | 0.500 |
| JEPA cascade | 0.750 | 0.002241 | 0.2649 | 0.4908 | 0.250 |
| JEPA cascade | 1.000 | 0.000106 | 0.0125 | 0.4163 | 0.000 |
