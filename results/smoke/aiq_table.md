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
| RouteLLM | 0.5356 | 8 |
| JEPA cascade | 0.5523 | 11 |

## All thresholds

| method | threshold | cost $/query | cost (LLM=1) | accuracy | escalated |
|---|---:|---:|---:|---:|---:|
| RouteLLM | 0.000 | 0.008564 | 1.0125 | 0.6592 | 1.000 |
| RouteLLM | 0.100 | 0.008564 | 1.0125 | 0.6592 | 1.000 |
| RouteLLM | 0.200 | 0.008564 | 1.0125 | 0.6592 | 1.000 |
| RouteLLM | 0.300 | 0.008551 | 1.0110 | 0.6587 | 0.998 |
| RouteLLM | 0.400 | 0.008119 | 0.9599 | 0.6450 | 0.945 |
| RouteLLM | 0.500 | 0.005053 | 0.5974 | 0.5621 | 0.582 |
| RouteLLM | 0.600 | 0.001256 | 0.1485 | 0.4483 | 0.130 |
| RouteLLM | 0.700 | 0.000235 | 0.0278 | 0.4192 | 0.015 |
| RouteLLM | 0.800 | 0.000130 | 0.0153 | 0.4167 | 0.002 |
| RouteLLM | 0.900 | 0.000106 | 0.0125 | 0.4163 | 0.000 |
| RouteLLM | 1.000 | 0.000106 | 0.0125 | 0.4163 | 0.000 |
| JEPA cascade | 0.000 | 0.008564 | 1.0125 | 0.6592 | 1.000 |
| JEPA cascade | 0.100 | 0.007751 | 0.9164 | 0.6425 | 0.902 |
| JEPA cascade | 0.200 | 0.006956 | 0.8224 | 0.6304 | 0.802 |
| JEPA cascade | 0.300 | 0.006100 | 0.7212 | 0.6104 | 0.700 |
| JEPA cascade | 0.400 | 0.005286 | 0.6249 | 0.5875 | 0.602 |
| JEPA cascade | 0.500 | 0.004394 | 0.5195 | 0.5663 | 0.502 |
| JEPA cascade | 0.600 | 0.003505 | 0.4144 | 0.5392 | 0.400 |
| JEPA cascade | 0.700 | 0.002662 | 0.3147 | 0.5133 | 0.300 |
| JEPA cascade | 0.800 | 0.001825 | 0.2158 | 0.4838 | 0.202 |
| JEPA cascade | 0.900 | 0.000943 | 0.1115 | 0.4521 | 0.102 |
| JEPA cascade | 1.000 | 0.000119 | 0.0141 | 0.4171 | 0.002 |
