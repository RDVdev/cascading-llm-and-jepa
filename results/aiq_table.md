# AIQ table

dataset: C:\Users\devan\OneDrive - Research.iiit.ac.in - IIIT Hyderabad\Desktop\research\supply chain research\cascading-llm-and-jepa\data\routerbench_5shot.pkl  (eval_name starts with 'grade-school-math')
rows: 7450   SLM: mistralai/mistral-7b-chat   LLM: gpt-4-1106-preview
accuracy convention: mean fractional grader score (RouterBench)
mean accuracy: SLM 0.4115  LLM 0.6588
mean recomputed $/query: SLM 0.000108  LLM 0.008547
cost cross-check (recomputed / stored): SLM 1.16x  LLM 1.00x  (1.0 = no 10x scaling issue in this file)
label overlap: both correct 2708, SLM correct & LLM wrong 38, SLM wrong & LLM correct 4411

## AIQ (area under cost-accuracy Pareto frontier)

| method | AIQ | frontier points |
|---|---:|---:|
| RouteLLM | 0.5352 | 15 |
| JEPA cascade | 0.5465 | 21 |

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
| JEPA cascade | 0.050 | 0.008247 | 0.9648 | 0.6515 | 0.950 |
| JEPA cascade | 0.100 | 0.007830 | 0.9161 | 0.6436 | 0.900 |
| JEPA cascade | 0.150 | 0.007409 | 0.8668 | 0.6350 | 0.850 |
| JEPA cascade | 0.200 | 0.006990 | 0.8178 | 0.6252 | 0.800 |
| JEPA cascade | 0.250 | 0.006566 | 0.7682 | 0.6146 | 0.750 |
| JEPA cascade | 0.300 | 0.006143 | 0.7187 | 0.6039 | 0.700 |
| JEPA cascade | 0.350 | 0.005715 | 0.6686 | 0.5930 | 0.650 |
| JEPA cascade | 0.400 | 0.005287 | 0.6186 | 0.5809 | 0.600 |
| JEPA cascade | 0.450 | 0.004854 | 0.5678 | 0.5697 | 0.550 |
| JEPA cascade | 0.500 | 0.004421 | 0.5173 | 0.5568 | 0.500 |
| JEPA cascade | 0.550 | 0.003986 | 0.4663 | 0.5436 | 0.450 |
| JEPA cascade | 0.600 | 0.003557 | 0.4161 | 0.5310 | 0.400 |
| JEPA cascade | 0.650 | 0.003127 | 0.3659 | 0.5182 | 0.350 |
| JEPA cascade | 0.700 | 0.002691 | 0.3149 | 0.5045 | 0.300 |
| JEPA cascade | 0.750 | 0.002264 | 0.2649 | 0.4896 | 0.250 |
| JEPA cascade | 0.800 | 0.001827 | 0.2137 | 0.4755 | 0.200 |
| JEPA cascade | 0.850 | 0.001388 | 0.1624 | 0.4604 | 0.150 |
| JEPA cascade | 0.900 | 0.000969 | 0.1134 | 0.4456 | 0.100 |
| JEPA cascade | 0.950 | 0.000536 | 0.0627 | 0.4295 | 0.050 |
| JEPA cascade | 1.000 | 0.000109 | 0.0128 | 0.4116 | 0.000 |
