# AIQ table

dataset: C:\Users\devan\OneDrive - Research.iiit.ac.in - IIIT Hyderabad\Desktop\research\supply chain research\cascading-llm-and-jepa\data\routerbench_5shot.pkl  (eval_name starts with 'grade-school-math')
rows: 7450   SLM: mistralai/mistral-7b-chat   LLM: gpt-4-1106-preview
accuracy convention: mean fractional grader score (RouterBench)
mean accuracy: SLM 0.4115  LLM 0.6588
mean recomputed $/query: SLM 0.000108  LLM 0.008547
cost cross-check (recomputed / stored): SLM 1.16x  LLM 1.00x  (1.0 = no 10x scaling issue in this file)
RouteLLM checkpoint provenance: routellm/bert_gpt4_augmented was trained on GPT-4/Mixtral and is evaluated here on GPT-4/Mistral
label overlap: both correct 2708, SLM correct & LLM wrong 38, SLM wrong & LLM correct 4411

## AIQ (area under cost-accuracy Pareto frontier)

| method | AIQ | frontier points |
|---|---:|---:|
| RouteLLM | 0.5352 | 15 |
| JEPA cascade | 0.5423 | 21 |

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
| JEPA cascade | 0.050 | 0.008246 | 0.9648 | 0.6502 | 0.950 |
| JEPA cascade | 0.100 | 0.007831 | 0.9162 | 0.6399 | 0.900 |
| JEPA cascade | 0.150 | 0.007403 | 0.8661 | 0.6286 | 0.850 |
| JEPA cascade | 0.200 | 0.006987 | 0.8175 | 0.6178 | 0.800 |
| JEPA cascade | 0.250 | 0.006555 | 0.7669 | 0.6072 | 0.750 |
| JEPA cascade | 0.300 | 0.006124 | 0.7165 | 0.5959 | 0.700 |
| JEPA cascade | 0.350 | 0.005703 | 0.6672 | 0.5857 | 0.650 |
| JEPA cascade | 0.400 | 0.005271 | 0.6167 | 0.5757 | 0.600 |
| JEPA cascade | 0.450 | 0.004831 | 0.5652 | 0.5633 | 0.550 |
| JEPA cascade | 0.500 | 0.004409 | 0.5158 | 0.5517 | 0.500 |
| JEPA cascade | 0.550 | 0.003990 | 0.4668 | 0.5389 | 0.450 |
| JEPA cascade | 0.600 | 0.003563 | 0.4169 | 0.5265 | 0.400 |
| JEPA cascade | 0.650 | 0.003139 | 0.3673 | 0.5143 | 0.350 |
| JEPA cascade | 0.700 | 0.002708 | 0.3169 | 0.5008 | 0.300 |
| JEPA cascade | 0.750 | 0.002280 | 0.2668 | 0.4881 | 0.250 |
| JEPA cascade | 0.800 | 0.001838 | 0.2151 | 0.4739 | 0.200 |
| JEPA cascade | 0.850 | 0.001410 | 0.1649 | 0.4591 | 0.150 |
| JEPA cascade | 0.900 | 0.000985 | 0.1153 | 0.4439 | 0.100 |
| JEPA cascade | 0.950 | 0.000547 | 0.0640 | 0.4288 | 0.050 |
| JEPA cascade | 1.000 | 0.000108 | 0.0127 | 0.4115 | 0.000 |
