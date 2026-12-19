"""
data.py -- constants kept for the original cascade simulator (cascade.py).

The synthetic world generator and all C1-C10 benchmarking were retired.  The
RouterBench GSM8K loader now lives in ``routerbench_gsm8k.py``; these four
constants are only here so the retained JEPA cascade utilities still import.
"""
import numpy as np

LADDER = [0, 1, 2, 3]
COSTS = np.array([1.0, 4.0, 8.0, 16.0], dtype=np.float32)
LATENCIES = np.array([0.35, 0.80, 1.40, 2.60], dtype=np.float32)
LAM0 = 0.0
