"""Freeze the selected detector (C) for the single test run, as pre-registered.

C = logistic regression (L2, C=1.0, standardized) on S1–S7, refit on ALL dev yes-answers.
Threshold = the lowest score t (flag if p >= t) at which at most 10% of good dev answers are
flagged, using C's in-sample dev predictions.
Also saves the dev clause-type bad rates (B0), which are used only as a descriptive baseline on
test.
Output: results/detector_C.json (committed before the test run).
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from legal_rag.detector import SIGNALS, compute_features, fit_logreg_params, matrix, population, predict

GOOD_FLAG = 0.10
recs = [json.loads(l) for l in open("results/step2_dev.jsonl")]
pop = population(recs)
y = np.array([r["category"] != "correct" for r in pop], dtype=int)
X = matrix(compute_features(pop))
mu, sd, w = fit_logreg_params(X, y)
params = {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist()}
p = predict(params, X)
cands = np.append(np.unique(p), np.inf)
t = float(next(t for t in cands if (p[y == 0] >= t).mean() <= GOOD_FLAG))

rate = defaultdict(list)
for r, yy in zip(pop, y):
    rate[r["clause"]].append(int(yy))
frozen = {
    "detector": "C: logistic regression (L2, C=1.0, standardized) on S1–S7",
    "signals": SIGNALS, **params, "threshold": t, "flag_rule": "flag if p >= threshold",
    "dev_n": len(pop), "dev_bad": int(y.sum()), "dev_good": int((1 - y).sum()),
    "dev_in_sample_good_flagged": float((p[y == 0] >= t).mean()),
    "dev_in_sample_bad_flagged": float((p[y == 1] >= t).mean()),
    "B0_dev_clause_bad_rate": {c: float(np.mean(v)) for c, v in sorted(rate.items())},
    "B0_dev_global_bad_rate": float(y.mean()),
}
Path("results/detector_C.json").write_text(json.dumps(frozen, indent=1))
print(f"threshold={t:.4f} in-sample dev: good flagged {frozen['dev_in_sample_good_flagged']:.3f}, "
      f"bad flagged {frozen['dev_in_sample_bad_flagged']:.3f}")
