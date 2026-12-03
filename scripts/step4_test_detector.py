"""Step 4 (TEST, run once): apply the frozen detector C (results/detector_C.json) to the test outputs.

Reporting, fixed before the test run:
  PRIMARY  C's AUROC (95% cluster-bootstrap CI over contracts), and at the frozen threshold:
           share of good answers flagged, share of bad answers flagged (overall, made-up
           [clause absent], present-bad, and present-bad split by retrieval hit/miss), and the
           share of flagged answers that are bad.
           Labels use the primary scoring rule. The same numbers are repeated with labels from the
           pre-fixed rule.
  SECONDARY (descriptive only, no selection): AUROC of each single signal S1–S7, and of B0
           (the dev clause-type bad rates applied to test).
Output: results/step4_test_detector.{json,md}, results/step4_test_features.jsonl
"""

import json
from pathlib import Path

import numpy as np

from legal_rag.detector import (SIGNALS, auroc_ci, compute_features, load_frozen, matrix,
                                population, predict)

det = load_frozen()
recs = [json.loads(l) for l in open("results/step2_test.jsonl")]
pop = population(recs)
groups = np.array([r["title"] for r in pop])
feats = compute_features(pop)
X = matrix(feats)
p = predict(det, X)
flag = p >= det["threshold"]
absent = np.array([not r["present_label"] for r in pop])
hit = np.array([bool(r["retrieval_hit"]) for r in pop])
with open("results/step4_test_features.jsonl", "w") as fh:
    for r, f, pp, fl in zip(pop, feats, p, flag):
        fh.write(json.dumps({"id": r["id"], "clause": r["clause"], "category": r["category"],
                             "category_prefixed": r["category_prefixed"], **f,
                             "p": float(pp), "flag": bool(fl)}) + "\n")


def flag_rate(y, m):
    m = m & (y == 1)
    return [float(flag[m].mean()) if m.any() else None, int(m.sum())]


def report(field):
    y = np.array([r[field] != "correct" for r in pop], dtype=int)
    allm = np.ones(len(pop), bool)
    return {
        "n": len(pop), "bad": int(y.sum()), "good": int((1 - y).sum()),
        "auroc": auroc_ci(p, y, groups),
        "good_flagged": [float(flag[y == 0].mean()), int((y == 0).sum())],
        "bad_flagged": flag_rate(y, allm),
        "made_up_flagged": flag_rate(y, absent),
        "present_bad_flagged": flag_rate(y, ~absent),
        "present_bad_retrieval_hit": flag_rate(y, ~absent & hit),
        "present_bad_retrieval_miss": flag_rate(y, ~absent & ~hit),
        "share_of_flags_that_are_bad": float(y[flag].mean()) if flag.any() else None,
        "secondary_auroc": {
            **{s: auroc_ci(X[:, j], y, groups) for j, s in enumerate(SIGNALS)},
            "B0": auroc_ci(np.array([det["B0_dev_clause_bad_rate"].get(r["clause"], det["B0_dev_global_bad_rate"])
                                     for r in pop]), y, groups)},
    }


out = {"threshold": det["threshold"], "primary_rule": report("category"),
       "prefixed_rule": report("category_prefixed")}
Path("results/step4_test_detector.json").write_text(json.dumps(out, indent=1))

f = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
v = lambda t: "–" if t[0] is None else f"{t[0]:.2f} (n={t[1]})"
lines = [f"# Step 4 test: frozen detector C (threshold {det['threshold']:.4f})", ""]
for key, title in (("primary_rule", "Primary scoring rule"), ("prefixed_rule", "Pre-fixed scoring rule")):
    o = out[key]
    lines += [f"## {title}: {o['n']} yes-answers, {o['bad']} bad / {o['good']} good", "",
              f"- AUROC: {f(o['auroc'])}",
              f"- good flagged: {v(o['good_flagged'])}",
              f"- bad flagged: {v(o['bad_flagged'])}",
              f"- made-up flagged: {v(o['made_up_flagged'])}",
              f"- present-bad flagged: {v(o['present_bad_flagged'])} "
              f"(retrieval hit {v(o['present_bad_retrieval_hit'])}, miss {v(o['present_bad_retrieval_miss'])})",
              f"- share of flags that are bad: {o['share_of_flags_that_are_bad']:.2f}" if o["share_of_flags_that_are_bad"] is not None else "- no flags",
              "- secondary AUROC: " + ", ".join(f"{k} {f(t)}" for k, t in o["secondary_auroc"].items()), ""]
Path("results/step4_test_detector.md").write_text("\n".join(lines))
print("\n".join(lines))
