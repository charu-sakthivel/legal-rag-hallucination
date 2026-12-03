"""Step 3 (DEV only): detector for unsupported answers. Implements the pre-registration in
RESULTS.md ("Step 3 pre-registration"). Uses the saved outputs in results/step2_dev.jsonl.

Output: results/step3_dev_detector.{json,md}, results/step3_dev_features.jsonl
"""

import json
from pathlib import Path

import numpy as np

from legal_rag.detector import (SIGNALS, auroc_ci as _auroc_ci, compute_features, fit_logreg,
                                matrix, population)

SEED = 42
FOLDS = 5
GOOD_FLAG = 0.10

recs = [json.loads(l) for l in open("results/step2_dev.jsonl")]
pop = population(recs)
y = np.array([r["category"] != "correct" for r in pop], dtype=int)  # 1 = bad
groups = np.array([r["title"] for r in pop])
print(f"population: {len(pop)} yes-answers, bad={y.sum()} good={(1 - y).sum()}")

feats = compute_features(pop)
X = matrix(feats)
with open("results/step3_dev_features.jsonl", "w") as fh:
    for r, f, yy in zip(pop, feats, y):
        fh.write(json.dumps({"id": r["id"], "clause": r["clause"], "bad": int(yy),
                             "category": r["category"], **f}) + "\n")


def auroc_ci(s):
    return _auroc_ci(s, y, groups)


# Grouped folds: contracts are assigned to folds at random (seed 42)
titles = sorted(set(groups))
rng = np.random.default_rng(SEED)
fold_of = dict(zip(rng.permutation(titles), np.arange(len(titles)) % FOLDS))
fold = np.array([fold_of[t] for t in groups])
clauses = np.array([r["clause"] for r in pop])


def prior_feature(train_mask, apply_idx):
    rate = {}
    for c in set(clauses[train_mask]):
        m = train_mask & (clauses == c)
        rate[c] = y[m].mean()
    glob = y[train_mask].mean()
    return np.array([rate.get(c, glob) for c in clauses[apply_idx]])


oof = {"B0": np.zeros(len(pop)), "C": np.zeros(len(pop)), "C2": np.zeros(len(pop))}
for k in range(FOLDS):
    tr, te = fold != k, fold == k
    tr_idx, te_idx = np.where(tr)[0], np.where(te)[0]
    oof["B0"][te] = prior_feature(tr, te_idx)
    model, _ = fit_logreg(X[tr], y[tr])
    oof["C"][te] = model(X[te])
    # For C2, the training rows' prior is computed out-of-fold inside the training folds
    ptr = np.zeros(len(tr_idx))
    for k2 in set(fold[tr]):
        inner_tr = tr & (fold != k2)
        inner_te_idx = np.where(tr & (fold == k2))[0]
        ptr[np.searchsorted(tr_idx, inner_te_idx)] = prior_feature(inner_tr, inner_te_idx)
    model2, _ = fit_logreg(np.hstack([X[tr], ptr[:, None]]), y[tr])
    oof["C2"][te] = model2(np.hstack([X[te], prior_feature(tr, te_idx)[:, None]]))

scores = {s: X[:, j] for j, s in enumerate(SIGNALS)}
scores.update(oof)


def operating_point(s):
    """Lowest threshold t (flag if s >= t) that flags at most GOOD_FLAG of good answers."""
    good = np.sort(s[y == 0])
    cands = np.append(np.unique(s), np.inf)  # inf = flag nothing (coarse signals may need it)
    t = next(t for t in cands if (good >= t).mean() <= GOOD_FLAG)
    flag = s >= t
    absent = np.array([not r["present_label"] for r in pop])
    hit = np.array([bool(r["retrieval_hit"]) for r in pop])
    def rate(m):
        m = m & (y == 1)
        return [float(flag[m].mean()) if m.any() else None, int(m.sum())]
    return {"threshold": float(t), "good_flagged": float(flag[y == 0].mean()),
            "bad_flagged": rate(np.ones(len(pop), bool)),
            "made_up_flagged": rate(absent),
            "present_bad_flagged": rate(~absent),
            "present_bad_retrieval_hit": rate(~absent & hit),
            "present_bad_retrieval_miss": rate(~absent & ~hit),
            "share_of_flags_that_are_bad": float(y[flag].mean()) if flag.any() else None}


res = {name: {"auroc": auroc_ci(s), "op": operating_point(s)} for name, s in scores.items()}

# ---- selection rule
order = SIGNALS + ["B0", "C", "C2"]  # simplicity order: single < B0 < C < C2
best = max(order, key=lambda n: res[n]["auroc"][0])
best_auc = res[best]["auroc"][0]
selected = next(n for n in order if res[n]["auroc"][0] >= best_auc - 0.02)
_, w_full = fit_logreg(X, y)
summary = {"n": len(pop), "bad": int(y.sum()), "good": int((1 - y).sum()),
           "results": res, "best_by_auroc": best, "selected": selected,
           "selected_beats_B0_ci": res[selected]["auroc"][1] > res["B0"]["auroc"][2],
           "C_full_dev_weights_standardized": dict(zip(["intercept"] + SIGNALS, map(float, w_full)))}
Path("results/step3_dev_detector.json").write_text(json.dumps(summary, indent=1))

desc = {"S1": "retrieval strength", "S2": "retrieval margin", "S3": "quote–question similarity",
        "S4": "clause-keyword overlap", "S5": "hedging", "S6": "quote grounding in context",
        "S7": "source-chunk rank", "B0": "clause-type prior (OOF)", "C": "logistic S1–S7 (OOF)",
        "C2": "logistic S1–S7 + prior (OOF)"}
f = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
pct = lambda v: "–" if v[0] is None else f"{v[0]:.2f} (n={v[1]})"
lines = [f"# Step 3 dev detector: {len(pop)} yes-answers, {int(y.sum())} bad / {int((1 - y).sum())} good", "",
         "| candidate | AUROC [95% CI] | good flagged | bad flagged | made-up flagged | present-bad flagged | flags that are bad |",
         "|---|---|---|---|---|---|---|"]
for n in order:
    o = res[n]["op"]
    lines.append(f"| {n} {desc[n]} | {f(res[n]['auroc'])} | {o['good_flagged']:.2f} | {pct(o['bad_flagged'])} | "
                 f"{pct(o['made_up_flagged'])} | {pct(o['present_bad_flagged'])} | "
                 f"{'–' if o['share_of_flags_that_are_bad'] is None else format(o['share_of_flags_that_are_bad'], '.2f')} |")
lines += ["", f"Best by AUROC: {best}. Selected (simplicity within 0.02): {selected}. "
          f"Selected CI above B0's CI: {summary['selected_beats_B0_ci']}.", "",
          "Selected detector, present-bad split by retrieval: "
          f"hit {pct(res[selected]['op']['present_bad_retrieval_hit'])}, "
          f"miss {pct(res[selected]['op']['present_bad_retrieval_miss'])}", "",
          "C weights on all dev (standardized; positive = more likely bad): " +
          ", ".join(f"{k} {v:+.2f}" for k, v in summary["C_full_dev_weights_standardized"].items())]
Path("results/step3_dev_detector.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
