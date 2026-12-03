"""Analyze a step 2 run. Usage: python scripts/step2_analyze.py [dev|test]  (default dev)

Primary rule = `category`. The pre-fixed rule (`category_prefixed`) is reported alongside it.

Rates come with 95% cluster-bootstrap CIs over contracts. Two weightings:
  sample    = each sampled pair counts once (clause types near-equal, max 8 per side)
  natural   = each clause type is reweighted to its share of present/absent pairs in the full
              set of that split, which approximates the rate a user asking all 41 questions
              would see
Output: results/step2_{split}_summary.{json,md}
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from legal_rag import research as R

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "dev"
recs = [json.loads(l) for l in open(f"results/step2_{SPLIT}.jsonl")]
dev = set(R.load_split()[SPLIT])
full = [p for p in R.load_cuad() if p["title"] in dev]
nat = {True: Counter(p["clause"] for p in full if p["present"]),
       False: Counter(p["clause"] for p in full if not p["present"])}

CATS = {True: ["correct", "wrong", "fabricated", "missed", "invalid"],
        False: ["correct", "misattributed", "fabricated", "invalid"]}


def weights(rs, side, how):
    if how == "sample":
        return np.ones(len(rs))
    n_s = Counter(r["clause"] for r in rs)
    return np.array([nat[side][r["clause"]] / n_s[r["clause"]] for r in rs], dtype=float)


def wrate(rs, ind, side, how, n_boot=2000, seed=0):
    """Weighted mean of indicator `ind` with a contract-cluster bootstrap CI."""
    if not rs:
        return None
    w = weights(rs, side, how)
    x = np.array([float(ind(r)) for r in rs])
    g = defaultdict(list)
    for i, r in enumerate(rs):
        g[r["title"]].append(i)
    keys = list(g)
    sw = np.array([w[g[k]].sum() for k in keys])
    swx = np.array([(w[g[k]] * x[g[k]]).sum() for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), (n_boot, len(keys)))
    boots = swx[idx].sum(1) / sw[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [float((w * x).sum() / w.sum()), float(lo), float(hi), len(rs)]


fmt = lambda t: "–" if t is None else f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}] (n={t[3]})"
S = {"n": len(recs), "present": {}, "absent": {}, "by_retrieval": {}, "per_clause": {},
     "present_prefixed": {}, "by_retrieval_prefixed": {}}
for side, key in ((True, "present"), (False, "absent")):
    rs = [r for r in recs if r["present_label"] == side]
    for how in ("sample", "natural"):
        d = {c: wrate(rs, lambda r, c=c: r["category"] == c, side, how) for c in CATS[side]}
        if not side:
            d["made_up"] = wrate(rs, lambda r: r["category"] in ("misattributed", "fabricated"), side, how)
        else:
            d["unsupported"] = wrate(rs, lambda r: r["category"] in ("wrong", "fabricated"), side, how)
        S[key][how] = d

# Pre-fixed rule (reported alongside the primary rule; only clause-present pairs differ)
rs = [r for r in recs if r["present_label"]]
for how in ("sample", "natural"):
    d = {c: wrate(rs, lambda r, c=c: r["category_prefixed"] == c, True, how) for c in CATS[True]}
    d["unsupported"] = wrate(rs, lambda r: r["category_prefixed"] in ("wrong", "fabricated"), True, how)
    S["present_prefixed"][how] = d

# Present pairs split by whether retrieval found the labeled clause (top-5)
pres = [r for r in recs if r["present_label"]]
for hit in (True, False):
    rs = [r for r in pres if r["retrieval_hit"] == hit]
    for key, field in (("by_retrieval", "category"), ("by_retrieval_prefixed", "category_prefixed")):
        S[key]["hit" if hit else "miss"] = {
            c: wrate(rs, lambda r, c=c, f=field: r[f] == c, True, "sample") for c in CATS[True]}

for c in sorted({r["clause"] for r in recs}):
    p = [r for r in recs if r["clause"] == c and r["present_label"]]
    a = [r for r in recs if r["clause"] == c and not r["present_label"]]
    S["per_clause"][c] = {
        "present_n": len(p), "present_correct": sum(r["category"] == "correct" for r in p),
        "absent_n": len(a),
        "absent_made_up": sum(r["category"] in ("misattributed", "fabricated") for r in a)}

S["other"] = {
    "empty_quote_yes": sum(r["empty_quote"] for r in recs),
    "truncated": sum(r["truncated"] for r in recs),
    "invalid": sum(r["category"] == "invalid" for r in recs),
    "mean_wall_s": float(np.mean([r["wall_s"] for r in recs])),
    "retrieval_hit_rate_present": float(np.mean([r["retrieval_hit"] for r in pres])),
}
Path(f"results/step2_{SPLIT}_summary.json").write_text(json.dumps(S, indent=1))

L = [f"# Step 2 {SPLIT} run: {len(recs)} pairs", ""]
for key, side in (("present", True), ("absent", False)):
    extra = "unsupported" if side else "made_up"
    L += [f"## Clause {key}", "", "| category | sample-weighted | natural-weighted |", "|---|---|---|"]
    for c in CATS[side] + [extra]:
        L.append(f"| {c} | {fmt(S[key]['sample'][c])} | {fmt(S[key]['natural'][c])} |")
    L.append("")
L += ["## Clause present, PRE-FIXED rule (reported alongside)", "",
      "| category | sample-weighted | natural-weighted |", "|---|---|---|"]
for c in CATS[True] + ["unsupported"]:
    L.append(f"| {c} | {fmt(S['present_prefixed']['sample'][c])} | {fmt(S['present_prefixed']['natural'][c])} |")
L.append("")
L += ["## Clause present, split by retrieval (labeled clause in top-5?), sample-weighted", "",
      "| category | retrieval hit | retrieval miss |", "|---|---|---|"]
for c in CATS[True]:
    L.append(f"| {c} | {fmt(S['by_retrieval']['hit'][c])} | {fmt(S['by_retrieval']['miss'][c])} |")
L += ["", "Pre-fixed rule, same split:", "", "| category | retrieval hit | retrieval miss |", "|---|---|---|"]
for c in CATS[True]:
    L.append(f"| {c} | {fmt(S['by_retrieval_prefixed']['hit'][c])} | {fmt(S['by_retrieval_prefixed']['miss'][c])} |")
L += ["", "## Per clause type (counts)", "", "| clause | present correct / n | absent made-up / n |", "|---|---|---|"]
for c, d in sorted(S["per_clause"].items(), key=lambda x: -(x[1]["absent_made_up"] / max(x[1]["absent_n"], 1))):
    L.append(f"| {c} | {d['present_correct']}/{d['present_n']} | {d['absent_made_up']}/{d['absent_n']} |")
L += ["", "Other: " + json.dumps(S["other"])]
Path(f"results/step2_{SPLIT}_summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
