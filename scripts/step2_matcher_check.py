"""Check the quote matcher on CUAD labels only (no model output). Run before the dev run.

On dev contracts, for labeled answer texts of at least 3 words:
  1. exact label text                       -> should be in_contract and overlaps_label
  2. light edits (punctuation stripped, upper-cased, one word dropped, one word replaced)
                                            -> should still be in_contract
  3. the same answer text checked against a different dev contract
                                            -> should NOT be in_contract
     (skipped when the text also occurs in that contract: boilerplate)
  4. label text vs. a different labeled clause in the same contract -> overlap rate is reported
Output: results/step2_matcher_check.json
"""

import json
import random
import re
from pathlib import Path

from legal_rag import research as R
from legal_rag.scoring import match_quote, tokens

rng = random.Random(0)
dev = sorted(R.load_split()["dev"])
pairs = [p for p in R.load_cuad() if p["title"] in set(dev) and p["present"]]
bodies = {}


def body(f):
    if f not in bodies:
        bodies[f] = (R.DATA_DIR / f).read_text(encoding="utf-8").partition("\n\n")[2]
    return bodies[f]


items = [(p, a) for p in pairs for a in p["answers"] if len(tokens(a)) >= 3]
items = rng.sample(items, min(500, len(items)))
files = sorted({p["file"] for p in pairs})


def edit(a):
    w = a.split()
    kind = rng.choice(["punct", "upper", "drop", "replace"])
    if kind == "punct":
        return re.sub(r"[^\w\s]", "", a)
    if kind == "upper":
        return a.upper()
    i = rng.randrange(len(w))
    if kind == "drop" and len(w) > 3:
        return " ".join(w[:i] + w[i + 1:])
    return " ".join(w[:i] + ["XYZZY"] + w[i + 1:])


res = {"exact_in": 0, "exact_label": 0, "edit_in": 0, "other_in": 0, "other_n": 0, "n": len(items),
       "edit_fail_short": 0}
for p, a in items:
    b = body(p["file"])
    m = match_quote(a, b, p["answers"])
    res["exact_in"] += m["in_contract"]
    res["exact_label"] += m["overlaps_label"]
    e = match_quote(edit(a), b, p["answers"])
    res["edit_in"] += e["in_contract"]
    if not e["in_contract"]:
        res["edit_fail_short"] += len(tokens(a)) < 15
    other = rng.choice([f for f in files if f != p["file"]])
    ob = body(other)
    if " ".join(tokens(a)) in " ".join(tokens(ob)):
        continue
    res["other_n"] += 1
    res["other_in"] += match_quote(a, ob, [])["in_contract"]

# Rate at which a quote of one clause type overlaps the label of ANOTHER clause type in the same
# contract (how lenient overlaps_label is across clauses).
cross, cross_n = 0, 0
by_title = {}
for p in pairs:
    by_title.setdefault(p["title"], []).append(p)
for t, ps in by_title.items():
    for p in ps:
        for q in ps:
            if q["clause"] == p["clause"] or not p["answers"] or not q["answers"]:
                continue
            a = max(p["answers"], key=len)
            if len(tokens(a)) < 3 or set(map(tuple, p["spans"])) & set(map(tuple, q["spans"])):
                continue
            cross_n += 1
            cross += match_quote(a, body(p["file"]), q["answers"])["overlaps_label"]
res["cross_clause_overlap"] = cross / max(cross_n, 1)
res["cross_clause_n"] = cross_n

for k in ("exact_in", "exact_label", "edit_in"):
    res[k + "_rate"] = res[k] / res["n"]
res["other_in_rate"] = res["other_in"] / max(res["other_n"], 1)
Path("results/step2_matcher_check.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
