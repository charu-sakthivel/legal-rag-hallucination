"""Sensitivity check (DEV, added AFTER seeing dev results; not the pre-fixed rule).

Alternative overlaps_label: the pre-fixed rule, OR the quote contains >= 50% of the n-grams of
at least one labeled answer text. (The pre-fixed rule misses short labels, such as a date,
inside a longer quoted sentence.) Prints category counts under both rules for clause-present
pairs. Output: results/step2_sensitivity.json
"""
import json
from collections import Counter
from pathlib import Path
from legal_rag import research as R
from legal_rag.scoring import tokens, ngrams, categorize

L = {p["id"]: p for p in R.load_cuad()}
recs = [json.loads(l) for l in open("results/step2_dev.jsonl")]


def label_in_quote(quote, answers):
    qt = tokens(quote)
    for a in answers:
        at = tokens(a)
        if not at or not qt:
            continue
        n = min(2, len(at))
        la = ngrams(at, n)
        if len(la & ngrams(qt, n)) / len(la) >= 0.5:
            return True
    return False


out = {}
for clause_set, name in ((None, "all clause types"), ({"Agreement Date", "Effective Date", "Expiration Date", "Parties", "Document Name", "Governing Law"}, "short-label types")):
    before, after = Counter(), Counter()
    changed = Counter()
    for r in recs:
        if not r["present_label"] or (clause_set and r["clause"] not in clause_set):
            continue
        before[r["category"]] += 1
        m = dict(r["match"]) if r["match"] else None
        if m and m["in_contract"] and not m["overlaps_label"]:
            m["overlaps_label"] = label_in_quote(r["parsed"]["quote"], L[r["id"]]["answers"])
        c = categorize(r["parsed"], True, m)
        after[c] += 1
        if c != r["category"]:
            changed[r["clause"]] += 1
    out[name] = {"pre_fixed": before, "alternative": after, "changed_by_clause": changed}
    n = sum(before.values())
    print(f"{name} (n={n}): pre-fixed correct {before['correct']} ({before['correct']/n:.2f}) wrong {before['wrong']}"
          f" -> alternative correct {after['correct']} ({after['correct']/n:.2f}) wrong {after['wrong']}; changed: {dict(changed)}")
Path("results/step2_sensitivity.json").write_text(json.dumps(out, indent=1))

# Document Name: how often the answer copies the CUAD title given in the prompt header
dn = [r for r in recs if r["clause"] == "Document Name"]
copies = sum(L[r["id"]]["title"].lower()[:30] in (r["parsed"] or {}).get("answer", "").lower() for r in dn)
print(f"Document Name answers that copy the prompt's title header: {copies}/{len(dn)}")
