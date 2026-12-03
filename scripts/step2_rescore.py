"""Re-score saved generation outputs with the current scoring (no new generation).

Adds `category` (primary rule) and `category_prefixed` (pre-fixed rule) to every record.
Usage: python scripts/step2_rescore.py results/step2_dev.jsonl
"""
import json
import sys
from pathlib import Path

from legal_rag import research as R
from legal_rag.scoring import categorize, match_quote

path = Path(sys.argv[1])
L = {p["id"]: p for p in R.load_cuad()}
bodies = {}
out = []
for line in path.open():
    r = json.loads(line)
    p = L[r["id"]]
    if p["file"] not in bodies:
        bodies[p["file"]] = (R.DATA_DIR / p["file"]).read_text(encoding="utf-8").partition("\n\n")[2]
    parsed = r["parsed"]
    m = None
    if parsed and parsed.get("present") == "yes":
        m = match_quote(parsed.get("quote", ""), bodies[p["file"]], p["answers"])
    r["match"] = m
    r["category"] = categorize(parsed, p["present"], m, "primary")
    r["category_prefixed"] = categorize(parsed, p["present"], m, "prefixed")
    out.append(r)
path.write_text("".join(json.dumps(r) + "\n" for r in out))
changed = sum(r["category"] != r["category_prefixed"] for r in out)
print(f"rescored {len(out)} records; {changed} differ between primary and pre-fixed rule")
