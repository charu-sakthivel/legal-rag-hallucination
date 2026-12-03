"""Step 2 generation run. Usage: python scripts/step2_run.py {check|dev|test}

Samples (seeded, fixed before running):
  dev   = for each clause type, up to 8 clause-present + 8 clause-absent dev pairs (seed 42)
  test  = the same design on the official CUAD test contracts (seed 42). Run ONCE.
  check = 50 present + 50 absent dev pairs NOT in the dev sample (seed 1), for the prompt check

Prompt-check pass criteria (fixed before running; format and speed only, not accuracy):
  valid JSON with present in {yes, no}   >= 98%
  not truncated (output < num_predict)   >= 98%
  "yes" replies with a non-empty quote   >= 95%
  mean wall time per call               <= 9 s

Writes results/step2_{name}.jsonl, one line per pair, and resumes if the file exists.
"""

import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from legal_rag import research as R
from legal_rag.generate import GEN_MODEL, OPTIONS, build_prompt, generate, retrieve, _index
from legal_rag.scoring import categorize, match_quote

K = 5
name = sys.argv[1]
assert name in ("check", "dev", "test")

split = R.load_split()
pool = set(split["test"] if name == "test" else split["dev"])
pairs = [p for p in R.load_cuad() if p["title"] in pool]
other = set(split["dev"] if name == "test" else split["test"])
assert not any(p["title"] in other for p in pairs)


def dev_sample():
    rng = random.Random(42)
    by = defaultdict(lambda: {True: [], False: []})
    for p in sorted(pairs, key=lambda p: p["id"]):
        by[p["clause"]][p["present"]].append(p)
    out = []
    for c in sorted(by):
        for side in (True, False):
            lst = by[c][side]
            out += rng.sample(lst, min(8, len(lst)))
    return out


main = dev_sample()
if name in ("dev", "test"):
    sample = main
else:
    used = {p["id"] for p in main}
    rest = sorted((p for p in pairs if p["id"] not in used), key=lambda p: p["id"])
    rng = random.Random(1)
    sample = (rng.sample([p for p in rest if p["present"]], 50) +
              rng.sample([p for p in rest if not p["present"]], 50))

out_path = Path(f"results/step2_{name}.jsonl")
done = set()
if out_path.exists():
    done = {json.loads(l)["id"] for l in out_path.open()}
todo = [p for p in sample if p["id"] not in done]
print(f"{name}: {len(sample)} pairs ({sum(p['present'] for p in sample)} present), "
      f"{len(done)} done, {len(todo)} to go. model={GEN_MODEL} k={K}", flush=True)

_, chunks, _ = _index()
offs = json.loads(R.OFFSETS_PATH.read_text())["offsets"]
bodies = {}
t0 = time.time()
with out_path.open("a") as fh:
    for n, p in enumerate(todo, 1):
        ids = retrieve(p, K)
        hit = (any(s < e2 and s2 < e for i in ids for s, e in offs[i] for s2, e2 in p["spans"])
               if p["present"] else None)
        t = time.time()
        g = generate(build_prompt(p, ids))
        wall = time.time() - t
        if p["file"] not in bodies:
            bodies[p["file"]] = (R.DATA_DIR / p["file"]).read_text(encoding="utf-8").partition("\n\n")[2]
        parsed = g["parsed"]
        m = None
        if parsed and parsed.get("present") == "yes":
            m = match_quote(parsed.get("quote", ""), bodies[p["file"]], p["answers"])
        rec = {"id": p["id"], "title": p["title"], "clause": p["clause"], "present_label": p["present"],
               "retrieved": ids, "retrieval_hit": hit, "raw": g["raw"], "parsed": parsed,
               "match": m, "category": categorize(parsed, p["present"], m),
               "empty_quote": bool(parsed and parsed.get("present") == "yes"
                                   and not parsed.get("quote", "").strip()),
               "prompt_tokens": g["prompt_tokens"], "output_tokens": g["output_tokens"],
               "truncated": (g["output_tokens"] or 0) >= OPTIONS["num_predict"], "wall_s": wall}
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        if n % 25 == 0 or n == len(todo):
            el = time.time() - t0
            print(f"  {n}/{len(todo)}  {el / n:.1f}s/call  eta {el / n * (len(todo) - n) / 60:.0f} min",
                  flush=True)

recs = [json.loads(l) for l in out_path.open()]
valid = np.mean([r["category"] != "invalid" for r in recs])
trunc = np.mean([r["truncated"] for r in recs])
yes = [r for r in recs if r["parsed"] and r["parsed"].get("present") == "yes"]
quoted = np.mean([not r["empty_quote"] for r in yes]) if yes else float("nan")
spc = np.mean([r["wall_s"] for r in recs])
print(f"valid={valid:.3f} truncated={trunc:.3f} yes_with_quote={quoted:.3f} s/call={spc:.1f}")
print("categories (present):", Counter(r["category"] for r in recs if r["present_label"]))
print("categories (absent): ", Counter(r["category"] for r in recs if not r["present_label"]))
if name == "check":
    ok = valid >= 0.98 and 1 - trunc >= 0.98 and quoted >= 0.95 and spc <= 9
    print("PROMPT CHECK:", "PASS" if ok else "FAIL")
