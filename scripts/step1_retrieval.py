"""Step 1d: recall@k on DEV, overall and per clause type, with 95% bootstrap CIs.

Query = the CUAD question text for each clause type (untuned baseline). Search is limited to
the contract being asked about. Only clause-present pairs are scored. Output goes to
results/step1_dev_retrieval.{json,md}.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from legal_rag.cli import QUERY_PROMPT, embed
from legal_rag import research as R

KS = (1, 3, 5, 10)
OUT = Path("results")
OUT.mkdir(exist_ok=True)

split = R.load_split()
dev = set(split["dev"])
meta = json.loads((R.INDEX_DIR / "meta.json").read_text())

questions = {}
for p in R.load_cuad():
    questions.setdefault(p["clause"], p["question"])
clauses = sorted(questions)
qv = embed([QUERY_PROMPT.format(questions[c]) for c in clauses], meta["dims"])
q_vecs = dict(zip(clauses, qv))

rows = R.retrieval_eval(dev, q_vecs, KS)
groups = [r["title"] for r in rows]

summary = {"split": "dev", "n_pairs": len(rows), "n_contracts": len(set(groups)),
           "query": "CUAD question text", "overall": {}, "per_clause": {}}
for k in KS:
    m, lo, hi = R.bootstrap_ci([r[f"hit@{k}"] for r in rows], groups)
    summary["overall"][f"recall@{k}"] = [m, lo, hi]
    summary["overall"][f"chance@{k}"] = float(np.mean([r[f"chance@{k}"] for r in rows]))
summary["overall"]["no_overlapping_chunk"] = sum(r["n_rel"] == 0 for r in rows)
summary["overall"]["median_chunks_per_contract"] = float(np.median([r["n_chunks"] for r in rows]))

by_clause = defaultdict(list)
for r in rows:
    by_clause[r["clause"]].append(r)
for c, rs in sorted(by_clause.items()):
    d = {"n": len(rs)}
    for k in KS:
        d[f"recall@{k}"] = list(R.bootstrap_ci([r[f"hit@{k}"] for r in rs]))
        d[f"chance@{k}"] = float(np.mean([r[f"chance@{k}"] for r in rs]))
    summary["per_clause"][c] = d

(OUT / "step1_dev_retrieval.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))

fmt = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
lines = ["| clause | n | recall@1 | recall@5 | chance@5 | recall@10 |", "|---|---|---|---|---|---|"]
for c, d in sorted(summary["per_clause"].items(), key=lambda x: x[1]["recall@5"][0]):
    lines.append(f"| {c} | {d['n']} | {fmt(d['recall@1'])} | {fmt(d['recall@5'])} | "
                 f"{d['chance@5']:.2f} | {fmt(d['recall@10'])} |")
(OUT / "step1_dev_retrieval.md").write_text("\n".join(lines) + "\n")

o = summary["overall"]
print(f"dev pairs={len(rows)} contracts={summary['n_contracts']} "
      f"median chunks/contract={o['median_chunks_per_contract']}")
for k in KS:
    print(f"recall@{k}: {fmt(o[f'recall@{k}'])}   chance@{k}: {o[f'chance@{k}']:.2f}")
print("pairs with no overlapping chunk:", o["no_overlapping_chunk"])
print("\n".join(lines))
