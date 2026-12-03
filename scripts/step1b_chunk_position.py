"""Step 1b first-page check (DEV only): average rank percentile of NON-relevant chunks by position.

The four preamble clause types (Parties, Document Name, Agreement Date, Effective Date) are left
out, so this measures how the questions of the other 37 types rank chunk 0 / 1 / 2 / middle /
last when that chunk does not hold their answer. 0 = top, 1 = bottom, 0.5 = random.
Output: results/step1b_chunk_position.json
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from legal_rag import research as R
from legal_rag.cli import QUERY_PROMPT, embed
from legal_rag.queries import PLAIN

PREAMBLE = {"Parties", "Document Name", "Agreement Date", "Effective Date"}
dev = set(R.load_split()["dev"])
pairs = R.load_cuad()
dims = json.loads((R.INDEX_DIR / "meta.json").read_text())["dims"]
orig = {}
for p in pairs:
    orig.setdefault(p["clause"], p["question"])
cl = sorted(orig)
V = {"orig": dict(zip(cl, embed([QUERY_PROMPT.format(orig[c]) for c in cl], dims))),
     "plain": dict(zip(cl, embed([QUERY_PROMPT.format(PLAIN[c]) for c in cl], dims)))}
vecs = np.load(R.INDEX_DIR / "vectors.npy")
chunks = [json.loads(l) for l in open(R.INDEX_DIR / "chunks.jsonl", encoding="utf-8")]
offs = json.loads(R.OFFSETS_PATH.read_text())["offsets"]
rbf = defaultdict(list)
for i, c in enumerate(chunks):
    rbf[c["file"]].append(i)

out = {}
for v in V:
    buck = defaultdict(list)
    for p in pairs:
        if p["title"] not in dev or p["clause"] in PREAMBLE:
            continue
        rr = rbf[p["file"]]
        n = len(rr)
        sc = vecs[rr] @ V[v][p["clause"]]
        rk = (-sc).argsort().argsort() / (n - 1)
        for j, i in enumerate(rr):
            if any(s < e2 and s2 < e for s, e in offs[i] for s2, e2 in p["spans"]):
                continue
            pos = chunks[i]["chunk"]
            buck[str(pos) if pos < 3 else ("last" if pos == n - 1 else "middle")].append(rk[j])
    out[v] = {b: {"n": len(x), "mean_rank_pct": R.bootstrap_ci(x, n_boot=500)} for b, x in buck.items()}
    print(v, {b: f"{d['mean_rank_pct'][0]:.2f} (n={d['n']})" for b, d in out[v].items()})
Path("results/step1b_chunk_position.json").write_text(json.dumps(out, indent=1))
