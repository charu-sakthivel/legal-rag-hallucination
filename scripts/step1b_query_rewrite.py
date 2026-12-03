"""Step 1b (DEV only): original CUAD question vs plain-question rewrite, plus a first-page check.

Outputs go to results/step1b_dev_query_rewrite.{json,md}. The chosen query per clause type
goes to results/query_choice.json.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from legal_rag.cli import QUERY_PROMPT, embed
from legal_rag import research as R
from legal_rag.queries import MIN_N_PER_CLAUSE, PLAIN

KS = (1, 5, 10)
FOCUS = ["Parties", "Document Name", "Agreement Date"]
OUT = Path("results")

dev = set(R.load_split()["dev"])
meta = json.loads((R.INDEX_DIR / "meta.json").read_text())
pairs = R.load_cuad()
orig_q = {}
for p in pairs:
    orig_q.setdefault(p["clause"], p["question"])
clauses = sorted(orig_q)
assert set(PLAIN) == set(clauses)


def qvecs(texts):
    return dict(zip(clauses, embed([QUERY_PROMPT.format(texts[c]) for c in clauses], meta["dims"])))


V = {"orig": qvecs(orig_q), "plain": qvecs(PLAIN)}
rows = {v: R.retrieval_eval(dev, V[v], KS) for v in V}
assert [r["id"] for r in rows["orig"]] == [r["id"] for r in rows["plain"]]
groups = [r["title"] for r in rows["orig"]]
fmt = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
fmtd = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"

# ---- overall, with a paired difference (cluster bootstrap over contracts)
overall = {}
for k in KS:
    o = [r[f"hit@{k}"] for r in rows["orig"]]
    p = [r[f"hit@{k}"] for r in rows["plain"]]
    overall[k] = {"orig": R.bootstrap_ci(o, groups), "plain": R.bootstrap_ci(p, groups),
                  "diff": R.bootstrap_ci(np.subtract(p, o), groups)}

# ---- per clause type
per = {}
idx = defaultdict(list)
for i, r in enumerate(rows["orig"]):
    idx[r["clause"]].append(i)
for c, ii in idx.items():
    o = [rows["orig"][i]["hit@5"] for i in ii]
    p = [rows["plain"][i]["hit@5"] for i in ii]
    per[c] = {"n": len(ii), "orig@5": R.bootstrap_ci(o), "plain@5": R.bootstrap_ci(p),
              "diff@5": R.bootstrap_ci(np.subtract(p, o)),
              "chance@5": float(np.mean([rows["orig"][i]["chance@5"] for i in ii])),
              "frac_rel_chunk0": float(np.mean([rows["orig"][i]["rel_chunk0"] for i in ii])),
              "frac_only_chunk0": float(np.mean([rows["orig"][i]["only_chunk0"] for i in ii])),
              "median_chunk0_rank_orig": float(np.median([rows["orig"][i]["chunk0_rank"] for i in ii])),
              "median_chunk0_rank_plain": float(np.median([rows["plain"][i]["chunk0_rank"] for i in ii])),
              "median_n_chunks": float(np.median([rows["orig"][i]["n_chunks"] for i in ii]))}

# ---- selection (rule in legal_rag/queries.py)
global_winner = "plain" if overall[5]["plain"][0] > overall[5]["orig"][0] else "orig"
choice = {}
for c, d in per.items():
    if d["n"] < MIN_N_PER_CLAUSE or d["plain@5"][0] == d["orig@5"][0]:
        choice[c] = global_winner
    else:
        choice[c] = "plain" if d["plain@5"][0] > d["orig@5"][0] else "orig"
chosen_q = {c: (PLAIN[c] if v == "plain" else orig_q[c]) for c, v in choice.items()}
(OUT / "query_choice.json").write_text(json.dumps(
    {"rule": "per clause: higher dev recall@5; ties or n<10 -> global dev winner",
     "global_winner": global_winner, "choice": choice, "queries": chosen_q}, indent=1))

# Recall of the chosen mix on dev. It is optimistic, because the same data chose it.
by_id = {v: {r["id"]: r for r in rows[v]} for v in V}
mix = {k: R.bootstrap_ci([by_id[choice[r["clause"]]][r["id"]][f"hit@{k}"] for r in rows["orig"]], groups)
       for k in KS}

# ---- first-page check
# (1) Where do the answers sit? (per[c]["frac_rel_chunk0"] above)
# (2) Does the answer's position predict failure in OTHER clause types? Compare pairs whose only
#     relevant chunk is chunk 0 with all other pairs, leaving out the three focus types.
pos = {}
for v in V:
    rs = [r for r in rows[v] if r["clause"] not in FOCUS]
    a = [r["hit@5"] for r in rs if r["only_chunk0"]]
    b = [r["hit@5"] for r in rs if not r["only_chunk0"]]
    pos[v] = {"only_chunk0": (len(a), R.bootstrap_ci(a) if a else None),
              "elsewhere": (len(b), R.bootstrap_ci(b))}
# (3) Is chunk 0 ranked low in general? Find its rank percentile for every dev contract x every
#     query, keeping only pairs where chunk 0 is NOT relevant (rank 1 = top, 0 = top, 1 = bottom).
vecs = np.load(R.INDEX_DIR / "vectors.npy")
chunks = [json.loads(l) for l in open(R.INDEX_DIR / "chunks.jsonl", encoding="utf-8")]
offs = json.loads(R.OFFSETS_PATH.read_text())["offsets"]
rows_by_file = defaultdict(list)
for i, ch in enumerate(chunks):
    rows_by_file[ch["file"]].append(i)
pct = {v: [] for v in V}
for p in pairs:
    if p["title"] not in dev:
        continue
    rr = rows_by_file[p["file"]]
    c0 = next(i for i in rr if chunks[i]["chunk"] == 0)
    if any(s < e2 and s2 < e for s, e in offs[c0] for s2, e2 in p["spans"]):
        continue
    for v in V:
        sc = vecs[rr] @ V[v][p["clause"]]
        rank = int((sc > sc[rr.index(c0)]).sum())
        pct[v].append(rank / (len(rr) - 1))
pct_summary = {v: {"n": len(x), "mean_pct": R.bootstrap_ci(x)} for v, x in pct.items()}

res = {"overall": {str(k): v for k, v in overall.items()}, "per_clause": per,
       "global_winner": global_winner, "choice": choice,
       "chosen_mix_dev": {str(k): v for k, v in mix.items()},
       "position_other_clauses": pos, "chunk0_rank_pct_when_irrelevant": pct_summary}
(OUT / "step1b_dev_query_rewrite.json").write_text(json.dumps(res, indent=1))

L = ["## Overall (dev, 1,402 clause-present pairs; CI = cluster bootstrap over contracts)", "",
     "| k | CUAD question | plain question | difference (plain − CUAD) |", "|---|---|---|---|"]
for k in KS:
    L.append(f"| {k} | {fmt(overall[k]['orig'])} | {fmt(overall[k]['plain'])} | {fmtd(overall[k]['diff'])} |")
L += ["", f"Chosen mix on dev (optimistic, since dev chose it): " +
      ", ".join(f"recall@{k} {fmt(mix[k])}" for k in KS), "",
      "## Per clause type, recall@5 (CI = bootstrap over pairs)", "",
      "| clause | n | CUAD | plain | diff | chance | answer in chunk 0 | only chunk 0 | median rank of chunk 0 (CUAD / plain) | chosen |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for c, d in sorted(per.items(), key=lambda x: x[1]["diff@5"][0]):
    L.append(f"| {c} | {d['n']} | {fmt(d['orig@5'])} | {fmt(d['plain@5'])} | {fmtd(d['diff@5'])} | "
             f"{d['chance@5']:.2f} | {d['frac_rel_chunk0']:.2f} | {d['frac_only_chunk0']:.2f} | "
             f"{d['median_chunk0_rank_orig']:.0f} / {d['median_chunk0_rank_plain']:.0f} "
             f"(of ~{d['median_n_chunks']:.0f}) | {choice[c]} |")
L += ["", "## First-page check", "",
      "Recall@5 in the other 38 clause types, split by where the answer is:", ""]
for v in V:
    (na, a), (nb, b) = pos[v]["only_chunk0"], pos[v]["elsewhere"]
    L.append(f"- {v}: answer only in chunk 0: n={na}, {fmt(a) if a else 'n/a'}; "
             f"answer elsewhere: n={nb}, {fmt(b)}")
L += ["", "Rank percentile of chunk 0 when it is NOT relevant (0 = top, 1 = bottom, 0.5 = random):", ""]
for v, d in pct_summary.items():
    L.append(f"- {v}: n={d['n']}, mean {fmt(d['mean_pct'])}")
(OUT / "step1b_dev_query_rewrite.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
