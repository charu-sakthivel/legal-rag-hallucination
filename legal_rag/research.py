"""Research utilities: CUAD labels, dev/test split, chunk offsets, retrieval eval.

All functions are deterministic. Nothing here calls the LLM.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import numpy as np

from .cli import DATA_DIR, INDEX_DIR, ROOT

CUAD_DIR = ROOT / "data" / "cuad"
SPLIT_PATH = ROOT / "data" / "split.json"
OFFSETS_PATH = INDEX_DIR / "chunk_offsets.json"

# CUAD's 25 agreement types, matched against the title. More specific keywords come first.
AGREEMENT_TYPES = [
    ("Strategic Alliance", r"strategic.?alliance"),
    ("Joint Venture", r"joint.?venture"),
    ("Co-Branding", r"co.?branding"),
    ("Non-Compete", r"non.?compet|non.?solicit"),
    ("IP", r"intellectual.?property"),
    ("Affiliate", r"affiliate"),
    ("Agency", r"agency"),
    ("Collaboration", r"collaboration"),
    ("Consulting", r"consult"),
    ("Development", r"development"),
    ("Distributor", r"distribut"),
    ("Endorsement", r"endorsement"),
    ("Franchise", r"franchise"),
    ("Hosting", r"hosting"),
    ("Maintenance", r"maintenance"),
    ("Manufacturing", r"manufactur"),
    ("Marketing", r"marketing"),
    ("Outsourcing", r"outsourc"),
    ("Promotion", r"promotion"),
    ("Reseller", r"resell"),
    ("Sponsorship", r"sponsor"),
    ("Supply", r"supply"),
    ("Transportation", r"transport"),
    ("License", r"licen[cs]e"),
    ("Service", r"service"),
]


def agreement_type(title: str) -> str:
    t = title.lower()
    for name, pat in AGREEMENT_TYPES:
        if re.search(pat, t):
            return name
    return "Other"


def contract_file(title: str) -> str:
    """Filename used by `legal-rag download` for a CUAD title."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", title)[:150] + ".txt"


# ---------------------------------------------------------------- labels

def load_cuad() -> list[dict]:
    """One record per contract-question pair, using CUAD expert labels as ground truth.

    Answer spans are character offsets into the contract body (file text after the title line).
    """
    data = json.loads((CUAD_DIR / "CUADv1.json").read_text())["data"]
    pairs = []
    for d in data:
        para = d["paragraphs"][0]  # CUAD v1: exactly one paragraph per contract
        for qa in para["qas"]:
            spans = sorted({(a["answer_start"], a["answer_start"] + len(a["text"]))
                            for a in qa["answers"]})
            pairs.append({
                "id": qa["id"],
                "title": d["title"],
                "file": contract_file(d["title"]),
                "clause": qa["id"].split("__")[-1],
                "question": qa["question"],
                "present": bool(spans),
                "spans": spans,
                "answers": [a["text"] for a in qa["answers"]],
            })
    return pairs


# ---------------------------------------------------------------- split

def make_split(seed: int = 42, n_dev: int = 100) -> dict:
    """Official CUAD test contracts are our test set. Dev is a sample of the official train
    contracts, stratified by agreement type (largest-remainder allocation)."""
    train = [d["title"] for d in json.loads((CUAD_DIR / "train_separate_questions.json").read_text())["data"]]
    test = [d["title"] for d in json.loads((CUAD_DIR / "test.json").read_text())["data"]]
    assert not set(train) & set(test)

    by_type = defaultdict(list)
    for t in sorted(train):
        by_type[agreement_type(t)].append(t)
    quotas = {k: n_dev * len(v) / len(train) for k, v in by_type.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    for k in sorted(quotas, key=lambda k: (-(quotas[k] - alloc[k]), k))[: n_dev - sum(alloc.values())]:
        alloc[k] += 1

    rng = random.Random(seed)
    dev = []
    for k in sorted(by_type):
        dev += rng.sample(by_type[k], alloc[k])
    return {
        "seed": seed,
        "source": "official CUAD test.json = test; dev = stratified sample of official train",
        "dev": sorted(dev),
        "test": sorted(test),
        "unused_train": sorted(set(train) - set(dev)),
    }


def load_split() -> dict:
    return json.loads(SPLIT_PATH.read_text())


# ---------------------------------------------------------------- chunk offsets

def _segments(pos: list[int], gap_ok: str, text: str) -> list[list[int]]:
    """Merge character positions into contiguous [start, end) segments of `text`.

    A gap that holds only whitespace (a paragraph break) does not split a segment. A gap over
    real text does: when cli.chunk_text hard-splits a long paragraph, it emits the pieces
    before the pending chunk, so that chunk can hold two non-adjacent parts of the contract.
    """
    pos = [p for p in pos if p >= 0]  # -1 marks a joining "\n" (not in the source)
    segs = [[pos[0], pos[0] + 1]]
    for p in pos[1:]:
        if text[segs[-1][1]:p].strip(gap_ok) == "":
            segs[-1][1] = p + 1
        else:
            segs.append([p, p + 1])
    return segs


def chunk_with_offsets(text: str, size: int, overlap: int) -> list[tuple[str, list[list[int]]]]:
    """Copy of cli.chunk_text that also returns each chunk's source segments in `text`.

    It tracks the source position of every character in the chunk. Then it merges the
    positions into contiguous [start, end) segments with _segments.
    """
    paras = []  # (stripped text, start offset)
    pos = 0
    for m in list(re.finditer(r"\n\s*\n", text)) + [None]:
        end = m.start() if m else len(text)
        raw = text[pos:end]
        s = raw.strip()
        if s:
            paras.append((s, pos + (len(raw) - len(raw.lstrip()))))
        if m:
            pos = m.end()

    out = []
    cur, cur_pos = "", []

    def emit(t, p):
        out.append((t, _segments(p, " \t\r\n\f\v", text)))

    for p, start in paras:
        p_pos = list(range(start, start + len(p)))
        while len(p) > size:
            emit(p[:size], p_pos[:size])
            p, p_pos = p[size - overlap:], p_pos[size - overlap:]
        if len(cur) + len(p) + 1 > size and cur:
            emit(cur, cur_pos)
            keep = cur[-overlap:]
            keep_pos = cur_pos[-overlap:]
            cur = keep + "\n" + p
            cur_pos = keep_pos + [-1] + p_pos
        elif cur:
            cur_pos = cur_pos + [-1] + p_pos
            cur = f"{cur}\n{p}"
        else:
            cur, cur_pos = p, p_pos
    if cur:
        emit(cur, cur_pos)
    return out


def build_offsets() -> dict:
    """Rebuild chunks with offsets and check they match the existing index one-to-one."""
    meta = json.loads((INDEX_DIR / "meta.json").read_text())
    with open(INDEX_DIR / "chunks.jsonl", encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh]

    rebuilt, cache = [], {}
    for c in chunks:
        if c["file"] not in cache:
            body = (DATA_DIR / c["file"]).read_text(encoding="utf-8").partition("\n\n")[2]
            cache[c["file"]] = chunk_with_offsets(body, meta["chunk_size"], meta["overlap"])
        rebuilt.append(cache[c["file"]])

    mismatches = 0
    offsets = []
    for c, per_file in zip(chunks, rebuilt):
        if c["chunk"] >= len(per_file) or per_file[c["chunk"]][0] != c["text"]:
            mismatches += 1
            offsets.append(None)
        else:
            offsets.append(per_file[c["chunk"]][1])
    n_rebuilt = sum(len(v) for v in cache.values())
    result = {"index_chunks": len(chunks), "rebuilt_chunks": n_rebuilt,
              "text_mismatches": mismatches, "offsets": offsets}
    OFFSETS_PATH.write_text(json.dumps(result))
    return result


# ---------------------------------------------------------------- retrieval eval

def chance_hit(n: int, m: int, k: int) -> float:
    """P(at least one of m relevant chunks is in k chunks drawn at random from n)."""
    k = min(k, n)
    return 1.0 - comb(n - m, k) / comb(n, k)


def retrieval_eval(contracts: set[str], q_vecs: dict[str, np.ndarray], ks=(1, 3, 5, 10)) -> list[dict]:
    """For each clause-present pair in `contracts`, rank only that contract's chunks by cosine
    similarity to the question. A pair is a hit@k when a top-k chunk's span overlaps a labeled
    span."""
    vecs = np.load(INDEX_DIR / "vectors.npy")
    with open(INDEX_DIR / "chunks.jsonl", encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh]
    offs = json.loads(OFFSETS_PATH.read_text())["offsets"]

    rows_by_file = defaultdict(list)
    for i, c in enumerate(chunks):
        rows_by_file[c["file"]].append(i)

    out = []
    for p in load_cuad():
        if p["title"] not in contracts or not p["present"]:
            continue
        rows = rows_by_file[p["file"]]
        rel = np.array([any(s < e2 and s2 < e for s, e in offs[i] for s2, e2 in p["spans"])
                        for i in rows])
        scores = vecs[rows] @ q_vecs[p["clause"]]
        order = np.argsort(-scores, kind="stable")
        first = int(np.argmax(rel[order])) + 1 if rel.any() else None  # 1-based rank of first hit
        c0 = next(j for j, i in enumerate(rows) if chunks[i]["chunk"] == 0)
        rec = {"id": p["id"], "title": p["title"], "clause": p["clause"],
               "n_chunks": len(rows), "n_rel": int(rel.sum()), "first_hit_rank": first,
               # Position diagnostics for the first-page analysis
               "rel_chunk0": bool(rel[c0]),
               "only_chunk0": bool(rel[c0] and rel.sum() == 1),
               "min_answer_start": p["spans"][0][0],
               "chunk0_rank": int(np.where(order == c0)[0][0]) + 1}
        for k in ks:
            rec[f"hit@{k}"] = int(first is not None and first <= k)
            rec[f"chance@{k}"] = chance_hit(len(rows), int(rel.sum()), k)
        out.append(rec)
    return out


def bootstrap_ci(values, groups=None, n_boot=2000, seed=0) -> tuple[float, float, float]:
    """Mean with a 95% percentile bootstrap CI. If `groups` is given, contracts are resampled
    (a cluster bootstrap) so that pairs from the same contract stay together."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.integers(0, len(v), (n_boot, len(v)))
        boots = v[idx].mean(axis=1)
    else:
        g = defaultdict(list)
        for x, gr in zip(v, groups):
            g[gr].append(x)
        sums = np.array([sum(x) for x in g.values()])
        cnts = np.array([len(x) for x in g.values()])
        idx = rng.integers(0, len(sums), (n_boot, len(sums)))
        boots = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def counts(pairs: list[dict], contracts: set[str] | None = None) -> dict:
    sel = [p for p in pairs if contracts is None or p["title"] in contracts]
    return {"contracts": len({p["title"] for p in sel}),
            "clause_types": len({p["clause"] for p in sel}),
            "pairs": len(sel),
            "present": sum(p["present"] for p in sel),
            "absent": sum(not p["present"] for p in sel)}


def type_counts(titles) -> Counter:
    return Counter(agreement_type(t) for t in titles)
