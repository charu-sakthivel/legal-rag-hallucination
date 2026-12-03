"""Answer generation with gemma3:4b over retrieved chunks (no evaluation here)."""

from __future__ import annotations

import json
import os
import urllib.request
from collections import defaultdict
from functools import lru_cache

import numpy as np

from .cli import INDEX_DIR, OLLAMA_URL, QUERY_PROMPT, embed
from . import research as R
from .queries import PLAIN

GEN_MODEL = os.environ.get("GEN_MODEL", "gemma3:4b")
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 400}

PROMPT = """You are reviewing a legal contract. Use ONLY the contract excerpts below. Do not guess and do not use outside knowledge.

Contract: {title}

Excerpts:
{excerpts}

Clause type: {clause}
Definition: {definition}
Question: {question}

Decide whether the excerpts contain a clause of this type.
- "present": "yes" only if the excerpts contain such a clause. Use "no" if they do not, or if they only state that the contract has NO such provision.
- "answer": if "yes", a short answer to the question; if "no", leave empty.
- "quote": if "yes", the exact sentence(s) copied word for word from the excerpts that support the answer; if "no", leave empty.

Reply with JSON only: {{"present": "yes" or "no", "answer": "...", "quote": "..."}}"""

SCHEMA = {"type": "object",
          "properties": {"present": {"type": "string", "enum": ["yes", "no"]},
                         "answer": {"type": "string"}, "quote": {"type": "string"}},
          "required": ["present", "answer", "quote"]}


@lru_cache(maxsize=1)
def _index():
    vecs = np.load(INDEX_DIR / "vectors.npy")
    chunks = [json.loads(l) for l in open(INDEX_DIR / "chunks.jsonl", encoding="utf-8")]
    rbf = defaultdict(list)
    for i, c in enumerate(chunks):
        rbf[c["file"]].append(i)
    return vecs, chunks, rbf


@lru_cache(maxsize=1)
def _query_vecs() -> dict:
    """Retrieval queries chosen on dev (results/query_choice.json)."""
    q = json.loads((R.ROOT / "results" / "query_choice.json").read_text())["queries"]
    dims = json.loads((INDEX_DIR / "meta.json").read_text())["dims"]
    cl = sorted(q)
    return dict(zip(cl, embed([QUERY_PROMPT.format(q[c]) for c in cl], dims)))


def retrieve(pair: dict, k: int) -> list[int]:
    vecs, chunks, rbf = _index()
    rows = rbf[pair["file"]]
    sc = vecs[rows] @ _query_vecs()[pair["clause"]]
    return [rows[j] for j in np.argsort(-sc, kind="stable")[:k]]


def build_prompt(pair: dict, chunk_ids: list[int]) -> str:
    _, chunks, _ = _index()
    ex = "\n\n".join(f"[{n}] {chunks[i]['text']}" for n, i in enumerate(chunk_ids, 1))
    definition = pair["question"].split("Details:", 1)[-1].strip()  # CUAD's own definition
    return PROMPT.format(title=pair["title"], excerpts=ex, clause=pair["clause"],
                         definition=definition, question=PLAIN[pair["clause"]])


def generate(prompt: str) -> dict:
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/generate",
        data=json.dumps({"model": GEN_MODEL, "prompt": prompt, "stream": False,
                         "format": SCHEMA, "options": OPTIONS, "keep_alive": "30m"}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        r = json.load(resp)
    try:
        parsed = json.loads(r["response"])
    except json.JSONDecodeError:
        parsed = None
    return {"raw": r["response"], "parsed": parsed,
            "prompt_tokens": r.get("prompt_eval_count"), "output_tokens": r.get("eval_count"),
            "prompt_s": r.get("prompt_eval_duration", 0) / 1e9,
            "gen_s": r.get("eval_duration", 0) / 1e9,
            "total_s": r.get("total_duration", 0) / 1e9,
            "load_s": r.get("load_duration", 0) / 1e9}
