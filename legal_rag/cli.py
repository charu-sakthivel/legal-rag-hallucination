"""legal-rag: download legal contracts, embed them with EmbeddingGemma, and search semantically.

Commands:
  download   Fetch the CUAD contract corpus (510 real commercial contracts, CC BY 4.0)
  index      Chunk contracts and embed them with EmbeddingGemma via Ollama
  search     Semantic search over the indexed chunks
  stats      Show what's in the index
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("LEGAL_RAG_HOME", Path.cwd()))
DATA_DIR = ROOT / "data" / "contracts"
INDEX_DIR = ROOT / "index"
CUAD_URL = "https://github.com/TheAtticusProject/cuad/raw/main/data.zip"
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
MODEL = os.environ.get("EMBED_MODEL", "embeddinggemma")

# EmbeddingGemma is trained with task-specific prompts; using them improves retrieval quality.
QUERY_PROMPT = "task: search result | query: {}"
DOC_PROMPT = "title: {} | text: {}"


# ---------------------------------------------------------------- download

def cmd_download(args: argparse.Namespace) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading CUAD dataset from {CUAD_URL} ...")
    with urllib.request.urlopen(CUAD_URL) as resp:
        blob = resp.read()
    print(f"  got {len(blob) / 1e6:.1f} MB")

    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        name = next(n for n in zf.namelist() if n.endswith("CUADv1.json"))
        cuad = json.loads(zf.read(name))

    docs = cuad["data"]
    if args.limit:
        docs = docs[: args.limit]
    for doc in docs:
        title = doc["title"]
        text = "\n".join(p["context"] for p in doc["paragraphs"])
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", title)[:150]
        (DATA_DIR / f"{safe}.txt").write_text(f"{title}\n\n{text}", encoding="utf-8")
    print(f"Wrote {len(docs)} contracts to {DATA_DIR}")


# ---------------------------------------------------------------- embedding

def embed(texts: list[str], dims: int | None = None) -> np.ndarray:
    """Embed a batch of texts with Ollama's /api/embed; returns L2-normalised vectors."""
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/embed",
        data=json.dumps({"model": MODEL, "input": texts}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            vecs = np.asarray(json.load(resp)["embeddings"], dtype=np.float32)
    except urllib.error.URLError as e:
        sys.exit(f"Could not reach Ollama at {OLLAMA_URL} ({e}). Is `ollama serve` running "
                 f"and `ollama pull {MODEL}` done?")
    if dims:  # EmbeddingGemma supports Matryoshka truncation (768 -> 512/256/128)
        vecs = vecs[:, :dims]
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split on paragraph boundaries into ~size-char chunks with some overlap."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        while len(p) > size:  # hard-split very long paragraphs
            chunks.append(p[:size])
            p = p[size - overlap:]
        if len(cur) + len(p) + 1 > size and cur:
            chunks.append(cur)
            cur = cur[-overlap:] + "\n" + p
        else:
            cur = f"{cur}\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


# ---------------------------------------------------------------- index

def cmd_index(args: argparse.Namespace) -> None:
    files = sorted(DATA_DIR.glob("*.txt"))
    if not files:
        sys.exit("No contracts found. Run `legal-rag download` first.")
    if args.limit:
        files = files[: args.limit]

    records = []
    for f in files:
        title, _, body = f.read_text(encoding="utf-8").partition("\n\n")
        for i, c in enumerate(chunk_text(body, args.chunk_size, args.overlap)):
            records.append({"doc": title, "file": f.name, "chunk": i, "text": c})
    print(f"{len(files)} contracts -> {len(records)} chunks. Embedding with {MODEL} ...")

    vecs, t0 = [], time.time()
    for start in range(0, len(records), args.batch):
        batch = records[start: start + args.batch]
        vecs.append(embed([DOC_PROMPT.format(r["doc"], r["text"]) for r in batch], args.dims))
        done = start + len(batch)
        rate = done / (time.time() - t0)
        print(f"\r  {done}/{len(records)} chunks  ({rate:.1f}/s)", end="", flush=True)
    print()

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    np.save(INDEX_DIR / "vectors.npy", np.vstack(vecs))
    with open(INDEX_DIR / "chunks.jsonl", "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    meta = {"model": MODEL, "dims": args.dims or int(vecs[0].shape[1]), "chunks": len(records),
            "docs": len(files), "chunk_size": args.chunk_size, "overlap": args.overlap}
    (INDEX_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Index saved to {INDEX_DIR} in {time.time() - t0:.0f}s")


def load_index():
    if not (INDEX_DIR / "vectors.npy").exists():
        sys.exit("No index found. Run `legal-rag index` first.")
    vecs = np.load(INDEX_DIR / "vectors.npy")
    with open(INDEX_DIR / "chunks.jsonl", encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh]
    meta = json.loads((INDEX_DIR / "meta.json").read_text())
    return vecs, chunks, meta


# ---------------------------------------------------------------- search

def search(query: str, vecs, chunks, meta, k: int, doc_filter: str | None):
    q = embed([QUERY_PROMPT.format(query)], meta["dims"])[0]
    scores = vecs @ q  # cosine similarity (vectors are normalised)
    if doc_filter:
        mask = np.array([doc_filter.lower() in c["doc"].lower() for c in chunks])
        scores = np.where(mask, scores, -np.inf)
    top = np.argsort(-scores)[:k]
    return [(float(scores[i]), chunks[i]) for i in top if np.isfinite(scores[i])]


def print_results(results, width: int) -> None:
    if not results:
        print("No results.")
    for rank, (score, c) in enumerate(results, 1):
        snippet = " ".join(c["text"].split())
        if len(snippet) > width:
            snippet = snippet[:width] + " ..."
        print(f"\n[{rank}] score={score:.3f}  {c['doc']}  (chunk {c['chunk']})")
        print(f"    {snippet}")


def cmd_search(args: argparse.Namespace) -> None:
    vecs, chunks, meta = load_index()
    if args.json:
        res = search(args.query, vecs, chunks, meta, args.k, args.doc)
        print(json.dumps([{"score": s, **c} for s, c in res], indent=2))
        return
    if args.query:
        print_results(search(args.query, vecs, chunks, meta, args.k, args.doc), args.width)
        return
    print(f"Interactive search over {meta['chunks']} chunks from {meta['docs']} contracts. "
          "Empty line or Ctrl-D to quit.")
    while True:
        try:
            q = input("\nquery> ").strip()
        except EOFError:
            break
        if not q:
            break
        print_results(search(q, vecs, chunks, meta, args.k, args.doc), args.width)


def cmd_stats(args: argparse.Namespace) -> None:
    vecs, chunks, meta = load_index()
    print(json.dumps(meta, indent=2))
    print(f"vector matrix: {vecs.shape}, {vecs.nbytes / 1e6:.1f} MB")


# ---------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(prog="legal-rag", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="download the CUAD contract corpus")
    d.add_argument("--limit", type=int, help="only keep the first N contracts")
    d.set_defaults(func=cmd_download)

    i = sub.add_parser("index", help="chunk + embed contracts")
    i.add_argument("--limit", type=int, help="only index the first N contracts")
    i.add_argument("--chunk-size", type=int, default=1200, help="chars per chunk (default 1200)")
    i.add_argument("--overlap", type=int, default=200, help="chars of overlap (default 200)")
    i.add_argument("--batch", type=int, default=32, help="texts per embedding request")
    i.add_argument("--dims", type=int, choices=[128, 256, 512, 768],
                   help="truncate embeddings (Matryoshka) to save space")
    i.set_defaults(func=cmd_index)

    s = sub.add_parser("search", help="semantic search (interactive if no query given)")
    s.add_argument("query", nargs="?", help="search query")
    s.add_argument("-k", type=int, default=5, help="number of results (default 5)")
    s.add_argument("--doc", help="only search contracts whose title contains this text")
    s.add_argument("--width", type=int, default=400, help="snippet length in chars")
    s.add_argument("--json", action="store_true", help="output results as JSON")
    s.set_defaults(func=cmd_search)

    st = sub.add_parser("stats", help="show index info")
    st.set_defaults(func=cmd_stats)

    args = p.parse_args()
    if getattr(args, "json", False) and not args.query:
        p.error("--json requires a query")
    args.func(args)


if __name__ == "__main__":
    main()
