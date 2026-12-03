# legal-rag

Semantic search over real legal contracts using **EmbeddingGemma** (Google's 300M-parameter embedding model) running locally through Ollama.

**Data:** [CUAD](https://www.atticusprojectai.org/cuad) (Contract Understanding Atticus Dataset) has 510 commercial contracts from SEC EDGAR filings, such as distribution, license, franchise, JV, and endorsement agreements. It is licensed CC BY 4.0.

## Setup

```bash
ollama pull embeddinggemma      # ~620 MB
uv sync
```

## Usage

```bash
uv run legal-rag download                 # fetch CUAD -> data/contracts/*.txt (510 files)
uv run legal-rag index --limit 25         # embed first 25 contracts (~1 min on M4)
uv run legal-rag index                    # or all 510 (~30k chunks, ~20 min)

uv run legal-rag search "Can either party terminate without cause?"
uv run legal-rag search "non-compete restrictions" -k 10
uv run legal-rag search "liability cap" --doc "Distributor"   # filter by contract title
uv run legal-rag search "exclusivity" --json                  # machine-readable output
uv run legal-rag search                                       # interactive REPL
uv run legal-rag stats
```

Index options: `--chunk-size` (default 1200 chars), `--overlap` (200), `--batch` (32), and `--dims 128|256|512|768`. The `--dims` option uses Matryoshka truncation, so smaller vectors take less space with a small loss in quality.

## How it works

1. **Chunking:** Each contract is split on paragraph boundaries into chunks of about 1200 characters, and neighbouring chunks overlap.
2. **Embedding:** Chunks go to Ollama's `/api/embed` with EmbeddingGemma's document prompt `title: {contract} | text: {chunk}`. Queries use `task: search result | query: {q}`. These are the task prompts the model was trained with.
3. **Storage:** Vectors are L2-normalized and saved as `index/vectors.npy`, with the chunk text and metadata in `index/chunks.jsonl`.
4. **Search:** Cosine similarity is a single matrix-vector product, so no vector DB is needed at this scale.

Tip: Natural-language questions ("Which state's laws govern this agreement?") usually retrieve better than keyword fragments ("governing law").

Environment overrides: `OLLAMA_HOST`, `EMBED_MODEL`, and `LEGAL_RAG_HOME` (the base directory for `data/` and `index/`).
