# Catching made-up answers in legal contract RAG

Independent Project by Charu Netra Sakthivel.

AI agents now act on people's behalf. For example, Meta's Muse, launched in the US in September 2026, fills out forms and makes purchases for its users. Systems like this are only safe if they know when they are wrong. This project tests that basic requirement in a smaller setting: an open model (gemma3:4b) answering questions about real contracts. When a clause is missing, does it admit it or invent an answer?

A small RAG system over commercial contracts. It uses EmbeddingGemma for retrieval and gemma3:4b (Q4_K_M, through Ollama) for answers, and runs on a MacBook. This project measures three things:

1. **Retrieval:** does search find the clauses that CUAD's experts labeled?
2. **Answers:** how often does gemma3:4b give answers the contract does not support, especially when the clause does **not** exist in the contract?
3. **Detection:** can a simple detector flag likely made-up answers before the user sees them?

**Short answer** (test split, 608 questions from 102 contracts):
- **Clause missing:** the model made up an answer 91% of the time. In 86% it quoted a real clause that was not the one asked for, and in 5% it invented text.
- **Clause present:** 63% of answers were correct. About half of the wrong answers came from retrieval misses (54 of 97). When retrieval missed the clause, 84% were wrong (54 of 64).
- **Detector:** a logistic-regression detector on seven cheap signals caught 61% of made-up answers, and 89% of its flags were real errors (AUROC 0.82 on both dev and test).
- **False flags:** the detector also flagged 14% of good test answers, above the 10% target set on dev.

Every step, decision and dev result, plus full tables, confidence intervals and methods, is in [RESULTS.md](RESULTS.md).

## Data

- **CUAD v1** ([Atticus Project](https://www.atticusprojectai.org/cuad), CC BY 4.0): 510 contracts from SEC EDGAR filings and 41 clause types. Each contract × clause type pair is labeled by experts with the clause's text spans; a pair with no span means the clause is absent. That gives 20,910 pairs: 6,702 present and 14,208 absent. The expert labels are the only ground truth; no manual labeling was done.
- **Split by contract** (`data/split.json`):
  - **Test:** the 102 contracts of CUAD's official test split.
  - **Dev:** 100 contracts drawn from the official train split with seed 42, stratified by agreement type (keyword match on the title).
- All choices were made on dev: query wording, scoring rules, prompt, detector signals, model and threshold. These were committed (commit `3ea76c6`) before the test set was used. Test was run once.

## Methods

**Retrieval.**
- Contracts are split into chunks of about 1,200 characters with 200 characters of overlap, embedded with EmbeddingGemma and searched by cosine similarity within the contract.
- The chunker joins paragraphs, so each chunk keeps a list of character spans in the source contract.
- recall@k = the share of clause-present pairs where at least one top-k chunk overlaps a labeled span. CIs come from a bootstrap over contracts.
- **Query wording:** each clause type gets one plain-English question (`legal_rag/queries.py`). On dev it was compared with the CUAD question text, and the better one was kept per clause type. The plain version won everywhere except Governing Law.

**Generation.**
- The top 5 chunks, the clause type, its CUAD definition and the plain question go to gemma3:4b.
- The model must return JSON `{present: yes/no, answer, quote}`.
- Settings: temperature 0, seed 42, 8k context.
- Sample: up to 8 present and 8 absent pairs per clause type. That gives 618 dev pairs (308 present / 310 absent) and 608 test pairs (296 / 312).

**Scoring** (automatic, against the CUAD spans; `legal_rag/scoring.py`).
- The quote is normalized and compared by word n-grams: bigrams for quotes under 15 words, trigrams otherwise.
- A quote is *in the contract* if at least 80% of its n-grams appear in the contract text.
- A quote *overlaps the label* under the **primary rule** if either:
  - at least 25% of its n-grams are in a labeled span, or
  - it contains at least 50% of a labeled span's bigrams.
- The **original rule** uses only the first condition. It is reported alongside the primary rule.
- **Clause present:** an answer is *correct* if it says yes and the quote overlaps the label. It is *wrong* if the quote is real contract text but not the labeled clause, *fabricated* if the quote is not in the contract, and *missed* if it says no.
- **Clause absent:** an answer is *correct* if it says no. It is *misattributed* if it says yes and quotes real contract text, and *fabricated* if it says yes and quotes text not in the contract. **Made-up** = misattributed + fabricated.
- Rates are shown per sampled pair with 95% bootstrap CIs over contracts. `results/step2_*_summary.md` also shows rates reweighted to the natural clause-type mix.

## Results

### Retrieval (dev)

| | recall@5 [95% CI] | chance |
|---|---|---|
| CUAD question wording | 0.59 [0.57, 0.61] | 0.20 |
| Plain wording (chosen on dev) | 0.73 [0.71, 0.75] | 0.20 |

These are over all 1,402 clause-present dev pairs. The plain-wording figure is optimistic because dev chose it. Parties and Document Name stay near chance with either wording. Full recall@k was not run on test. In the test answer sample, 78% of clause-present pairs had the labeled clause in the top 5, compared with 79% in the dev sample.

### Answers

95% CIs from a bootstrap over contracts; rates are per sampled pair.

| | dev (618 pairs) | test (608 pairs) |
|---|---|---|
| **Clause absent:** made-up | 0.92 [0.89, 0.95] | 0.91 [0.88, 0.94] |
| … misattributed / fabricated | 0.88 / 0.04 | 0.86 / 0.05 |
| … correct ("no") | 0.07 [0.04, 0.10] | 0.09 [0.05, 0.12] |
| **Clause present:** correct (primary rule) | 0.63 [0.58, 0.68] | 0.63 [0.58, 0.69] |
| wrong (primary rule) | 0.33 [0.29, 0.38] | 0.33 [0.27, 0.38] |
| correct (original rule) | 0.60 [0.55, 0.66] | 0.57 [0.51, 0.63] |
| correct, retrieval hit | 0.79 [0.74, 0.83] | 0.79 [0.74, 0.84] |
| wrong, retrieval miss | 0.86 [0.78, 0.94] | 0.84 [0.75, 0.92] |

The model said "yes" to 590 of 618 dev questions. Asking whether the clause exists does not, on its own, stop it from answering.

### Detector

**Population:** answers that make a claim ("yes"). **Target:** *bad* = not correct under the primary rule.

**Signals** (fixed before any were computed; higher = more likely bad):
- S1: retrieval strength
- S2: retrieval margin over the contract's median chunk
- S3: quote–question embedding similarity
- S4: clause-keyword overlap in the quote
- S5: hedging words in the answer
- S6: share of the quote found in the retrieved chunks
- S7: rank of the chunk the quote came from

**Candidates:**
- B0: a clause-type prior, as a baseline
- C: logistic regression on S1–S7
- C2: C plus the clause-type prior as an extra feature

**Selection and threshold:**
- Candidates were scored with 5-fold cross-validation grouped by contract on dev.
- The selection rule was the highest AUROC, with a simpler candidate preferred if within 0.02. It picked C.
- C was refit on all of dev. Its threshold was fixed at the point where 10% of good dev answers are flagged (p ≥ 0.8473; `results/detector_C.json`).

| (primary rule) | dev (out-of-fold) | test (frozen model) |
|---|---|---|
| AUROC | 0.82 [0.78, 0.85] | 0.82 [0.78, 0.85] |
| good answers flagged (target ≤ 0.10) | 0.10 | 0.14 (n=187) |
| bad answers flagged | 0.44 | 0.53 (n=388) |
| made-up (clause absent) flagged | 0.50 | 0.61 (n=284) |
| wrong (clause present) flagged | 0.30 | 0.31 (n=104) |
| share of flags that are bad | 0.90 | 0.89 |
| clause-type baseline B0, AUROC | 0.54 [0.49, 0.59] | 0.59 [0.54, 0.64] |

- **Original rule, test:** AUROC 0.83 [0.79, 0.86]. It flags 11% of good and 52% of bad answers, and 92% of flags are bad.
- **Single signals:** the most useful are quote–question similarity (S3: 0.78 dev / 0.78 test), retrieval margin (S2: 0.77 / 0.75) and keyword overlap (S4: 0.76 / 0.75).
- **No better than chance:** hedging (S5) and grounding of the quote in the retrieved text (S6). Made-up answers quote real text from the context; it is just the wrong clause.

## Limitations

- **Absent labels are taken as complete.** A pair with no CUAD span is treated as "clause absent". If the annotators missed a clause, a correct answer would be scored as made-up, so the made-up rate is an upper bound to that extent. None of the absent cases were checked by hand.
- **The scoring rule changed on dev.** The original rule was fixed before the dev run. After the dev results, it was found to score short labels inside longer quotes as wrong, so the containment condition was added and made primary. The change was made on dev, before test, and was not tuned on test. Both rules are reported. Under the original rule, present-correct on test is 0.57 instead of 0.63.
- **The title leaks into the prompt.** The prompt header shows the filename-style CUAD title. On dev, the model copied it in 4 of 8 Document Name answers. Document Name results mostly reflect this leak plus weak retrieval, not the model's ability to find the contract name.
- **The threshold drifted on test.** The threshold was set to flag 10% of good dev answers, but it flagged 14% of good test answers. It was not adjusted after the test run. The higher catch rate on test (53% against 44% on dev) comes with this higher false-flag rate. The dev rates use a threshold chosen on the same out-of-fold scores, so they meet the 10% target by construction.
- **Scope:**
  - One model (gemma3:4b, 4-bit), one prompt, top-5 retrieval and greedy decoding.
  - Up to 8 + 8 pairs per clause type, so per-clause-type numbers are small-n.
  - Scoring is automatic n-gram matching against CUAD spans. It can mis-score paraphrases and partial quotes.

## Reproducing

Requires Ollama with `embeddinggemma` and `gemma3:4b`, plus `uv`.

```bash
ollama pull embeddinggemma && ollama pull gemma3:4b
uv sync
uv run legal-rag download          # CUAD contracts -> data/contracts/
uv run legal-rag index             # all 510 contracts (~20 min on an M4)
```

Research scripts are in `scripts/`; each writes to `results/`:

| step | script | what it does |
|---|---|---|
| 1 | `step1_retrieval.py`, `step1b_query_rewrite.py` | recall@k on dev; query wording choice |
| 2 | `step2_run.py {dev\|test}`, `step2_rescore.py`, `step2_analyze.py` | generate, score, summarize (dev run ≈ 2 h on an M4) |
| 3 | `step3_detector.py`, `step3_freeze_detector.py` | detector selection on dev; freeze model and threshold |
| 4 | `run_test.sh` | single test run: generate, score, apply frozen detector |

The original search CLI still works: `uv run legal-rag search "Can either party terminate without cause?"` (see `uv run legal-rag --help`).
