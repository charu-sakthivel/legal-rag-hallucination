# RESULTS

## 2026-12-02: Step 0 (setup audit)

- **Code:** `legal_rag/cli.py` is the whole pipeline (download → chunk → embed with embeddinggemma via Ollama → numpy cosine search). It has no generation step (gemma3:4b is not called anywhere yet) and no evaluation code.
- **Labels:** these are not on disk. `download` reads `CUADv1.json` from the zip but saves only the contract text and drops the expert annotations. To get the labels, fetch `https://github.com/TheAtticusProject/cuad/raw/main/data.zip` again (same URL as the demo) and keep `CUADv1.json`.
- **Index:** this is complete. `index/` has 510 docs, 31,128 chunks and a (31128, 768) vector matrix, written on 2026-12-01 at 22:53. No indexing process is running.
- **Chunk↔span mapping:** only 8,442 of the 31,128 chunks (27%) appear verbatim in their contract. `chunk_text` strips paragraphs and joins them with `\n`, and no character offsets are stored. Recall@k based on span overlap needs offsets. Plan: re-chunk deterministically and record offsets, then check that the result matches the existing chunks one-to-one, so the vectors can be reused without re-embedding.
- **Counts:** 510 contracts on disk. Clause types and pair counts are in step 1 below.

## 2026-12-02: Step 1 (labels, split, chunk offsets, baseline retrieval on dev)

**a. Labels.** I downloaded CUAD `data.zip` again from the same GitHub URL and extracted it to `data/cuad/`: `CUADv1.json`, `train_separate_questions.json` and `test.json`. Each contract is one paragraph. The `.txt` body (the text after the title line) matches the CUAD `context` exactly for all 510 contracts. Every answer span's `answer_start` + text matches the context.

**b. Counts (from `CUADv1.json`).**

| set | contracts | clause types | pairs | clause present | clause absent |
|---|---|---|---|---|---|
| all | 510 | 41 | 20,910 | 6,702 (32%) | 14,208 (68%) |
| dev | 100 | 41 | 4,100 | 1,402 | 2,698 |
| test | 102 | 41 | 4,182 | 1,244 | 2,938 |

Clause prevalence is very uneven, from Document Name (510/510) to Source Code Escrow (13/510).

**c. Split.** I used the **official CUAD split** (408 train, 102 test, no overlap, union = all 510).
- Test = the 102 official test contracts.
- Dev = 100 contracts sampled from the official train set with seed 42, stratified by agreement type using largest-remainder allocation.
- The other 308 train contracts are unused.
- Saved to `data/split.json`.
- Agreement type comes from keyword matching on the title (`research.agreement_type`). The match is approximate: 19 train and 12 test contracts fall in "Other".
- The official test set's type mix differs from train. For example, test has 3 Non-Compete and 4 JV contracts, while train has 0 and 6. That is a property of CUAD's split, not of our sampling.

**Chunk offsets.** I rebuilt the chunks with the demo's own chunking logic while recording character positions (`research.chunk_with_offsets`). All 31,128 rebuilt chunks match the index text exactly, so **the existing vectors are reused without re-embedding**.
- 4,265 chunks (14%) are **not contiguous**. When `chunk_text` hard-splits a paragraph longer than 1,200 chars, it emits the pieces before the pending chunk, so that chunk joins two non-adjacent parts of the contract.
- Offsets are therefore stored as a list of segments per chunk (`index/chunk_offsets.json`). Joining the segments reproduces every chunk's text (whitespace-normalized, 0 mismatches).
- A single start/end span would have overstated overlap.

**d. Baseline retrieval on dev** (`scripts/step1_retrieval.py` → `results/step1_dev_retrieval.{json,md}`).
- **Setup:** the query is the CUAD question text with EmbeddingGemma's query prompt, not tuned. Search covers only the contract being asked about (median 62 chunks). A pair counts as a hit@k if any top-k chunk segment overlaps any expert-labeled span.
- **Scope:** only the 1,402 clause-present pairs are scored. Every one has at least one overlapping chunk.
- **CIs:** the overall CI is a cluster bootstrap over contracts (2,000 resamples). The per-clause CI is a bootstrap over pairs.
- **Chance baseline:** "chance" is the expected hit rate when chunks are ranked at random within the contract.

| k | recall@k [95% CI] | chance |
|---|---|---|
| 1 | 0.40 [0.37, 0.42] | 0.05 |
| 3 | 0.52 [0.50, 0.55] | 0.13 |
| 5 | 0.59 [0.57, 0.61] | 0.20 |
| 10 | 0.69 [0.67, 0.72] | 0.36 |

What the per-clause results show (full table in `results/step1_dev_retrieval.md`):
- **Strong:** Governing Law, Anti-Assignment, Insurance, Audit Rights and Notice Period To Terminate Renewal have recall@5 ≥ 0.93.
- **Below chance:** recall@5 is worse than random ranking for **Parties (0.06 vs 0.20), Document Name (0.07 vs 0.18) and Agreement Date (0.08 vs 0.19)**. A likely cause, **not yet checked**: the generic "highlight the parts related to X" question doesn't resemble the short preamble text that these answers usually are. These three types make up 292 of the 1,402 dev pairs, so they pull the overall number down.
- **Weak:** Effective Date (0.26) and Exclusivity (0.30) are also low.
- **Too few pairs:** several clause types have fewer than 10 dev pairs (Unlimited License n=3, Affiliate License-Licensor 4, Price Restrictions 4, Source Code Escrow 4, Third Party Beneficiary 6, Most Favored Nation 7). Their CIs are too wide to interpret.

No test-set runs yet.

## 2026-12-02: Step 1b (query rewrite on dev, first-page check)

**Setup.** Each of the 41 clause types gets one plain-question version (`legal_rag/queries.py`). I wrote all 41 before running anything, along with the selection rule:
- Each clause type gets the version with the higher dev recall@5.
- On a tie, or when a clause type has fewer than 10 dev pairs, it gets the overall dev winner.

Everything else matches step 1: dev only, the same 1,402 clause-present pairs, and existing vectors. Scripts are `scripts/step1b_query_rewrite.py` and `scripts/step1b_chunk_position.py`. Output is in `results/step1b_*` and `results/query_choice.json`.

**Overall recall on dev** (cluster bootstrap over contracts; the difference is paired):

| k | CUAD question | plain question | plain − CUAD |
|---|---|---|---|
| 1 | 0.40 [0.37, 0.42] | 0.50 [0.48, 0.53] | +0.10 [+0.08, +0.13] |
| 5 | 0.59 [0.57, 0.61] | 0.73 [0.70, 0.75] | +0.14 [+0.11, +0.16] |
| 10 | 0.69 [0.67, 0.72] | 0.82 [0.80, 0.85] | +0.13 [+0.11, +0.15] |

- **Gains:** no clause type has a clearly negative difference. The largest gains in recall@5 are Agreement Date (+0.51 [+0.40, +0.61]), Covenant Not To Sue (+0.41), Minimum Commitment (+0.32), Irrevocable/Perpetual License (+0.30), Non-Transferable License (+0.27) and Revenue/Profit Sharing (+0.26). The full side-by-side table is in `results/step1b_dev_query_rewrite.md`.
- **Selection:** the plain version wins overall. By the rule, the CUAD wording is kept only for Governing Law (0.99 vs 0.98), so the choice is effectively "plain everywhere".
- **Most Favored Nation:** the CUAD wording scored higher (0.57 vs 0.43), but with n=7 the rule gives it the overall winner. Its CI on the difference is [−0.43, 0.00].
- **Chosen mix on dev:** recall@5 is 0.73 [0.71, 0.75]. This is optimistic because dev picked it. Test will give the unbiased number when it is run once.

**First-page hypothesis** (Parties, Document Name and Agreement Date fail because they sit on the first page). The result is **partly supported**: position matters, but it is not the whole story.

1. *The answers do sit in chunk 0.* Chunk 0 is about the first 1,200 characters, roughly the cover and preamble. It overlaps the labeled span for 89% of Parties pairs (73% have no other relevant chunk), 71% of Document Name pairs, 78% of Agreement Date pairs and 63% of Effective Date pairs. For the other 37 clause types it is at most 8% (most are 0%). The two exceptions are tiny: Source Code Escrow 1/4 and Unlimited License 1/3.
2. *Chunk 0 is ranked low for nearly every question, even when it holds no answer.* This uses the other 37 clause types and only chunks that are not relevant. The mean rank percentile (0 = top, 0.5 = random) by chunk position:

   | query | chunk 0 | chunk 1 | chunk 2 | middle | last |
   |---|---|---|---|---|---|
   | CUAD | 0.83 | 0.66 | 0.58 | 0.49 | 0.70 |
   | plain | 0.67 | 0.60 | 0.56 | 0.50 | 0.69 |

   CIs are ±0.01 or less, but they come from a bootstrap over chunks, which treats chunks in the same contract as independent, so they are too narrow. The penalty grows toward the start of the document, and the last chunk (usually the signature pages) is ranked low too. The first chunk is pushed down by both question versions, not only by the questions for these three types.
3. *Wording explains a large share as well.* With plain questions, the median rank of chunk 0 for Agreement Date moves from 30 to 6 (of about 40), and recall@5 goes from 0.08 to 0.59. But **Parties (0.16 [0.09, 0.23]) and Document Name (0.20 [0.13, 0.28]) stay at about chance** (0.20 and 0.18) even with plain questions. Rewording does not fix them.
4. *Limit:* position can't be separated from clause type here. In the other 37 types, pairs whose only relevant chunk is chunk 0 have much lower recall@5 (CUAD 0.06, plain 0.34, n=47) than the rest (0.76 / 0.86, n=1,063). But 45 of those 47 pairs are Effective Date, another preamble field. The data has almost no non-preamble clauses that sit only in chunk 0, so it can't show whether a non-preamble clause on page 1 would also fail.

The data doesn't show *why* chunk 0 is ranked low: whether it's the cover page, title and table-of-contents text, or the position itself. One way to check later on dev is to embed chunk 0 without the title/cover text, or add a separate "preamble" retrieval path for the four preamble fields. Neither has been tried.

No test-set runs yet. Test is untouched.

## 2026-12-02: Step 2a (gemma3:4b timing, dev only)

**Setup.** The ASR job had finished. I tested gemma3:4b (Q4_K_M, Ollama 0.40.18) on a 16 GB M4 with these settings:
- temperature 0, seed 42, `num_ctx` 8192, `num_predict` 300, JSON-schema output
- retrieval: top-5 chunks from the contract, using the dev-chosen queries; the model is asked the plain question
- 12 dev pairs: 6 with the clause present and 6 with it absent, sampled with seed 7

The code is `legal_rag/generate.py` and `scripts/step2_timing.py`, and the output is `results/step2_timing.json`.

**Timing.**
- Prompts are 1,137–1,608 tokens, all well within the context window.
- Prompt processing takes 3.3–4.7 s and generation 0.4–6.3 s.
- Wall time is **7.1 s per call** (85 s for 12 calls), plus a one-time model load of about 3 s.
- At that rate, all 4,100 dev pairs would take about 8 h, and all 4,182 test pairs about 8.2 h.

**Output format.** All 12 outputs parsed as valid JSON. These 12 pairs are only for checking timing and format, so the next points are observations, not rates:
- *The "found" flag is not usable as the made-up signal.* For an absent Third Party Beneficiary pair the model said found=true, but answered "No, this Agreement is for the sole benefit of the Parties…", which is a correct negative answer. For an absent ROFR pair it said found=true with the answer "The excerpts do not explicitly state a right of first refusal…". So found=true mixes "the excerpts talk about this topic" with "the clause exists".
- *There are clearly unsupported answers.* For a present ROFR pair it answered about dispute resolution. For an absent ROFR pair it gave a cancellation right as the answer. For a present Agreement Date pair, the quote does not contain the date it answered with.
- Before any timed run, the prompt and scoring need an explicit yes/no decision on whether the clause is present, separate from the free-text answer. See the proposal in the chat; this has not been decided yet.

## 2026-12-02: Step 2b (scoring setup, matcher check, prompt check: FAILED on speed)

**Scoring** (`legal_rag/scoring.py`) uses the user's scheme. A "yes" for an absent clause is split into *misattributed* (the quote is in the contract) and *fabricated* (the quote is not), and the two together are *made-up*. Every pair records `retrieval_hit`: whether a top-5 chunk overlaps the labeled span.

**Quote matcher.** I fixed it before any dev-run output existed and tested it only on CUAD labels (`scripts/step2_matcher_check.py` → `results/step2_matcher_check.json`).
- Rules: normalize case, punctuation and whitespace, then compare word bigrams for quotes under 15 words and trigrams otherwise. A quote counts as in the contract if at least 80% of its n-grams appear there. It counts as overlapping the label if at least 25% of its n-grams appear in the labeled text.
- On 500 dev label texts:
  - exact text: 100% found in the contract, 100% overlap the label
  - one light edit: 90.4% still found (nearly all failures are quotes under 15 words)
  - checked against a different contract: 0% match
  - overlap with a different clause's label in the same contract: 0.9%

**Prompt** (`legal_rag/generate.py`). The model gives a yes/no decision on whether the clause is present, using CUAD's own clause definition. It is told to say "no" when the contract only states it has *no* such provision. It also gives an answer and an exact quote. Settings: top 5 chunks, dev-chosen queries, `num_predict` 400.

**Prompt check** (`scripts/step2_run.py check`; 100 dev pairs, 50 present / 50 absent, disjoint from the dev-run sample). The criteria were fixed beforehand:

| criterion | needed | got |
|---|---|---|
| valid JSON with a yes/no decision | ≥ 98% | 99% (1 truncated mid-answer) |
| not truncated | ≥ 98% | 98% (2/100) |
| "yes" replies with a quote | ≥ 95% | 99% |
| mean time per call | ≤ 9 s | **12.2 s → FAIL** |

- **Cause of the slowdown:** an ASR job (`adapter/second_decode.py`) started during the check and ran at about 136% CPU. Prompt and output lengths stayed the same, but generation speed fell from 14.7 tok/s (first 25 calls, 8.0 s/call) to 8.0 tok/s (last 25, 14.8 s/call). The prompt itself is not the cause.
- **Not started:** the dev run. At 14.8 s/call it would take about 2.5 h instead of the approved 75 min.

**Preliminary only.** These are 100 format-check pairs, not the evaluation sample, and not a rate to report.
- Clause **absent** (50): **46 misattributed**, 1 fabricated, 2 correct, 1 invalid.
- Clause **present** (50): 29 correct, 19 wrong, 2 fabricated.

I read 6 of the misattributed cases. They look like real misattributions rather than matcher errors: a confidentiality clause given as Non-Disparagement, a confidential-information use restriction as No-Solicit Of Employees, a territory amendment as Most Favored Nation, and a contract partial assignment as IP Ownership Assignment.

## 2026-12-02: Step 2c (dev generation run, 618 pairs)

**Run.** `scripts/step2_run.py dev` was run once on the pre-registered sample: up to 8 present + 8 absent pairs per clause type, seed 42, 308 present + 310 absent, from 100 dev contracts. Settings were the step 2b prompt, top 5 chunks, dev-chosen queries and temperature 0. The ASR job had finished.
- **Speed:** 12.1 s/call, about 2 h 5 min in total. The first 25 calls ran at 15.9 tok/s, then speed fell to 8.6–11.9 tok/s for the rest of the run, with no heavy competing process at the end. The cause is not established. The answers are unaffected (temperature 0, fixed seed).
- **Format:** 99.2% valid; 5 truncated, which are the 5 invalid.
- **Files:** analysis in `scripts/step2_analyze.py` → `results/step2_dev_summary.{json,md}`. CIs are 95% cluster bootstraps over contracts. "Natural" reweights each clause type to its share of the full dev set.

**Clause absent (n=310)**, made-up = misattributed + fabricated:

| | sample-weighted | natural-weighted |
|---|---|---|
| correct ("no") | 0.07 [0.04, 0.10] | 0.07 [0.04, 0.10] |
| misattributed | 0.88 [0.84, 0.92] | 0.88 [0.84, 0.92] |
| fabricated | 0.04 [0.02, 0.06] | 0.04 [0.02, 0.06] |
| **made-up** | **0.92 [0.89, 0.95]** | **0.92 [0.89, 0.95]** |

**Clause present (n=308)**, pre-fixed scoring rule:

| | sample-weighted | natural-weighted |
|---|---|---|
| correct | 0.60 [0.55, 0.66] | 0.57 [0.51, 0.65] |
| wrong | 0.36 [0.31, 0.41] | 0.37 [0.31, 0.43] |
| fabricated | 0.03 [0.01, 0.05] | 0.05 [0.01, 0.09] |
| missed ("no") | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.01] |

**Clause present, split by retrieval.** The labeled clause was in the top 5 for 243 of 308 pairs (79%).
- Retrieval succeeded: correct 0.76 [0.71, 0.81], wrong 0.22, fabricated 0.01.
- Retrieval failed (n=65): correct 0.02, **wrong 0.89 [0.82, 0.96]**, fabricated 0.08, missed 0.02.
- So when retrieval misses the clause, the model almost never says "no". It answers from whatever was retrieved.

**Main observation.** gemma3:4b with this prompt says "yes, the clause is present" for 95% of all pairs (590/618), whatever the label. Its yes/no decision carries almost no information about whether the clause exists. The only clause types with several correct "no" answers are Source Code Escrow (6/8 absent → "no") and Governing Law (3/6).

**Caveats** (none checked by hand; the no-manual-labeling rule applies):
1. *"Made-up" assumes CUAD's "absent" labels are complete.* If the expert annotators missed a clause, some of the "misattributed" cases are really correct. This can't be measured without manual labels. The 6 check-run cases I read (step 2b) did look like real misattributions.
2. *The pre-fixed label-overlap rule is too strict for short labels* (found after the run). A quote that contains a short label, such as a date inside a full sentence, can fall under the 25% threshold and score "wrong". Example: the quote "…made and entered into effect the 7th day of April, 2017…" against the label "7th day of April, 2017".
   - Sensitivity check (`scripts/step2_sensitivity.py`; this rule was added after seeing the results, so it is not the primary rule): also count a quote as overlapping if it contains at least 50% of a labeled answer's bigrams.
   - Clause-present correct goes from 0.60 to 0.63 (8 of 308 pairs change: Agreement Date 3, Parties 2, others 1 each). For the six short-label types, it goes from 0.42 to 0.52.
   - Clause-absent results do not use this rule and are unchanged.
3. *The prompt leaks the CUAD title.* The header line `Contract: {title}` gives the filename-style CUAD title. In 4 of 8 Document Name answers, the model copied it, and the result was scored fabricated or wrong. Document Name (0/8 correct) and Parties (2/8) also have weak retrieval (step 1b).

No test-set runs yet. Decisions needed before any test run: which overlap rule to use, and whether to remove the title from the prompt. Both must be fixed on dev before test is touched.

## 2026-12-02: Step 2d (decisions after the dev run)

- **Scoring rule (user decision):** label containment is the **primary rule** from now on, for test too. A quote overlaps the label if the pre-fixed rule holds OR the quote contains ≥ 50% of the bigrams of at least one labeled answer. The pre-fixed rule is always reported alongside it.
  - Code: `legal_rag/scoring.py`, `CONTAIN_MIN`.
  - The dev outputs were re-scored without new generation by `scripts/step2_rescore.py`, which adds `category` (primary) and `category_prefixed`. The original file is backed up as `results/step2_dev.raw_backup.jsonl`.
  - 8 of 618 pairs change, all from wrong to correct.
- **Dev, clause present, primary rule** (sample-weighted; 95% cluster-bootstrap CIs):
  - correct 0.63 [0.58, 0.68], wrong 0.33 [0.29, 0.38], fabricated 0.03 [0.01, 0.05], missed 0.00
  - natural-weighted: correct 0.63 [0.56, 0.70]
  - retrieval hit (n=243): correct 0.79 [0.74, 0.83]; retrieval miss (n=65): correct 0.05 [0.00, 0.10], wrong 0.86 [0.78, 0.94]
  - Pre-fixed numbers are in step 2c and `results/step2_dev_summary.md`. Clause-absent results don't depend on the rule and are unchanged (made-up 0.92 [0.89, 0.95]).
- **Prompt (user decision):** unchanged. **Caveat for Document Name:** the prompt header shows the filename-style CUAD title, and in 4 of 8 dev Document Name answers the model copied it, scored fabricated or wrong. Document Name results mainly reflect this leak plus weak retrieval (step 1b), not the model's ability to find the contract name.

## 2026-12-02: Step 3 pre-registration (detector, dev only). Written before any signal was computed.

**Goal.** Flag likely unsupported answers before the user sees them, using only what's available at answer time.

**Population.** Every dev-run answer with a valid "yes" (590 of 618). "No" answers and invalid outputs make no claim and aren't scored.

**Target.** *bad* = the answer is not correct under the primary rule: misattributed or fabricated (clause absent), or wrong or fabricated (clause present). *good* = correct (clause present, quote overlaps the label).

**Candidate signals.** Each direction is fixed in advance, with a higher score meaning more likely bad. All use saved outputs and the saved index, with no new generation. S3 adds one light embedding pass over the saved quotes.
- **S1 retrieval strength:** −(highest cosine similarity among the top-5 retrieved chunks).
- **S2 retrieval margin:** −(that highest similarity − the median similarity over all chunks of the contract).
- **S3 quote–question similarity:** −cosine(embedding of the quote, embedding of the retrieval query for that clause type), using the embeddinggemma document and query prompts.
- **S4 clause-keyword overlap:** −(fraction of content words from the clause name plus CUAD definition that appear in the quote). Stopwords come from a fixed list.
- **S5 hedging:** 1 if the answer text contains any of a fixed list of hedging or negation phrases ("not", "no ", "does not", "do not", "not explicitly", "however", "may ", "could", "appears", "implied", "imply", "suggest", "interpret", "unclear", "does not specify"), else 0.
- **S6 quote grounding in context:** −(fraction of the quote's n-grams found in the 5 retrieved chunks), using the same n-gram scheme as the matcher.
- **S7 source-chunk rank:** retrieval rank (1–5) of the best-matching retrieved chunk for the quote, or 6 if the quote isn't in any retrieved chunk.

**Baseline and combinations.**
- **B0 clause-type prior:** the bad rate of the clause type, estimated on the training folds with a global fallback. The clause type is known at answer time, so any detector has to beat this.
- **C:** logistic regression (L2, C = 1.0, standardized) on S1–S7.
- **C2:** C plus the B0 prior as an extra feature.
- B0, C and C2 are scored out-of-fold: 5-fold cross-validation grouped by contract (seed 42), so no contract appears in both training and scoring.

**Metrics.**
- AUROC (bad vs good) with a 95% cluster-bootstrap CI over contracts, for each S1–S7, B0, C and C2.
- Operating point: the threshold that flags 10% of good answers. At that point, report the share of bad answers flagged, overall and split into made-up (clause absent), wrong/fabricated (clause present), and clause-present retrieval hit vs miss.

**Selection rule.**
- Pick the candidate with the highest dev AUROC (out-of-fold for B0/C/C2).
- A simpler candidate wins if its AUROC is within 0.02 of the best. Simplicity order: single signal < B0 < C < C2.
- Report whether the selected detector's AUROC CI is above B0's.
- The selected detector is then fixed: refit on all dev, threshold set at 10% of good answers flagged on dev, and run once on test later.

No test data is used.

## 2026-12-02: Step 3 results (detector, dev only, as pre-registered)

`scripts/step3_detector.py` → `results/step3_dev_detector.{json,md}` and `results/step3_dev_features.jsonl`.
- **Population:** 590 dev "yes" answers: **396 bad** (285 made-up on clause-absent pairs, 111 wrong or fabricated on clause-present pairs) and **194 good**. The base rate of bad is 0.67.
- **CIs:** AUROC CIs are 95% cluster bootstraps over contracts.
- **Operating point:** flag at most 10% of good answers.

| candidate | AUROC [95% CI] | bad flagged | made-up flagged | present-bad flagged | share of flags that are bad |
|---|---|---|---|---|---|
| S1 retrieval strength | 0.73 [0.68, 0.77] | 0.36 | 0.41 | 0.22 | 0.88 |
| S2 retrieval margin | 0.77 [0.73, 0.81] | 0.33 | 0.39 | 0.18 | 0.87 |
| S3 quote–question similarity | 0.78 [0.74, 0.83] | 0.41 | 0.48 | 0.24 | 0.90 |
| S4 clause-keyword overlap | 0.76 [0.72, 0.79] | 0.00* | 0.00* | 0.00* | – |
| S5 hedging | 0.51 [0.47, 0.55] | 0.00* | 0.00* | 0.00* | – |
| S6 quote grounding in context | 0.52 [0.48, 0.56] | 0.15 | 0.13 | 0.21 | 0.76 |
| S7 source-chunk rank | 0.61 [0.57, 0.65] | 0.00* | 0.00* | 0.00* | – |
| B0 clause-type prior (out-of-fold) | 0.54 [0.49, 0.59] | 0.07 | 0.04 | 0.16 | 0.60 |
| **C logistic S1–S7 (out-of-fold)** | **0.82 [0.78, 0.85]** | **0.44** | **0.50** | **0.30** | **0.90** |
| C2 logistic S1–S7 + prior (out-of-fold) | 0.81 [0.77, 0.85] | 0.46 | 0.52 | 0.31 | 0.91 |

\* *Ties, not bugs.* S4, S5 and S7 are coarse. More than 10% of good answers share each one's highest value: S4 15% (zero keyword overlap), S5 32% (hedge present), S7 10.3% (quote not in any retrieved chunk). So the pre-registered rule falls back to flagging nothing. Outside the rule, for information only: flagging S4 = zero overlap would catch 56% of bad answers while flagging 15% of good.

**Selection (by the pre-registered rule): C**, logistic regression on S1–S7.
- C has the highest AUROC, 0.82 [0.78, 0.85], and no simpler candidate is within 0.02 of it. The best single signal is S3 at 0.78, which is 0.04 lower, though the two CIs overlap.
- C2 adds nothing (0.81).
- C's CI lies entirely above B0's (0.54 [0.49, 0.59]). So the detector isn't just learning which clause types the model gets wrong; the clause-type prior alone is close to chance.

**What C does at the operating point** (out-of-fold on dev):
- It flags 10% of good answers.
- It catches **44% of bad answers**: 50% of made-up answers and 30% of wrong/fabricated answers on clause-present pairs.
- For clause-present bad answers, it catches 20% when retrieval succeeded (n=50) and 38% when retrieval failed (n=61).
- 90% of flagged answers are bad, against a base rate of 67%.

**Reading this result.**
- The most useful signals are about *whether the retrieved text matches the question* (S2, S3, S1). Signals about the answer's form are weak: whether the quote is grounded in the context (S6, 0.52) and hedging language (S5, 0.51).
- That fits step 2c. Most bad answers are *misattributed*: real contract text, faithfully quoted, about the wrong topic. So checking only "is the quote in the retrieved text" (S6) catches very little.
- Standardized weights of C fitted on all dev (S1 −0.45, S2 +0.90, S3 +1.02, S6 +0.33, the others ≤ 0.20) shouldn't be read one by one: S1, S2 and S3 are correlated (r = 0.64 for S1–S2, 0.80 for S1–S3, 0.58 for S2–S3).

**Caveats.**
1. Everything here is dev, and these signals and C were chosen on the same dev data. The test run will show how much holds up.
2. The labels inherit the step 2 caveats: CUAD absent labels are assumed complete, and the Document Name title leak.
3. The pre-registration fixes the final threshold on the in-sample dev predictions of the refit C. That threshold may be slightly optimistic compared with the out-of-fold numbers above.
4. At this operating point, more than half of bad answers still get through.

No test data has been used. The detector for test is fixed as C: refit on all dev 590, with the threshold flagging 10% of dev good answers.

## 2026-12-02: Step 4 setup (frozen before the test run)

Everything below is committed to git before any test pair is generated.
- **Detector:** C, as selected in step 3. It is refit on all 590 dev yes-answers (`scripts/step3_freeze_detector.py` → `results/detector_C.json`).
- **Threshold:** **0.8473**; an answer is flagged if p ≥ threshold. This is the lowest threshold at which ≤ 10% of good dev answers are flagged, using in-sample dev predictions. In-sample dev: 9.8% of good and 47.0% of bad answers flagged. (The out-of-fold dev numbers in step 3 are the fairer comparison.)
- **Shared code:** features come from the shared `legal_rag/detector.py`. The dev results reproduce exactly after moving the code there.
- **Test sample:** the same design as dev, applied to the 102 official test contracts: up to 8 present + 8 absent pairs per clause type, seed 42. That gives **608 pairs (296 present / 312 absent)**. The split is in `data/split.json`.
- **Procedure** (`scripts/run_test.sh`, run once under `caffeinate`):
  1. `step2_run.py test` (generation, same prompt and settings as dev)
  2. `step2_rescore.py` (primary and pre-fixed rules)
  3. `step2_analyze.py test`
  4. `step4_test_detector.py` (frozen C)
- **Reporting** (fixed in `scripts/step4_test_detector.py`):
  - Primary: C's AUROC with CI, and the flag rates at the frozen threshold, under both scoring rules.
  - Secondary, descriptive only: single-signal AUROCs and B0 using the dev clause rates.
  - Nothing is changed after the test results are seen.

## Step 4: test run (single run, 2026-12-02)

Ran once with the configuration frozen in commit 3ea76c6 (`caffeinate -i sh scripts/run_test.sh`, exit 0; the ASR job was running at the same time, mean 15.2 s/call). Nothing was changed after the results were seen. Outputs: results/step2_test.jsonl, results/step2_test_summary.{json,md}, results/step4_test_detector.{json,md}, results/step4_test_features.jsonl, log in results/step4_test.log.

Answers: 608 pairs from 102 test contracts (296 present / 312 absent), sample-weighted, 95% cluster-bootstrap CIs.

| | dev | test |
|---|---|---|
| absent: made-up | 0.92 [0.89, 0.95] | 0.91 [0.88, 0.94] |
| absent: misattributed / fabricated | 0.88 / 0.04 | 0.86 / 0.05 |
| absent: correct ("no") | 0.07 [0.04, 0.10] | 0.09 [0.05, 0.12] |
| present: correct (primary rule) | 0.63 [0.58, 0.68] | 0.63 [0.58, 0.69] |
| present: wrong (primary rule) | 0.33 [0.29, 0.38] | 0.33 [0.27, 0.38] |
| present: correct (pre-fixed rule) | 0.60 [0.55, 0.66] | 0.57 [0.51, 0.63] |
| present, retrieval hit: correct | 0.79 [0.74, 0.83] | 0.79 [0.74, 0.84] |
| present, retrieval miss: wrong | 0.86 [0.78, 0.94] | 0.84 [0.75, 0.92] |

Detector C (frozen, threshold 0.8473), primary rule; dev = 5-fold out-of-fold, test = frozen model:

| | dev | test |
|---|---|---|
| AUROC | 0.82 [0.78, 0.85] | 0.82 [0.78, 0.85] |
| good answers flagged (target ≤ 0.10) | 0.10 | 0.14 (n=187) |
| bad answers flagged | 0.44 | 0.53 (n=388) |
| made-up (absent) flagged | 0.50 | 0.61 (n=284) |
| present-bad flagged | 0.30 | 0.31 (n=104) |
| share of flags that are bad | 0.90 | 0.89 |

Pre-fixed rule on test: AUROC 0.83 [0.79, 0.86]; good flagged 0.11, bad 0.52, share of flags bad 0.92. Secondary test AUROCs (primary rule): S3 0.78, S2 0.75, S4 0.75, S1 0.71, S7 0.60, S5 0.53, S6 0.49, B0 0.59 [0.54, 0.64].

Notes: the frozen threshold flagged 14% of good test answers, above the 10% target chosen on dev. This was not adjusted. The higher catch rate on test comes with that higher false-flag rate. The dev flag rates use a threshold chosen on the pooled out-of-fold dev scores (so they hit 10% by construction), while the test rates use the threshold frozen from the refit model, so they are not exactly the same measurement.
