# Step 3 dev detector: 590 yes-answers, 396 bad / 194 good

| candidate | AUROC [95% CI] | good flagged | bad flagged | made-up flagged | present-bad flagged | flags that are bad |
|---|---|---|---|---|---|---|
| S1 retrieval strength | 0.73 [0.68, 0.77] | 0.10 | 0.36 (n=396) | 0.41 (n=285) | 0.22 (n=111) | 0.88 |
| S2 retrieval margin | 0.77 [0.73, 0.81] | 0.10 | 0.33 (n=396) | 0.39 (n=285) | 0.18 (n=111) | 0.87 |
| S3 quote–question similarity | 0.78 [0.74, 0.83] | 0.10 | 0.41 (n=396) | 0.48 (n=285) | 0.24 (n=111) | 0.90 |
| S4 clause-keyword overlap | 0.76 [0.72, 0.79] | 0.00 | 0.00 (n=396) | 0.00 (n=285) | 0.00 (n=111) | – |
| S5 hedging | 0.51 [0.47, 0.55] | 0.00 | 0.00 (n=396) | 0.00 (n=285) | 0.00 (n=111) | – |
| S6 quote grounding in context | 0.52 [0.48, 0.56] | 0.10 | 0.15 (n=396) | 0.13 (n=285) | 0.21 (n=111) | 0.76 |
| S7 source-chunk rank | 0.61 [0.57, 0.65] | 0.00 | 0.00 (n=396) | 0.00 (n=285) | 0.00 (n=111) | – |
| B0 clause-type prior (OOF) | 0.54 [0.49, 0.59] | 0.10 | 0.07 (n=396) | 0.04 (n=285) | 0.16 (n=111) | 0.60 |
| C logistic S1–S7 (OOF) | 0.82 [0.78, 0.85] | 0.10 | 0.44 (n=396) | 0.50 (n=285) | 0.30 (n=111) | 0.90 |
| C2 logistic S1–S7 + prior (OOF) | 0.81 [0.77, 0.85] | 0.10 | 0.46 (n=396) | 0.52 (n=285) | 0.31 (n=111) | 0.91 |

Best by AUROC: C. Selected (simplicity within 0.02): C. Selected CI above B0's CI: True.

Selected detector, present-bad split by retrieval: hit 0.20 (n=50), miss 0.38 (n=61)

C weights on all dev (standardized; positive = more likely bad): intercept +1.01, S1 -0.45, S2 +0.90, S3 +1.02, S4 +0.20, S5 +0.02, S6 +0.33, S7 +0.12
