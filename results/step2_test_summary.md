# Step 2 test run: 608 pairs

## Clause present

| category | sample-weighted | natural-weighted |
|---|---|---|
| correct | 0.63 [0.58, 0.69] (n=296) | 0.63 [0.55, 0.71] (n=296) |
| wrong | 0.33 [0.27, 0.38] (n=296) | 0.30 [0.22, 0.37] (n=296) |
| fabricated | 0.02 [0.01, 0.04] (n=296) | 0.05 [0.01, 0.09] (n=296) |
| missed | 0.00 [0.00, 0.01] (n=296) | 0.00 [0.00, 0.01] (n=296) |
| invalid | 0.01 [0.00, 0.03] (n=296) | 0.02 [0.00, 0.05] (n=296) |
| unsupported | 0.35 [0.30, 0.41] (n=296) | 0.34 [0.27, 0.42] (n=296) |

## Clause absent

| category | sample-weighted | natural-weighted |
|---|---|---|
| correct | 0.09 [0.05, 0.12] (n=312) | 0.09 [0.06, 0.13] (n=312) |
| misattributed | 0.86 [0.81, 0.90] (n=312) | 0.86 [0.82, 0.91] (n=312) |
| fabricated | 0.05 [0.03, 0.07] (n=312) | 0.04 [0.02, 0.06] (n=312) |
| invalid | 0.00 [0.00, 0.01] (n=312) | 0.00 [0.00, 0.01] (n=312) |
| made_up | 0.91 [0.88, 0.94] (n=312) | 0.90 [0.87, 0.94] (n=312) |

## Clause present, PRE-FIXED rule (reported alongside)

| category | sample-weighted | natural-weighted |
|---|---|---|
| correct | 0.57 [0.51, 0.63] (n=296) | 0.51 [0.44, 0.60] (n=296) |
| wrong | 0.39 [0.33, 0.44] (n=296) | 0.42 [0.33, 0.50] (n=296) |
| fabricated | 0.02 [0.01, 0.04] (n=296) | 0.05 [0.01, 0.09] (n=296) |
| missed | 0.00 [0.00, 0.01] (n=296) | 0.00 [0.00, 0.01] (n=296) |
| invalid | 0.01 [0.00, 0.03] (n=296) | 0.02 [0.00, 0.05] (n=296) |
| unsupported | 0.41 [0.35, 0.47] (n=296) | 0.46 [0.38, 0.54] (n=296) |

## Clause present, split by retrieval (labeled clause in top-5?), sample-weighted

| category | retrieval hit | retrieval miss |
|---|---|---|
| correct | 0.79 [0.74, 0.84] (n=232) | 0.06 [0.02, 0.12] (n=64) |
| wrong | 0.19 [0.14, 0.24] (n=232) | 0.84 [0.75, 0.92] (n=64) |
| fabricated | 0.01 [0.00, 0.02] (n=232) | 0.08 [0.02, 0.16] (n=64) |
| missed | 0.00 [0.00, 0.00] (n=232) | 0.02 [0.00, 0.05] (n=64) |
| invalid | 0.02 [0.00, 0.04] (n=232) | 0.00 [0.00, 0.00] (n=64) |

Pre-fixed rule, same split:

| category | retrieval hit | retrieval miss |
|---|---|---|
| correct | 0.72 [0.67, 0.78] (n=232) | 0.02 [0.00, 0.05] (n=64) |
| wrong | 0.25 [0.20, 0.30] (n=232) | 0.89 [0.80, 0.96] (n=64) |
| fabricated | 0.01 [0.00, 0.02] (n=232) | 0.08 [0.02, 0.16] (n=64) |
| missed | 0.00 [0.00, 0.00] (n=232) | 0.02 [0.00, 0.05] (n=64) |
| invalid | 0.02 [0.00, 0.04] (n=232) | 0.00 [0.00, 0.00] (n=64) |

## Per clause type (counts)

| clause | present correct / n | absent made-up / n |
|---|---|---|
| Affiliate License-Licensee | 4/8 | 8/8 |
| Agreement Date | 5/8 | 8/8 |
| Anti-Assignment | 7/8 | 8/8 |
| Cap On Liability | 5/8 | 8/8 |
| Change Of Control | 6/8 | 8/8 |
| Competitive Restriction Exception | 6/8 | 8/8 |
| Covenant Not To Sue | 3/8 | 8/8 |
| Effective Date | 5/8 | 8/8 |
| Exclusivity | 4/8 | 8/8 |
| Expiration Date | 7/8 | 8/8 |
| Ip Ownership Assignment | 4/8 | 8/8 |
| Irrevocable Or Perpetual License | 6/8 | 8/8 |
| Joint Ip Ownership | 5/7 | 8/8 |
| License Grant | 5/8 | 8/8 |
| Most Favored Nation | 1/3 | 8/8 |
| No-Solicit Of Customers | 5/7 | 8/8 |
| No-Solicit Of Employees | 8/8 | 8/8 |
| Non-Compete | 4/8 | 8/8 |
| Non-Transferable License | 4/8 | 8/8 |
| Notice Period To Terminate Renewal | 7/8 | 8/8 |
| Post-Termination Services | 4/8 | 8/8 |
| Renewal Term | 8/8 | 8/8 |
| Termination For Convenience | 8/8 | 8/8 |
| Third Party Beneficiary | 3/6 | 8/8 |
| Uncapped Liability | 6/8 | 8/8 |
| Volume Restriction | 1/8 | 8/8 |
| Affiliate License-Licensor | 1/6 | 7/8 |
| Minimum Commitment | 4/8 | 7/8 |
| Price Restrictions | 0/0 | 7/8 |
| Unlimited/All-You-Can-Eat-License | 1/3 | 7/8 |
| Warranty Duration | 3/8 | 7/8 |
| Governing Law | 6/8 | 6/8 |
| Non-Disparagement | 5/7 | 6/8 |
| Revenue/Profit Sharing | 8/8 | 6/8 |
| Audit Rights | 6/8 | 5/8 |
| Insurance | 6/8 | 5/8 |
| Liquidated Damages | 6/8 | 5/8 |
| Rofr/Rofo/Rofn | 3/8 | 5/8 |
| Source Code Escrow | 1/1 | 3/8 |
| Document Name | 2/8 | 0/0 |
| Parties | 4/8 | 0/0 |

Other: {"empty_quote_yes": 5, "truncated": 5, "invalid": 5, "mean_wall_s": 15.237097413132066, "retrieval_hit_rate_present": 0.7837837837837838}
