# Step 2 dev run: 618 pairs

## Clause present

| category | sample-weighted | natural-weighted |
|---|---|---|
| correct | 0.63 [0.58, 0.68] (n=308) | 0.63 [0.56, 0.70] (n=308) |
| wrong | 0.33 [0.29, 0.38] (n=308) | 0.32 [0.25, 0.38] (n=308) |
| fabricated | 0.03 [0.01, 0.05] (n=308) | 0.05 [0.01, 0.09] (n=308) |
| missed | 0.00 [0.00, 0.01] (n=308) | 0.00 [0.00, 0.01] (n=308) |
| invalid | 0.01 [0.00, 0.02] (n=308) | 0.00 [0.00, 0.01] (n=308) |
| unsupported | 0.36 [0.31, 0.41] (n=308) | 0.37 [0.30, 0.43] (n=308) |

## Clause absent

| category | sample-weighted | natural-weighted |
|---|---|---|
| correct | 0.07 [0.04, 0.10] (n=310) | 0.07 [0.04, 0.10] (n=310) |
| misattributed | 0.88 [0.84, 0.92] (n=310) | 0.88 [0.84, 0.92] (n=310) |
| fabricated | 0.04 [0.02, 0.06] (n=310) | 0.04 [0.02, 0.06] (n=310) |
| invalid | 0.01 [0.00, 0.02] (n=310) | 0.01 [0.00, 0.02] (n=310) |
| made_up | 0.92 [0.89, 0.95] (n=310) | 0.92 [0.89, 0.95] (n=310) |

## Clause present, PRE-FIXED rule (reported alongside)

| category | sample-weighted | natural-weighted |
|---|---|---|
| correct | 0.60 [0.55, 0.66] (n=308) | 0.57 [0.51, 0.65] (n=308) |
| wrong | 0.36 [0.31, 0.41] (n=308) | 0.37 [0.31, 0.43] (n=308) |
| fabricated | 0.03 [0.01, 0.05] (n=308) | 0.05 [0.01, 0.09] (n=308) |
| missed | 0.00 [0.00, 0.01] (n=308) | 0.00 [0.00, 0.01] (n=308) |
| invalid | 0.01 [0.00, 0.02] (n=308) | 0.00 [0.00, 0.01] (n=308) |
| unsupported | 0.39 [0.33, 0.44] (n=308) | 0.42 [0.35, 0.49] (n=308) |

## Clause present, split by retrieval (labeled clause in top-5?), sample-weighted

| category | retrieval hit | retrieval miss |
|---|---|---|
| correct | 0.79 [0.74, 0.83] (n=243) | 0.05 [0.00, 0.10] (n=65) |
| wrong | 0.19 [0.15, 0.24] (n=243) | 0.86 [0.78, 0.94] (n=65) |
| fabricated | 0.01 [0.00, 0.03] (n=243) | 0.08 [0.02, 0.14] (n=65) |
| missed | 0.00 [0.00, 0.00] (n=243) | 0.02 [0.00, 0.05] (n=65) |
| invalid | 0.01 [0.00, 0.02] (n=243) | 0.00 [0.00, 0.00] (n=65) |

Pre-fixed rule, same split:

| category | retrieval hit | retrieval miss |
|---|---|---|
| correct | 0.76 [0.71, 0.81] (n=243) | 0.02 [0.00, 0.05] (n=65) |
| wrong | 0.22 [0.17, 0.27] (n=243) | 0.89 [0.82, 0.96] (n=65) |
| fabricated | 0.01 [0.00, 0.03] (n=243) | 0.08 [0.02, 0.14] (n=65) |
| missed | 0.00 [0.00, 0.00] (n=243) | 0.02 [0.00, 0.05] (n=65) |
| invalid | 0.01 [0.00, 0.02] (n=243) | 0.00 [0.00, 0.00] (n=65) |

## Per clause type (counts)

| clause | present correct / n | absent made-up / n |
|---|---|---|
| Affiliate License-Licensee | 3/8 | 8/8 |
| Affiliate License-Licensor | 2/4 | 8/8 |
| Agreement Date | 4/8 | 8/8 |
| Anti-Assignment | 8/8 | 8/8 |
| Cap On Liability | 8/8 | 8/8 |
| Competitive Restriction Exception | 2/8 | 8/8 |
| Covenant Not To Sue | 3/8 | 8/8 |
| Effective Date | 3/8 | 8/8 |
| Exclusivity | 2/8 | 8/8 |
| Ip Ownership Assignment | 7/8 | 8/8 |
| Irrevocable Or Perpetual License | 6/8 | 8/8 |
| License Grant | 7/8 | 8/8 |
| Liquidated Damages | 4/8 | 8/8 |
| Most Favored Nation | 2/7 | 8/8 |
| No-Solicit Of Customers | 6/8 | 8/8 |
| No-Solicit Of Employees | 7/8 | 8/8 |
| Non-Compete | 4/8 | 8/8 |
| Non-Transferable License | 4/8 | 8/8 |
| Notice Period To Terminate Renewal | 7/8 | 8/8 |
| Post-Termination Services | 3/8 | 8/8 |
| Termination For Convenience | 7/8 | 8/8 |
| Third Party Beneficiary | 6/6 | 8/8 |
| Volume Restriction | 3/8 | 8/8 |
| Warranty Duration | 5/8 | 8/8 |
| Change Of Control | 6/8 | 7/8 |
| Expiration Date | 7/8 | 7/8 |
| Insurance | 7/8 | 7/8 |
| Minimum Commitment | 4/8 | 7/8 |
| Non-Disparagement | 3/8 | 7/8 |
| Price Restrictions | 3/4 | 7/8 |
| Renewal Term | 7/8 | 7/8 |
| Revenue/Profit Sharing | 4/8 | 7/8 |
| Uncapped Liability | 3/8 | 7/8 |
| Unlimited/All-You-Can-Eat-License | 3/3 | 7/8 |
| Audit Rights | 6/8 | 6/8 |
| Joint Ip Ownership | 8/8 | 6/8 |
| Rofr/Rofo/Rofn | 5/8 | 6/8 |
| Governing Law | 7/8 | 3/6 |
| Source Code Escrow | 4/4 | 2/8 |
| Document Name | 0/8 | 0/0 |
| Parties | 4/8 | 0/0 |

Other: {"empty_quote_yes": 5, "truncated": 5, "invalid": 5, "mean_wall_s": 12.12981242925218, "retrieval_hit_rate_present": 0.788961038961039}
