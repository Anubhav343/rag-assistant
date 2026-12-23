# Retrieval benchmark: `all-MiniLM-L6-v2`

42 answerable and 10 unanswerable questions; values are means with 95% bootstrap intervals over questions.

| Config | Chunks | Mean words | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | Page recall@5 |
|---|---|---|---|---|---|---|---|---|
| legacy-600w | 375 | 598 | 0.29 [0.17, 0.43] | 0.48 [0.33, 0.62] | 0.62 [0.48, 0.76] | 0.74 [0.60, 0.86] | 0.42 [0.30, 0.54] | 0.48 [0.35, 0.60] |
| tok-100 | 3268 | 72 | 0.43 [0.29, 0.57] | 0.62 [0.48, 0.76] | 0.79 [0.67, 0.90] | 0.86 [0.74, 0.95] | 0.56 [0.43, 0.68] | 0.65 [0.53, 0.77] |
| tok-150 | 2172 | 108 | 0.43 [0.29, 0.57] | 0.69 [0.55, 0.83] | 0.79 [0.67, 0.90] | 0.90 [0.81, 0.98] | 0.59 [0.47, 0.70] | 0.60 [0.48, 0.71] |
| tok-200 | 1630 | 143 | 0.43 [0.29, 0.57] | 0.62 [0.48, 0.76] | 0.74 [0.60, 0.86] | 0.90 [0.81, 0.98] | 0.55 [0.43, 0.68] | 0.61 [0.48, 0.74] |
| tok-250 | 1304 | 180 | 0.48 [0.33, 0.64] | 0.69 [0.55, 0.83] | 0.86 [0.74, 0.95] | 0.88 [0.79, 0.98] | 0.61 [0.49, 0.73] | 0.64 [0.53, 0.75] |

## Paired difference vs `legacy-600w` (config minus baseline)

| Config | Δ Hit@5 | Δ MRR@10 |
|---|---|---|
| tok-100 | 0.17 [-0.02, 0.36] | 0.14 [0.01, 0.27] |
| tok-150 | 0.17 [0.00, 0.33] | 0.17 [0.03, 0.31] |
| tok-200 | 0.12 [-0.05, 0.29] | 0.14 [0.01, 0.27] |
| tok-250 | 0.24 [0.10, 0.40] | 0.19 [0.06, 0.32] |

## Hit@5 / MRR@10 by document

| Config | Document | n | Hit@5 | MRR@10 |
|---|---|---|---|---|
| legacy-600w | ISRO Annual Report | 14 | 0.50 | 0.41 |
| legacy-600w | NVIDIA Form 10K | 14 | 0.64 | 0.35 |
| legacy-600w | the-great-gatsby | 14 | 0.71 | 0.49 |
| tok-100 | ISRO Annual Report | 14 | 1.00 | 0.67 |
| tok-100 | NVIDIA Form 10K | 14 | 0.64 | 0.40 |
| tok-100 | the-great-gatsby | 14 | 0.71 | 0.60 |
| tok-150 | ISRO Annual Report | 14 | 0.93 | 0.71 |
| tok-150 | NVIDIA Form 10K | 14 | 0.64 | 0.44 |
| tok-150 | the-great-gatsby | 14 | 0.79 | 0.60 |
| tok-200 | ISRO Annual Report | 14 | 0.79 | 0.67 |
| tok-200 | NVIDIA Form 10K | 14 | 0.57 | 0.37 |
| tok-200 | the-great-gatsby | 14 | 0.86 | 0.62 |
| tok-250 | ISRO Annual Report | 14 | 0.86 | 0.66 |
| tok-250 | NVIDIA Form 10K | 14 | 0.79 | 0.45 |
| tok-250 | the-great-gatsby | 14 | 0.93 | 0.71 |

## Score threshold sweep (`tok-250`, top-1 cosine score)

Tuned on this same question set, so treat the suggested value as provisional.

| Threshold | Answerable kept | Unanswerable refused | Balanced accuracy |
|---|---|---|---|
| 0.20 | 1.00 | 0.10 | 0.55 |
| 0.25 | 1.00 | 0.10 | 0.55 |
| 0.30 | 0.98 | 0.20 | 0.59 |
| 0.35 | 0.95 | 0.30 | 0.63 |
| 0.40 | 0.93 | 0.30 | 0.61 |
| 0.45 | 0.93 | 0.30 | 0.61 |
| 0.50 | 0.83 | 0.40 | 0.62 |
| 0.55 | 0.64 | 0.60 | 0.62 |
| 0.60 | 0.38 | 1.00 | 0.69 |
| 0.65 | 0.26 | 1.00 | 0.63 |

Top-1 score, answerable: median 0.59, min 0.30, max 0.76. Unanswerable: median 0.53, min 0.15, max 0.60.
