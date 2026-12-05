# Document-disjoint calibration component

The frozen local-reader study completed 128 calibration and 128 held-out HotpotQA questions after ten timing-only questions. The capped timing pilot selected the cohort size before evaluation outcomes. All 256 frozen requests completed, with no generation or verification exceptions. No policy on the predeclared threshold grid passed the corrected exact-match risk bound at either 10 or 20 percent target error. This is a negative result, not a certificate of safe abstention.

| Held-out feature | AUROC | Nominal bootstrap 95% interval | Available scores |
|---|---:|---:|---:|
| Generated-token confidence | 0.757 | [0.655, 0.851] | 125 |
| Separate answer-verification prompt | 0.562 | [0.495, 0.623] | 118 |
| Minimum of both | 0.756 | [0.658, 0.850] | 118 |

Ungated exact match was 36/128, or 28.1 percent. Model abstention and truncated outputs remain in the requested denominator. Ranking availability differs by signal, so the table does not establish a paired improvement. Exact-match risk can penalize aliases and wording; it does not measure factual error or human claim support. These results use supplied HotpotQA distractor articles, E5 paragraph retrieval, and a direct local Qwen reader. They are not an estimate for real PDFs, Hindi, the production ReAct flow or the hosted provider.

A post-hoc metric sensitivity on the same held-out set gives mean token F1 0.414 versus exact match 0.281. Sixteen of 128 rows with zero exact match had token F1 of at least 0.5, and two had at least 0.8. This quantifies partial lexical overlap, but token F1 is not human factual correctness or claim support. The predeclared calibration bounds remain specific to binary exact match; no threshold was selected from token F1.

The fixed-grid verifier threshold of 1.0 still selected 96 held-out answers, with 64 exact-match errors. Its saturated probability is not evidence of correctness. Token confidence ranked answers more usefully but did not isolate a low-risk release set on the frozen grid. A different grid, new features or larger calibration sample requires a new study rather than tuning these outcomes.

![Held-out descriptive coverage and risk](coverage-risk.png)

Curves are descriptive held-out diagnostics. Dotted curves are nominal one-sided upper bounds. Thresholds were selected exclusively on calibration data with a family correction across 126 fixed comparisons and a minimum of 30 selected calibration answers. Every qualifying-policy comparison routes all 128 held-out items to review. The legacy numeric key `reviewed` in the frozen execution summary means **review required**, not completed human annotation. The separate [completed human study](../review_cost/README.md) retains its timer overrun and censored durations; it does not supply a general cost per review for this cohort. No assumed seconds per review are presented as measured.

Reproduce numeric checks without neural inference:

```sh
python scripts/verify_calibration_closure.py reports/releases/r3/calibration
python scripts/plot_calibration_closure.py reports/releases/r3/calibration
```

`executed_source.json` identifies every executed public source file from commit `3519c1d9ce16efea830114a3c017e75ce892b52b`. The private result archive was checked against all 59 file hashes before publication. Original source paragraphs, reference answers, the blinded review packet and raw review exports stay outside Git. Public question IDs, generated short answers, machine-computed benchmark labels, protocol metadata and aggregate statistics support traceability. The elapsed free T4 session was 981.46 seconds including setup; both allocated devices remain covered by the private compute ledger. There were no hosted-provider calls.

Source: [HotpotQA dataset](https://huggingface.co/datasets/hotpotqa/hotpot_qa), pinned dataset revision `1908d6afbbead072334abe2965f91bd2709910ab`, validation parquet SHA-256 `c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6`. The dataset declares CC BY-SA 4.0. Credit HotpotQA authors and underlying Wikipedia contributors; source redistribution and attribution obligations still apply. Public answer labels were not independently human-reviewed for this study. Historical results are unchanged.


A post-hoc paired comparison on the same 118 answers with both scores found token-confidence AUROC 0.759 versus verifier AUROC 0.562, difference 0.197 [0.086, 0.303] under a nominal paired stratified bootstrap. This distinguishes feature ranking, not release risk. All gold article titles appeared in the top five for 108 held-out questions, yet only 32 matched the reference exactly. Title coverage does not establish that the needed sentence survived the evidence cap. The [failure diagnostics](failure_analysis.json) preserve that limit. Recompute with the pinned source parquet:

```sh
python scripts/analyze_calibration_closure.py reports/releases/r3/calibration --source reports/hotpot/source/validation.parquet --allow-download
```
