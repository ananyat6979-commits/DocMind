# QASPER v0.3: paragraphs and figure/table captions

## Result

This is single-paper evidence retrieval, not answer generation, an end-to-end system score, or an official leaderboard submission. Each question is searched only against the text associated with its one supplied paper.

| Ranking | Recall@5, percent | nDCG@5, percent |
|---|---:|---:|
| Document order | 9.8 [8.2, 11.4] | 5.3 [4.5, 6.1] |
| Project BM25 | 38.9 [36.6, 41.3] | 30.2 [28.4, 32.0] |
| BM25 with section/type headers | 41.1 [38.7, 43.5] | 32.0 [30.2, 33.9] |
| Headers minus plain BM25, paired | +2.1 [+1.4, +2.9] | +1.8 [+1.3, +2.4] |

Intervals are nominal 95% article-cluster bootstrap intervals over the selected 1,263-question subset. The paired comparison uses the same questions and article clusters.

## Same-question caption ablation

The earlier paragraph-only release contains 1,021 questions whose complete evidence maps to full paragraphs. We verified that all 1,021 question hashes and gold paragraph indices match in this release. On that fixed question set, adding figure/table captions to the candidate corpus lowered Recall@5:

| Retrieval arm | Change in Recall@5, percentage points | Change in nDCG@5, percentage points |
|---|---:|---:|
| Document order | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| Project BM25 | -2.4 [-3.2, -1.5] | -2.1 [-2.7, -1.6] |
| BM25 with section/type headers | -1.9 [-2.7, -1.2] | -1.7 [-2.2, -1.2] |

These are paired article-cluster intervals for captions minus paragraphs only. The added captions introduce lexical distractors for paragraph-supported questions. They make more benchmark questions measurable, but they do not improve retrieval on the shared paragraph-only questions.

## Evidence alignment and candidate construction

The official [QASPER dataset card](https://huggingface.co/datasets/allenai/qasper) says evidence can be paragraphs, figures, or tables, and marks figure/table evidence with the prefix “FLOAT SELECTED”. The full paper text includes separate figure/table caption records. We remove that prefix and require an exact caption match after NFC normalization and whitespace collapsing. Paragraph evidence must exactly match a normalized paragraph. No fuzzy matching is used. The card identifies the English dataset as CC BY 4.0.

The test archive contains 416 papers and 1,451 questions. The run includes 1,263 answerable questions with nonempty evidence that all maps uniquely to a paragraph or caption. It excludes 79 questions without an answerable annotation, 20 without nonempty evidence, and 89 with at least one evidence item that did not align. The paragraph-only method included 1,021 questions, so caption matching adds 242 eligible questions.

Candidates are deduplicated abstract and full-text paragraphs followed by figure/table captions in source order. BM25 uses the repository tokenizer and scorer. The contextual arm prepends the section name to paragraphs and a generic figure/table caption label to captions. The document-order baseline uses that same candidate order. Gold relevance is binary over unique aligned paragraphs and captions. Recall@5 counts all gold candidate items; nDCG@5 uses their ideal ordering.

The 89 excluded questions and nominal intervals leave selection uncertainty. The captions are text descriptions only. This evaluation does not inspect figure images or table cells, test multi-paper retrieval, or measure answer correctness, citation support, dense retrieval, or reranking.

## Reproduction and records

Run from the repository root in the locked CPU environment. The output directory must not already exist:

    python -m benchmarks.qasper_mixed_evidence <path-to-qasper-test-and-evaluator-v0.3.tgz> reports/releases/qasper-mixed-evidence-reproduced

The runner verifies the frozen archive SHA-256 and the paragraph-only overlap. summary.json reports the eligibility counts, intervals, paired subset results, and the SHA-256 of numeric_records.jsonl. Records contain hashed paper/question identifiers, paragraph and caption candidate counts, gold candidate indices and types, and ranked indices. No question, paper, answer, or caption text is published.

The dataset card links the [official QASPER test release](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz) and the [benchmark paper](https://aclanthology.org/2021.naacl-main.365/).
