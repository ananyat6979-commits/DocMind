# QASPER v0.3 test: paragraph retrieval

## Result

This is a retrieval component measurement, not an end-to-end question-answering score or an official QASPER leaderboard submission. Each query is evaluated against the paragraphs of its one supplied paper.

| Ranking | Recall@5, percent | nDCG@5, percent |
|---|---:|---:|
| Document order | 11.6 [9.7, 13.4] | 6.2 [5.2, 7.1] |
| Project BM25 | 44.5 [41.6, 47.4] | 34.3 [31.9, 36.6] |
| BM25 with section headings | 46.3 [43.5, 49.2] | 35.9 [33.6, 38.2] |
| Heading minus plain BM25, paired | +1.9 [+1.1, +2.7] | +1.6 [+1.0, +2.3] |

Brackets show nominal 95% article-cluster bootstrap intervals. The paired intervals resample the same articles for both ranking methods. The heading comparison is positive on this selected test subset, but the intervals do not account for selection caused by evidence alignment.

## Evaluation protocol

- Source: the official QASPER v0.3 test archive, SHA-256 72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72. The [QASPER dataset card](https://huggingface.co/datasets/allenai/qasper) identifies the dataset as English and CC BY 4.0.
- The test archive contains 416 papers and 1,451 questions. We include 1,021 answerable questions for which every nonempty evidence annotation exactly matches a full paragraph after NFC normalization and whitespace collapsing. We exclude 331 questions with incomplete paragraph alignment, 79 with no answerable annotation, and 20 with no nonempty evidence annotation.
- The candidate paragraphs come from each paper's abstract and full text. Duplicate normalized paragraphs are collapsed, retaining the first section heading and document position. Gold relevance is the union of evidence paragraphs from all answerable annotations.
- Document order returns the first five paragraphs. Project BM25 uses the repository tokenizer and scorer. The heading arm prepends each candidate paragraph's section heading before applying the same tokenizer and scorer. Nonpositive BM25 results are omitted; ties keep document order.
- Recall@5 is the fraction of all gold evidence paragraphs retrieved in the top five. nDCG@5 uses binary paragraph relevance and an ideal ranking over up to five gold paragraphs. Scores are averaged over eligible questions. Intervals resample 383 paper clusters 2,000 times with seed 19.

The evidence-alignment filter selects a subset of QASPER. Its intervals describe this subset and should not be generalized to all QASPER questions. Exact paragraph matching may omit valid evidence when the public annotation is only a sentence or a partial paragraph. This measurement says nothing about answer generation, citation attribution, multi-paper search, dense retrieval, reranking, or hosted behavior.

## Reproduction and records

Run from the repository root in its locked CPU environment. The output directory must not already exist. Command:

    python -m scripts.qasper_retrieval <path-to-qasper-test-and-evaluator-v0.3.tgz> reports/releases/qasper-retrieval-reproduced

The runner rejects an archive with a different SHA-256. summary.json contains the metrics, counts, and SHA-256 of numeric_records.jsonl. The numeric records contain only hashed paper and question identifiers, paragraph counts and indices, and ranked indices. No paper text, question text, or answer text is published.

The source archive is available at [QASPER's official test release](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz). See the [dataset paper](https://aclanthology.org/2021.naacl-main.365/) for the original task and benchmark definition.
