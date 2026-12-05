"""Reproduce a single-paper retrieval comparison on QASPER v0.3 test."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import tarfile
import unicodedata

from docmind.retrieval.sparse import BM25Index, tokenize
from scripts.score_english_reader_cpu import article_interval


ARCHIVE_SHA256 = "72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72"
SOURCE = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz"
K = 5
ARMS = ("document_order", "bm25", "bm25_with_headers")


def canonical(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def retrieve(index, question):
    scores = index.get_scores(question)
    ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return [pos for pos in ranked[:K] if scores[pos] > 0]


def metrics(scores, gold):
    hits = [int(i in gold) for i in scores]
    discounts = [1 / math.log2(rank + 2) for rank in range(K)]
    return {
        "recall": sum(hits) / len(gold),
        "ndcg": sum(hit * weight for hit, weight in zip(hits, discounts))
        / sum(discounts[: min(K, len(gold))]),
    }


def evaluate(archive):
    archive_raw = archive.read_bytes()
    if sha256(archive_raw).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("QASPER archive does not match the frozen test release")
    with tarfile.open(archive, "r:gz") as bundle:
        papers = json.load(bundle.extractfile("qasper-test-v0.3.json"))

    status = Counter()
    rows = []
    for paper_id, paper in sorted(papers.items()):
        sections = [{"section_name": "Abstract", "paragraphs": [paper["abstract"]]}]
        sections += paper["full_text"]
        corpus = {}
        for section in sections:
            for paragraph in section["paragraphs"]:
                text = canonical(paragraph)
                if text:
                    corpus.setdefault(text, section["section_name"] or "")
        locations = {text: i for i, text in enumerate(corpus)}
        plain = BM25Index()
        headers = BM25Index()
        plain.fit([tokenize(text) for text in corpus])
        headers.fit([tokenize(f"{heading} {text}") for text, heading in corpus.items()])
        for qa in paper["qas"]:
            annotations = [
                x["answer"] for x in qa["answers"] if not x["answer"]["unanswerable"]
            ]
            if not annotations:
                status["no_answerable_annotation"] += 1
                continue
            evidence = {
                canonical(span)
                for a in annotations
                for span in a["evidence"]
                if canonical(span)
            }
            if not evidence:
                status["no_evidence_annotation"] += 1
                continue
            if evidence - locations.keys():
                status["incomplete_paragraph_alignment"] += 1
                continue
            status["eligible"] += 1
            gold = {locations[text] for text in evidence}
            query = tokenize(qa["question"])
            ranks = (
                list(range(min(K, len(corpus)))),
                retrieve(plain, query),
                retrieve(headers, query),
            )
            rows.append(
                {
                    "article_sha256": sha256(paper_id.encode()).hexdigest(),
                    "question_sha256": sha256(qa["question_id"].encode()).hexdigest(),
                    "candidate_paragraphs": len(corpus),
                    "gold_paragraph_indices": sorted(gold),
                    "top_five": dict(zip(ARMS, ranks, strict=True)),
                }
            )

    values = {
        arm: [
            metrics(row["top_five"][arm], set(row["gold_paragraph_indices"]))
            for row in rows
        ]
        for arm in ARMS
    }
    intervals = {}
    for arm, scores in values.items():
        intervals[arm] = {}
        for key in ("recall", "ndcg"):
            estimates = [row[key] for row in scores]
            intervals[arm][key] = {
                "mean": math.fsum(estimates) / len(estimates),
                **article_interval(rows, estimates),
            }
    for key in ("recall", "ndcg"):
        delta = [
            a[key] - b[key]
            for a, b in zip(values["bm25_with_headers"], values["bm25"], strict=True)
        ]
        intervals.setdefault("headers_minus_bm25", {})[key] = {
            "mean": math.fsum(delta) / len(delta),
            **article_interval(rows, delta),
        }
    return {
        "scope": "QASPER v0.3 test, single supplied paper, complete textual evidence alignment required",
        "archive_url": SOURCE,
        "archive_sha256": ARCHIVE_SHA256,
        "k": K,
        "papers": len(papers),
        "questions": sum(status.values()),
        "eligibility": dict(status),
        "metrics": intervals,
        "numeric_records": rows,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    result = evaluate(args.archive)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    records = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
        for row in result["numeric_records"]
    ).encode("utf-8")
    (args.output_dir / "numeric_records.jsonl").write_bytes(records)

    summary = {key: value for key, value in result.items() if key != "numeric_records"}
    summary["numeric_record_count"] = len(result["numeric_records"])
    summary["numeric_records_sha256"] = sha256(records).hexdigest()
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
