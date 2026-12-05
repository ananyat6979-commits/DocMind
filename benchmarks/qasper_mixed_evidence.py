"""Reproduce QASPER paragraph and figure/table-caption retrieval."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import tarfile

from docmind.retrieval.sparse import BM25Index, tokenize
from scripts.qasper_retrieval import (
    ARMS,
    ARCHIVE_SHA256,
    K,
    SOURCE,
    article_interval,
    canonical,
    metrics,
    retrieve,
)


FLOAT_PREFIX = re.compile(r"^FLOAT SELECTED\s*[:：-]?\s*", re.IGNORECASE)
CAPTION_HEADER = "figure and table caption"


def locate_evidence(span, paragraph_locations, caption_locations):
    if span.upper().startswith("FLOAT SELECTED"):
        caption = canonical(FLOAT_PREFIX.sub("", span, count=1))
        matches = caption_locations.get(caption, [])
    else:
        matches = paragraph_locations.get(span, []) + caption_locations.get(span, [])
    if len(matches) == 1:
        return matches[0], "matched"
    if len(matches) > 1:
        return None, "ambiguous"
    return None, "unmatched"


def compare_paragraph_only_subset(rows, reference_path):
    reference_rows = [
        json.loads(line)
        for line in reference_path.read_text(encoding="utf-8").splitlines()
    ]
    current_by_question = {row["question_sha256"]: row for row in rows}
    reference_by_question = {
        row["question_sha256"]: row for row in reference_rows
    }
    shared_ids = set(current_by_question) & set(reference_by_question)
    if shared_ids != set(reference_by_question):
        raise ValueError("Mixed run did not preserve the paragraph-only question set")

    current_rows = [
        current_by_question[row["question_sha256"]] for row in reference_rows
    ]
    for previous, current in zip(reference_rows, current_rows, strict=True):
        if current["article_sha256"] != previous["article_sha256"]:
            raise ValueError("Article identity changed across retrieval runs")
        if current["paragraph_candidates"] != previous["candidate_paragraphs"]:
            raise ValueError("Paragraph candidate order changed across retrieval runs")
        if current["gold_candidate_indices"] != previous["gold_paragraph_indices"]:
            raise ValueError("Gold paragraph identities changed across retrieval runs")
        if current["gold_candidate_kinds"].get("figure_table_caption", 0):
            raise ValueError("Paragraph-only question unexpectedly has float evidence")

    comparisons = {}
    for arm in ARMS:
        previous_values = [
            metrics(
                row["top_five"][arm], set(row["gold_paragraph_indices"])
            )
            for row in reference_rows
        ]
        current_values = [
            metrics(
                row["top_five"][arm], set(row["gold_candidate_indices"])
            )
            for row in current_rows
        ]
        comparisons[arm] = {}
        for key in ("recall", "ndcg"):
            previous_scores = [value[key] for value in previous_values]
            current_scores = [value[key] for value in current_values]
            delta = [
                current - previous
                for current, previous in zip(
                    current_scores, previous_scores, strict=True
                )
            ]
            comparisons[arm][key] = {
                "paragraph_only": {
                    "mean": math.fsum(previous_scores) / len(previous_scores),
                    **article_interval(reference_rows, previous_scores),
                },
                "paragraphs_plus_captions": {
                    "mean": math.fsum(current_scores) / len(current_scores),
                    **article_interval(current_rows, current_scores),
                },
                "captions_minus_paragraph_only": {
                    "mean": math.fsum(delta) / len(delta),
                    **article_interval(current_rows, delta),
                },
            }
    return {
        "scope": "Same questions and same gold paragraph evidence as the published paragraph-only subset",
        "questions": len(current_rows),
        "exact_question_and_gold_match": True,
        "metrics": comparisons,
    }


def retrieve_paper(archive):
    archive_raw = archive.read_bytes()
    if sha256(archive_raw).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("QASPER archive does not match the frozen test release")
    with tarfile.open(archive, "r:gz") as bundle:
        papers = json.load(bundle.extractfile("qasper-test-v0.3.json"))

    status = Counter()
    alignment = Counter()
    rows = []
    for paper_id, paper in sorted(papers.items()):
        candidates = []
        paragraph_locations = {}
        for heading, paragraphs in [
            ("Abstract", [paper.get("abstract", "")]),
            *[
                (section.get("section_name") or "", section["paragraphs"])
                for section in paper["full_text"]
            ],
        ]:
            for paragraph in paragraphs:
                text = canonical(paragraph)
                if text and text not in paragraph_locations:
                    index = len(candidates)
                    paragraph_locations[text] = [index]
                    candidates.append(
                        {"text": text, "heading": heading, "kind": "paragraph"}
                    )

        paragraph_count = len(candidates)
        caption_locations = {}
        for item in paper.get("figures_and_tables", []):
            caption = canonical(item.get("caption", ""))
            if not caption:
                continue
            index = len(candidates)
            caption_locations.setdefault(caption, []).append(index)
            candidates.append(
                {
                    "text": caption,
                    "heading": CAPTION_HEADER,
                    "kind": "figure_table_caption",
                }
            )
        caption_count = len(candidates) - paragraph_count

        plain = BM25Index()
        contextual = BM25Index()
        plain.fit([tokenize(item["text"]) for item in candidates])
        contextual.fit(
            [
                tokenize(f"{item['heading']} {item['text']}")
                for item in candidates
            ]
        )

        for qa in paper["qas"]:
            annotations = [
                entry["answer"]
                for entry in qa["answers"]
                if not entry["answer"]["unanswerable"]
            ]
            if not annotations:
                status["no_answerable_annotation"] += 1
                continue
            evidence = {
                canonical(span)
                for answer in annotations
                for span in answer["evidence"]
                if canonical(span)
            }
            if not evidence:
                status["no_evidence_annotation"] += 1
                continue

            gold = set()
            failed = set()
            for span in evidence:
                index, outcome = locate_evidence(
                    span, paragraph_locations, caption_locations
                )
                if outcome == "matched":
                    gold.add(index)
                    kind = candidates[index]["kind"]
                    alignment[f"aligned_{kind}_evidence_spans"] += 1
                    if kind == "figure_table_caption":
                        alignment["float_marker_evidence_spans"] += 1
                else:
                    failed.add(outcome)
            if failed:
                status[
                    "ambiguous_evidence_alignment"
                    if "ambiguous" in failed
                    else "incomplete_evidence_alignment"
                ] += 1
                continue

            status["eligible"] += 1
            query = tokenize(qa["question"])
            ranks = (
                list(range(min(K, len(candidates)))),
                retrieve(plain, query),
                retrieve(contextual, query),
            )
            kinds = Counter(candidates[index]["kind"] for index in gold)
            rows.append(
                {
                    "article_sha256": sha256(paper_id.encode()).hexdigest(),
                    "question_sha256": sha256(qa["question_id"].encode()).hexdigest(),
                    "paragraph_candidates": paragraph_count,
                    "figure_table_caption_candidates": caption_count,
                    "gold_candidate_indices": sorted(gold),
                    "gold_candidate_kinds": dict(kinds),
                    "top_five": dict(zip(ARMS, ranks, strict=True)),
                }
            )

    values = {
        arm: [
            metrics(row["top_five"][arm], set(row["gold_candidate_indices"]))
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
            left[key] - right[key]
            for left, right in zip(
                values["bm25_with_headers"], values["bm25"], strict=True
            )
        ]
        intervals.setdefault("headers_minus_bm25", {})[key] = {
            "mean": math.fsum(delta) / len(delta),
            **article_interval(rows, delta),
        }

    reference_path = (
        Path(__file__).resolve().parents[1]
        / "reports/releases/qasper-retrieval/numeric_records.jsonl"
    )
    paragraph_only_comparison = compare_paragraph_only_subset(rows, reference_path)
    return {
        "scope": "QASPER v0.3 test, single supplied paper, paragraphs plus figure/table captions",
        "archive_url": SOURCE,
        "archive_sha256": ARCHIVE_SHA256,
        "alignment_rule": "Exact NFC and whitespace normalized paragraph or caption; FLOAT SELECTED prefix removed before exact caption match",
        "candidate_order": "Deduplicated abstract and full-text paragraphs, then figure/table captions in source order",
        "k": K,
        "papers": len(papers),
        "questions": sum(status.values()),
        "eligibility": dict(status),
        "evidence_alignment": dict(alignment),
        "metrics": intervals,
        "paragraph_only_comparison": paragraph_only_comparison,
        "numeric_records": rows,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    result = retrieve_paper(args.archive)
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
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
