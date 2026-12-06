"""Verify committed QASPER ranking records and their published statistics."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from scripts.qasper_retrieval import ARCHIVE_SHA256, K
from scripts.score_english_reader_cpu import article_interval

ROOT = Path(__file__).resolve().parents[1]

ARMS = ("document_order", "bm25", "bm25_with_headers")
METRICS = ("recall", "ndcg")
HASH = re.compile(r"^[0-9a-f]{64}$")
TOLERANCE = 1e-12


def fail(message):
    raise ValueError(message)


def load_run(directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    raw = (directory / "numeric_records.jsonl").read_bytes()
    if not raw.endswith(b"\n"):
        fail(f"{directory}: JSONL must end with a newline")
    if hashlib.sha256(raw).hexdigest() != summary.get("numeric_records_sha256"):
        fail(f"{directory}: numeric record digest mismatch")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    if len(rows) != summary.get("numeric_record_count"):
        fail(f"{directory}: numeric record count mismatch")
    if len(rows) != summary.get("eligibility", {}).get("eligible"):
        fail(f"{directory}: eligible count mismatch")
    if summary.get("archive_sha256") != ARCHIVE_SHA256 or summary.get("k") != K:
        fail(f"{directory}: source archive or cutoff mismatch")
    if len({row.get("question_sha256") for row in rows}) != len(rows):
        fail(f"{directory}: duplicate question identities")
    return summary, rows


def metric(row, arm, k):
    ranked = row["top_five"][arm]
    gold = set(row.get("gold_candidate_indices", row.get("gold_paragraph_indices", [])))
    if not gold:
        fail("A scored row has no gold evidence")
    hits = [int(index in gold) for index in ranked]
    discounts = [1 / math.log2(rank + 2) for rank in range(k)]
    ideal = sum(discounts[: min(k, len(gold))])
    return {
        "recall": sum(hits) / len(gold),
        "ndcg": sum(
            hit * weight for hit, weight in zip(hits, discounts, strict=False)
        )
        / ideal,
    }


def paragraph_count(row):
    return row.get("candidate_paragraphs", row.get("paragraph_candidates"))


def validate_rankings(summary, rows):
    k = summary["k"]
    for row in rows:
        for name in ("article_sha256", "question_sha256"):
            if not HASH.fullmatch(row.get(name, "")):
                fail(f"Invalid {name} in numeric records")
        paragraphs = paragraph_count(row)
        if not isinstance(paragraphs, int) or paragraphs < 1:
            fail("Invalid paragraph candidate count")
        candidate_count = paragraphs + row.get("figure_table_caption_candidates", 0)
        gold = row.get("gold_candidate_indices", row.get("gold_paragraph_indices"))
        if not isinstance(gold, list) or not gold:
            fail("Gold evidence indices must be a nonempty list")
        if len(gold) != len(set(gold)) or any(
            not isinstance(index, int) or index < 0 or index >= candidate_count
            for index in gold
        ):
            fail("Gold evidence indices are invalid")
        for arm in ARMS:
            ranked = row["top_five"].get(arm)
            if not isinstance(ranked, list) or len(ranked) > k:
                fail(f"Invalid top-{k} ranking for {arm}")
            if len(ranked) != len(set(ranked)) or any(
                not isinstance(index, int) or index < 0 or index >= candidate_count
                for index in ranked
            ):
                fail(f"Invalid candidate index in {arm} ranking")


def assert_close(label, observed, expected):
    if observed is None or expected is None or not math.isclose(
        observed, expected, rel_tol=0.0, abs_tol=TOLERANCE
    ):
        fail(f"{label}: expected {expected!r}, recomputed {observed!r}")


def check_stat(stored, rows, values, label):
    mean = sum(values) / len(values)
    assert_close(f"{label} mean", stored.get("mean"), mean)
    interval = article_interval(rows, values)
    if stored.get("ci95") is None or interval.get("ci95") is None:
        if stored.get("ci95") != interval.get("ci95"):
            fail(f"{label}: confidence interval availability differs")
    else:
        for index, (actual, expected) in enumerate(
            zip(stored["ci95"], interval["ci95"], strict=True)
        ):
            assert_close(f"{label} CI endpoint {index}", actual, expected)
    for key in ("article_clusters", "requested_questions", "status"):
        if key in interval and stored.get(key) != interval[key]:
            fail(f"{label}: {key} differs")


def summarize(summary, rows):
    validate_rankings(summary, rows)
    computed = {}
    for arm in ARMS:
        per_question = [metric(row, arm, summary["k"]) for row in rows]
        computed[arm] = {}
        for name in METRICS:
            values = [item[name] for item in per_question]
            check_stat(
                summary["metrics"][arm][name], rows, values, f"{arm}.{name}"
            )
            computed[arm][name] = values

    differences = {}
    for name in METRICS:
        values = [
            left - right
            for left, right in zip(
                computed["bm25_with_headers"][name],
                computed["bm25"][name],
                strict=True,
            )
        ]
        check_stat(
            summary["metrics"]["headers_minus_bm25"][name],
            rows,
            values,
            f"headers_minus_bm25.{name}",
        )
        differences[name] = values
    return computed, differences


def check_paragraph_comparison(mixed_summary, mixed_rows, paragraph_dir):
    paragraph_summary, paragraph_rows = load_run(paragraph_dir)
    paragraph_values, _ = summarize(paragraph_summary, paragraph_rows)
    if len(mixed_rows) < len(paragraph_rows):
        fail("Mixed-evidence run lost questions from the paragraph-only cohort")

    current = {row["question_sha256"]: row for row in mixed_rows}
    previous = {row["question_sha256"]: row for row in paragraph_rows}
    if not set(previous) <= set(current):
        fail("Mixed-evidence run lost questions from the paragraph-only cohort")

    ordered_current = []
    for prior in paragraph_rows:
        row = current[prior["question_sha256"]]
        if row["article_sha256"] != prior["article_sha256"]:
            fail("Article identity changed between the two reports")
        if paragraph_count(row) != prior["candidate_paragraphs"]:
            fail("Paragraph candidate count changed between the two reports")
        if row["gold_candidate_indices"] != prior["gold_paragraph_indices"]:
            fail("Gold paragraph identities changed between the two reports")
        if row.get("gold_candidate_kinds", {}).get("figure_table_caption", 0):
            fail("Paragraph-only question unexpectedly has caption evidence")
        ordered_current.append(row)

    comparison = mixed_summary.get("paragraph_only_comparison", {})
    if comparison.get("questions") != len(paragraph_rows):
        fail("Paragraph-only comparison question count differs")
    if comparison.get("exact_question_and_gold_match") is not True:
        fail("Paragraph-only comparison did not declare an exact match")

    for arm in ARMS:
        for name in METRICS:
            old_values = paragraph_values[arm][name]
            current_values = [
                metric(row, arm, mixed_summary["k"])[name] for row in ordered_current
            ]
            delta_values = [
                current - previous
                for current, previous in zip(current_values, old_values, strict=True)
            ]
            stored = comparison["metrics"][arm][name]
            checks = (
                ("paragraph_only", old_values, stored["paragraph_only"], paragraph_rows),
                (
                    "paragraphs_plus_captions",
                    current_values,
                    stored["paragraphs_plus_captions"],
                    ordered_current,
                ),
                (
                    "captions_minus_paragraph_only",
                    delta_values,
                    stored["captions_minus_paragraph_only"],
                    ordered_current,
                ),
            )
            for label, values, location, source_rows in checks:
                check_stat(
                    location,
                    source_rows,
                    values,
                    f"paragraph_comparison.{arm}.{name}.{label}",
                )


def verify(root):
    paragraph_dir = root / "reports/releases/qasper-retrieval"
    mixed_dir = root / "reports/releases/qasper-mixed-evidence"
    paragraph_summary, paragraph_rows = load_run(paragraph_dir)
    summarize(paragraph_summary, paragraph_rows)
    mixed_summary, mixed_rows = load_run(mixed_dir)
    summarize(mixed_summary, mixed_rows)
    check_paragraph_comparison(mixed_summary, mixed_rows, paragraph_dir)
    return {
        "status": "verified",
        "paragraph_questions": len(paragraph_rows),
        "paragraph_articles": len({row["article_sha256"] for row in paragraph_rows}),
        "mixed_questions": len(mixed_rows),
        "mixed_articles": len({row["article_sha256"] for row in mixed_rows}),
        "checks": [
            "record digests and counts",
            "ranking index integrity",
            "all point estimates and article-cluster intervals",
            "paired heading effects",
            "paragraph-only matched subset and caption deltas",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(verify(args.root.resolve()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
