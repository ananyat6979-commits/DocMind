"""Validate the private Hindi pilot export and emit aggregate counts only."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

PACKET_SCHEMA = "hindi-supplied-page-review-v1"
EXPORT_SCHEMA = "hindi-supplied-page-review-labels-v1"
LIMIT_MS = 20 * 60 * 1000
SOURCE = ("yes", "no", "unclear")
ANSWER = ("correct", "incorrect", "unclear")
SUPPORT = ("supported", "unsupported", "unclear")
QUALITY = ("faithful", "damaged but usable", "unusable", "uncertain")
SHA256 = re.compile(r"[0-9a-fA-F]{64}")


def read_packet(path):
    text = path.read_text(encoding="utf-8")
    matches = re.findall(r"^const DATA\s*=\s*(\{[^\r\n]+\});\s*$", text, re.MULTILINE)
    if len(matches) != 1:
        raise ValueError("Expected one data object in the private Hindi packet")
    return json.loads(matches[0])


def present_text(item, field):
    value = item.get(field)
    return isinstance(value, str) and bool(value.strip())


def millis(value):
    if type(value) is not int or not 0 <= value <= LIMIT_MS:
        raise ValueError("Invalid recorded review duration")
    return value


def count_choices(counter, options):
    return {label: counter[label] for label in options}


def analyze(packet, linkage, export):
    if packet.get("schema") != PACKET_SCHEMA or export.get("schema") != EXPORT_SCHEMA:
        raise ValueError("Hindi pilot packet and label schemas required")
    packet_hash = linkage.get("packet_sha256", "")
    pdf_hash = linkage.get("source_pdf_sha256", "")
    records_hash = linkage.get("records_sha256", "")
    if any(not SHA256.fullmatch(value) for value in (packet_hash, pdf_hash, records_hash)):
        raise ValueError("Invalid frozen linkage digests")
    if packet_hash != packet.get("packet_sha256") or packet_hash != export.get("packet_sha256"):
        raise ValueError("Export does not match the frozen packet")
    if pdf_hash.lower() != export.get("source_pdf_sha256", "").lower():
        raise ValueError("Export does not match the source PDF")

    items = packet["items"]
    expected = {item["id"]: item for item in items}
    pages = {str(item["page"]) for item in items}
    links = linkage["linkage"]
    if len(items) != 5 or len(expected) != len(items) or len(pages) != 3:
        raise ValueError("Unexpected frozen cohort size")
    if len(links) != len(items) or {row["case_id"]: row["page"] for row in links} != {
        item["id"]: item["page"] for item in items
    }:
        raise ValueError("Packet pages differ from the frozen linkage")
    claim_ids = {item["id"]: {claim["id"] for claim in item["claims"]} for item in items}
    claim_count = sum(len(ids) for ids in claim_ids.values())
    if claim_count != 3 or any(
        len(claim_ids[item["id"]]) != len(item["claims"]) for item in items
    ):
        raise ValueError("Unexpected frozen claim inventory")

    page_quality = export.get("page_quality")
    if not isinstance(page_quality, dict) or not set(page_quality) <= pages or any(
        label not in QUALITY for label in page_quality.values()
    ):
        raise ValueError("Invalid extraction quality labels")
    rows = export.get("records")
    if not isinstance(rows, list):
        raise ValueError("Expected a list of exported case records")
    elapsed = millis(export.get("elapsed_ms"))
    phase = export.get("phase")
    if phase not in ("source", "candidate"):
        raise ValueError("Unknown review phase")

    source_counts, answer_counts, support_counts = Counter(), Counter(), Counter()
    seen = set()
    source_ms = candidate_ms = 0
    for row in rows:
        case = row.get("case_id")
        if case not in expected or case in seen:
            raise ValueError("Unknown or duplicate case in the export")
        seen.add(case)
        source_ms += millis(row.get("source_ms"))
        candidate_ms += millis(row.get("candidate_ms"))
        source_saved = row.get("source_saved")
        candidate_saved = row.get("candidate_saved")
        if type(source_saved) is not bool or type(candidate_saved) is not bool:
            raise ValueError("Each case must record its save state")
        source = row.get("source_answerability", "")
        answer = row.get("answer_correctness", "")
        support = row.get("claim_support")
        if not isinstance(support, dict) or not set(support) <= claim_ids[case] or any(
            label not in SUPPORT for label in support.values()
        ):
            raise ValueError("Invalid claim support labels")
        if source_saved:
            if source not in SOURCE or str(expected[case]["page"]) not in page_quality:
                raise ValueError("Saved source review is missing a required label")
            if source == "yes" and not all(
                present_text(row, field) for field in ("source_answer", "source_evidence")
            ):
                raise ValueError("An answerable source decision requires an answer and evidence")
            source_counts[source] += 1
        if candidate_saved:
            if not source_saved or answer not in ANSWER or set(support) != claim_ids[case]:
                raise ValueError("Saved candidate review is missing a required label")
            answer_counts[answer] += 1
            support_counts.update(support.values())

    source_saved_count = source_counts.total()
    answer_saved_count = answer_counts.total()
    if phase == "candidate" and (
        source_saved_count != len(items) or set(page_quality) != pages
    ):
        raise ValueError("Candidate review requires a complete source pass")
    if phase == "source" and (answer_saved_count or candidate_ms):
        raise ValueError("Candidate activity cannot precede the source pass")
    if source_ms + candidate_ms > elapsed or (elapsed == 0 and source_saved_count):
        raise ValueError("Review duration does not reconcile with the case records")

    return {
        "scope": "Selected five-question Hindi supplied-page PDF pilot",
        "packet_sha256": packet_hash,
        "source_pdf_sha256": pdf_hash,
        "generation_records_sha256": records_hash,
        "questions": len(items),
        "pages": len(pages),
        "displayed_claims": claim_count,
        "source_review": {
            "saved": source_saved_count,
            "missing": len(items) - source_saved_count,
            "answerability": count_choices(source_counts, SOURCE),
        },
        "candidate_review": {
            "saved": answer_saved_count,
            "missing": len(items) - answer_saved_count,
            "correctness": count_choices(answer_counts, ANSWER),
        },
        "claim_review": {
            "saved": support_counts.total(),
            "missing": claim_count - support_counts.total(),
            "support": count_choices(support_counts, SUPPORT),
        },
        "extraction_quality": {
            "labeled": len(page_quality),
            "missing": len(pages) - len(page_quality),
            "labels": count_choices(Counter(page_quality.values()), QUALITY),
        },
        "recorded_seconds": elapsed / 1000,
        "attributed_source_seconds": source_ms / 1000,
        "attributed_candidate_seconds": candidate_ms / 1000,
        "allowance_seconds": LIMIT_MS // 1000,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--linkage", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args()
    packet = read_packet(args.packet)
    linkage = json.loads(args.linkage.read_text(encoding="utf-8-sig"))
    labels = json.loads(args.labels.read_text(encoding="utf-8-sig"))
    print(json.dumps(analyze(packet, linkage, labels), indent=2))


if __name__ == "__main__":
    main()
