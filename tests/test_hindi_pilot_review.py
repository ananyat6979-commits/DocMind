import json

import pytest

from scripts.analyze_hindi_pilot_review import analyze, read_packet


@pytest.fixture
def exported_review():
    packet = {
        "schema": "hindi-supplied-page-review-v1",
        "packet_sha256": "a" * 64,
        "items": [
            {"id": str(index), "page": 1 + index // 2, "claims": (
                [{"id": f"claim-{index}"}] if index % 2 == 0 else []
            )}
            for index in range(5)
        ],
    }
    linkage = {
        "packet_sha256": "a" * 64,
        "source_pdf_sha256": "b" * 64,
        "records_sha256": "c" * 64,
        "linkage": [
            {"case_id": item["id"], "page": item["page"]}
            for item in packet["items"]
        ],
    }
    labels = {
        "schema": "hindi-supplied-page-review-labels-v1",
        "packet_sha256": "a" * 64,
        "source_pdf_sha256": "B" * 64,
        "phase": "candidate",
        "elapsed_ms": 12000,
        "page_quality": {str(page): "damaged but usable" for page in range(1, 4)},
        "records": [
            {
                "case_id": str(index),
                "source_saved": True,
                "source_answerability": "yes",
                "source_answer": "private answer",
                "source_evidence": "private passage",
                "source_ms": 1000,
                "candidate_saved": index != 4,
                "answer_correctness": "correct",
                "claim_support": {f"claim-{index}": "supported"} if index % 2 == 0 else {},
                "candidate_ms": 1000,
            }
            for index in range(5)
        ],
    }
    return packet, linkage, labels


def test_counts_only_saved_candidates_and_displayed_claims(exported_review, tmp_path):
    packet, linkage, labels = exported_review
    page = tmp_path / "review.html"
    page.write_text("const DATA=" + json.dumps(packet) + ";\n", encoding="utf-8")
    result = analyze(read_packet(page), linkage, labels)
    assert result["source_review"]["saved"] == 5
    assert result["candidate_review"]["correctness"]["correct"] == 4
    assert result["candidate_review"]["missing"] == 1
    assert result["claim_review"]["support"]["supported"] == 2
    assert result["claim_review"]["missing"] == 1
    assert result["extraction_quality"]["labels"]["damaged but usable"] == 3
    assert result["recorded_seconds"] == 12
    assert "private " not in json.dumps(result)


def test_unfinished_source_stage_remains_unreviewed(exported_review):
    packet, linkage, labels = exported_review
    labels.update(phase="source", elapsed_ms=0, records=[], page_quality={})
    result = analyze(packet, linkage, labels)
    assert result["source_review"]["missing"] == 5
    assert result["candidate_review"]["missing"] == 5
    assert result["claim_review"]["missing"] == 3


@pytest.mark.parametrize(
    "change",
    ["wrong_packet", "wrong_pdf", "missing_source", "unknown_claim", "duplicate", "over_time"],
)
def test_rejects_mismatched_or_inconsistent_exports(exported_review, change):
    packet, linkage, labels = exported_review
    rows = labels["records"]
    if change == "wrong_packet":
        labels["packet_sha256"] = "d" * 64
    elif change == "wrong_pdf":
        labels["source_pdf_sha256"] = "e" * 64
    elif change == "missing_source":
        rows[-1]["source_saved"] = False
    elif change == "unknown_claim":
        rows[1]["claim_support"] = {"claim-1": "supported"}
    elif change == "duplicate":
        rows.append(rows[0])
    elif change == "over_time":
        labels["elapsed_ms"] = 1200001
    with pytest.raises(ValueError):
        analyze(packet, linkage, labels)
