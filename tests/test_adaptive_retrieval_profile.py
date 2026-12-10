import json
from time import time

import numpy as np

from scripts.adaptive_retrieval_profile import (
    CandidateRetriever,
    freeze_adaptive_design,
    record_failed_run,
    summarize,
)
from docmind.models import Chunk, SearchResult


def test_adaptive_design_is_balanced_alternated_and_outcome_blind():
    pool = [
        {"id": f"q{i:03}", "type": "bridge" if i < 60 else "comparison"}
        for i in range(100)
    ]
    design = freeze_adaptive_design(pool, [10.0] * 10, 1000.0)
    assert len(design["rows"]) == 40
    assert design["question_mix"] == {"bridge": 24, "comparison": 16}
    assert design["selection_uses_outcomes"] is False
    assert all(
        row["order"] == (["single", "adaptive"] if i % 2 == 0 else ["adaptive", "single"])
        for i, row in enumerate(design["rows"])
    )


def test_adaptive_design_drops_cohort_when_time_reserve_would_be_breached():
    pool = [
        {"id": f"q{i:03}", "type": "bridge" if i % 5 < 3 else "comparison"}
        for i in range(100)
    ]
    design = freeze_adaptive_design(pool, [30.0] * 10, 200.0)
    assert design["rows"] == []
    assert design["question_mix"] == {"bridge": 0, "comparison": 0}


class QueryEncoder:
    def encode(self, texts, normalize_embeddings=True):
        return np.asarray([[0.0, 1.0]], dtype="float32")


def test_candidate_retriever_keeps_initial_results_then_adapts_search():
    chunks = [
        SearchResult(Chunk("First passage.", "a", "doc.pdf", i, chunk_id=f"id-{i}"), 0, "dense")
        for i in range(2)
    ]
    retriever = CandidateRetriever(
        np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype="float32"),
        chunks,
        [0],
        np.asarray([1.0, 0.0], dtype="float32"),
        QueryEncoder(),
        top_k=1,
    )
    initial = retriever.search("first question")
    followup = retriever.search("targeted follow-up")
    assert [row.chunk.chunk_id for row in initial] == ["id-0"]
    assert [row.chunk.chunk_id for row in followup] == ["id-1"]
    assert retriever.search_calls == 2
    assert retriever.queries == ["first question", "targeted follow-up"]


def test_adaptive_summary_keeps_unserved_rows_in_paired_denominator():
    design = {
        "scope": "test adaptive search",
        "cohort_sha256": "cohort",
        "question_mix": {"bridge": 3, "comparison": 2},
        "rows": [
            {"id": "q1", "type": "bridge", "order": ["single", "adaptive"]},
            {"id": "q2", "type": "bridge", "order": ["adaptive", "single"]},
            {"id": "q3", "type": "bridge", "order": ["single", "adaptive"]},
            {"id": "q4", "type": "comparison", "order": ["adaptive", "single"]},
            {"id": "q5", "type": "comparison", "order": ["single", "adaptive"]},
        ],
    }
    records = []
    for row in design["rows"][:1]:
        for arm in ("single", "adaptive"):
            records.append(
                {
                    "id": row["id"],
                    "arm": arm,
                    "status": "completed",
                    "exact_match": int(arm == "adaptive"),
                    "token_f1": float(arm == "adaptive"),
                    "calls": 1,
                    "tokens": 10,
                    "elapsed_seconds": 1.0,
                    "initial_evidence_sha256": "same",
                }
            )
    result = summarize(design, records)
    assert result["arms"]["single"]["requested"] == 5
    assert result["arms"]["single"]["correct"] == 0
    assert result["arms"]["adaptive"]["requested_exact_match"] == 0.2
    assert result["arms"]["adaptive"]["statuses"] == {"completed": 1, "unserved": 4}
    assert result["completed_pairs"] == 1
    assert result["paired_completed_exact_match_difference_adaptive_minus_single"] == 1.0

    records[0]["status"] = "format_failure"
    result = summarize(design, records)
    assert result["recorded_pairs"] == 1
    assert result["completed_pairs"] == 0
    assert result["status"] == "unmeasured; no completed pairs"
    assert result["paired_completed_exact_match_difference_adaptive_minus_single"] is None
    assert result["arms"]["adaptive"]["requested_exact_match"] == 0.2


def test_failed_pilot_writes_unmeasured_status_and_compute_accounting(tmp_path):
    record_failed_run(tmp_path, time() - 2.0, 900, RuntimeError("pilot failure"))

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    usage = json.loads((tmp_path / "compute_usage.json").read_text(encoding="utf-8"))
    failure = json.loads((tmp_path / "run_failure.json").read_text(encoding="utf-8"))

    assert summary["status"] == "unmeasured; timing pilot did not freeze a cohort"
    assert usage["paid_compute"] is False
    assert usage["verified_free_gpu_seconds_ceiling"] == 900
    assert usage["charged_gpu_seconds_two_devices"] >= 4
    assert failure["status"] == "incomplete"
    assert failure["error_type"] == "RuntimeError"
