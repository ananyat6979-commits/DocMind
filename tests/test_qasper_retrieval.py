import math

import pytest

from scripts.qasper_retrieval import canonical, evaluate, metrics, retrieve


def test_canonical_normalizes_unicode_and_whitespace():
    assert canonical("Cafe\u0301   research\npaper") == "Café research paper"


def test_metrics_counts_all_evidence_paragraphs():
    result = metrics([3, 1, 2, 0, 4], {1, 3, 4, 8})

    assert result["recall"] == 0.75
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4) + 1 / math.log2(5)
    actual = 1 + 1 / math.log2(3) + 1 / math.log2(6)
    assert result["ndcg"] == pytest.approx(actual / ideal)


def test_retrieve_uses_document_order_for_ties_and_drops_zero_scores():
    class Index:
        @staticmethod
        def get_scores(question):
            assert question == ["term"]
            return [1.0, 1.0, 0.0, 2.0]

    assert retrieve(Index(), ["term"]) == [3, 0, 1]


def test_evaluate_rejects_a_different_archive(tmp_path):
    archive = tmp_path / "not-qasper.tgz"
    archive.write_bytes(b"not the frozen QASPER release")

    with pytest.raises(ValueError, match="frozen test release"):
        evaluate(archive)
