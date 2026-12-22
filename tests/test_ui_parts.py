"""The marked passage shows the exact quote and cannot carry markup from a document."""
import pytest

pytest.importorskip("streamlit")
from docmind.ui_parts import marked, quote_spans


def test_marks_exactly_the_quoted_code_points():
    text = "ऋण 21 दिन 😀 end"
    start = text.index("21")
    html = marked(text, [(start, start + 2)])
    assert html.count("<mark") == 1 and ">21</mark> दिन 😀 end</p>" in html


def test_document_text_is_escaped_inside_and_outside_the_quote():
    html = marked("<script>x</script><b>y</b>", [(0, 8)])
    assert "<script" not in html and "<b>" not in html and "&lt;script&gt;</mark>" in html


@pytest.mark.parametrize("span", [(-1, 3), (2, 2), (3, 99)])
def test_a_span_that_does_not_fit_marks_nothing(span):
    assert "<mark" not in marked("short", [span])


def test_overlapping_quotes_never_repeat_text():
    assert marked("abcdef", [(0, 4), (2, 6)]).count("c") == marked("abcdef", [(0, 4)]).count("c")


def test_only_located_quotes_of_the_same_passage_count():
    located = {"chunk_id": "a", "status": "literal", "start": 1, "end": 2}
    assert quote_spans([located, {**located, "chunk_id": "b"}, {**located, "status": "missing"}, {**located, "start": None}], "a") == [(1, 2)]
