"""Shared pieces of the Streamlit screens: a passage with its quotes marked, and a review notice."""
from collections.abc import Iterable, Mapping
from html import escape
from typing import Any

import streamlit as st

Span = tuple[int, int]

_PASSAGE = "font-family:'Hyperlegible Mono',Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.55;margin:0"
_QUOTE = "background:#c9d0ff;color:#141c5c;padding:.1em 0"
_NOTICE = "background:#ff9c54;color:#141c5c;padding:.7em 1em;margin:0"


def quote_spans(evidence: Iterable[Mapping[str, Any]], chunk_id: str) -> list[Span]:
    """Where the located quotes sit in one passage. Offsets are Unicode code points, the unit of a Python string."""
    return [
        (item["start"], item["end"])
        for item in evidence
        if item.get("chunk_id") == chunk_id and item.get("status") in ("literal", "normalized")
        and isinstance(item.get("start"), int) and isinstance(item.get("end"), int)
    ]


def marked(text: str, spans: Iterable[Span]) -> str:
    """HTML for a passage. Every character of the passage is escaped, so a document cannot add markup."""
    out, at = [], 0
    for start, end in sorted(spans):
        if start < at or end <= start or end > len(text):
            continue
        out += [escape(text[at:start]), f'<mark style="{_QUOTE}">', escape(text[start:end]), "</mark>"]
        at = end
    return f'<p style="{_PASSAGE}">' + "".join([*out, escape(text[at:])]) + "</p>"


def passage(text: str, spans: Iterable[Span] = ()) -> None:
    st.html(marked(text, spans))


def question(text: str) -> None:
    st.html(f'<p style="font-size:1.35rem;font-weight:700;line-height:1.25;overflow-wrap:anywhere;margin:0">{escape(text)}</p>')


def answer(text: str) -> None:
    st.html(f'<p style="font-size:1.1rem;white-space:pre-wrap;overflow-wrap:anywhere;margin:0">{escape(text)}</p>')


def notice(text: str) -> None:
    """The one orange block on a screen: something here needs a person."""
    st.html(f'<p style="{_NOTICE}">{escape(text)}</p>')
