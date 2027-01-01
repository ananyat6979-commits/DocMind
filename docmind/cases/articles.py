"""Help articles, cut where a reader would cut them: between paragraphs and lists, never inside one.

A help center is exported as JSON lines with `title`, `url` and either `html` or `text`. Every piece
carries the title of its article, because a step such as "Click Edit" can't be found without it.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from html.parser import HTMLParser
from pathlib import Path

from docmind.config import CONFIG
from docmind.embeddings import embed_texts
from docmind.models import Chunk
from docmind.retrieval.hybrid import HybridRetriever
from docmind.store import CorpusStore

PIECE = 1200  # characters, like the other documents
SECTION = 2400  # A longer section is cut, because a reply has room for 3,900 bytes.
# What found the right article most often, see reports/releases/r17: 30 pieces that share words with the
# question and 30 with a similar meaning, and then this model puts them in order.
CANDIDATES = 30
RANKER = ("Alibaba-NLP/gte-reranker-modernbert-base", "f7481e6055501a30fb19d090657df9ec1f79ab2c")
_LINE = {"blockquote", "br", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "ol", "p", "section", "table", "tr", "ul"}
_HEADING = {"h1", "h2", "h3", "h4", "h5", "h6"}
_ITEM = re.compile(r"\s*(?:\d+\.|-) ")


class _Lines(HTMLParser):
    """One line for each heading, paragraph and list item. Items keep their number and their depth."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = [""]
        self._lists: list[int | None] = []
        self._hidden = 0

    def _new(self, start: str = "") -> None:
        if self.lines[-1].strip() in ("", "##", "-") or re.fullmatch(r"\s*\d+\.", self.lines[-1].rstrip()):
            if start:
                self.lines[-1] = start
        else:
            self.lines.append(start)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._hidden += tag in ("script", "style")
        if tag in ("ol", "ul"):
            first = dict(attrs).get("start") or "1"
            self._lists.append((int(first) if first.isdigit() else 1) if tag == "ol" else None)
        if tag in _HEADING:
            self._new("## ")
        elif tag == "li" and self._lists:
            number = self._lists[-1]
            if number is not None:
                self._lists[-1] = number + 1
            self._new("  " * (len(self._lists) - 1) + ("- " if number is None else f"{number}. "))
        elif tag in _LINE:
            self._new()
        elif tag in ("td", "th") and self.lines[-1].strip():
            self.lines[-1] += " | "

    def handle_endtag(self, tag: str) -> None:
        self._hidden -= tag in ("script", "style") and self._hidden > 0
        if tag in ("ol", "ul") and self._lists:
            self._lists.pop()
        if tag in _LINE:
            self._new()

    def handle_data(self, data: str) -> None:
        if not self._hidden:
            self.lines[-1] += re.sub(r"\s+", " ", data)


def from_html(html: str) -> str:
    reader = _Lines()
    reader.feed(html.replace("\u200b", ""))
    reader.close()
    lines = [re.match(r"\s*", line).group() + " ".join(line.split()) for line in reader.lines]  # type: ignore[union-attr]
    return "\n".join(line for line in lines if re.search(r"\w", line.replace("##", "")))


def blocks(text: str) -> list[str]:
    """Paragraphs and whole lists. A heading, or a line that ends with a colon, belongs to what follows."""
    found: list[str] = []
    waiting: list[str] = []
    items: list[str] = []

    def close() -> None:
        if items:
            found.append("\n".join([*waiting, *items]))
            waiting.clear()
            items.clear()

    for line in (line.rstrip() for line in text.splitlines() if line.strip()):
        if line.startswith("## "):
            close()
            waiting[:] = [line]
        elif _ITEM.match(line) or (items and line[0].isspace()):
            items.append(line)
        elif line.endswith(":"):
            close()
            waiting.append(line)
        else:
            close()
            found.append("\n".join([*waiting, line]))
            waiting.clear()
    close()
    return found




def _bounded(block: str, size: int) -> Iterator[str]:
    """A block as it is, or cut between its lines, or between words if one line is longer than a piece."""
    current = ""
    for line in block.split("\n"):
        while len(line) > size:
            cut = line.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            if current:
                yield current
                current = ""
            yield line[:cut]
            line = line[cut:].strip()
        if current and len(current) + 1 + len(line) > size:
            yield current
            current = ""
        current = f"{current}\n{line}" if current else line
    if current:
        yield current


def pieces(text: str, size: int = PIECE) -> list[str]:
    result: list[str] = []
    for block in (part for whole in blocks(text) for part in _bounded(whole, size)):
        if result and len(result[-1]) + 2 + len(block) <= size:
            result[-1] += "\n\n" + block
        else:
            result.append(block)
    return result


def joined(parts: list[str]) -> str:
    """The pieces of an article as one text again. A list that was cut goes on without an empty line."""
    return "".join((("\n" if _ITEM.match(part) else "\n\n") if n else "") + part for n, part in enumerate(parts))


def sections(text: str) -> list[str]:
    """Each heading with everything below it. This is what a customer needs to read in one go."""
    found = [part.removeprefix("## ").strip() for part in re.split(r"\n+(?=## )", text) if part.strip()]
    return [part for section in found for part in ([section] if len(section) <= SECTION else pieces(section, SECTION))]


def read(path: Path) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8") as lines:
        for row in map(json.loads, lines):
            yield {"title": row["title"].strip(), "url": row["url"],
                   "text": from_html(row.get("html") or "") or row.get("text") or ""}


def load(articles: Iterable[dict[str, str]], store: CorpusStore) -> int:
    """Put the articles into the store, in one batch for the embedding model. Returns the number of pieces."""
    found = []
    for article in articles:
        key = hashlib.sha256(json.dumps([article["title"], article["url"], article["text"]]).encode()).hexdigest()
        parts = pieces(article["text"]) or [article["title"]]
        found.append((key, article, [
            Chunk(f"{article['title']}\n\n{part}", key[:16], article["url"], n, {"filename": article["title"]},
                  f"{key[:16]}-{n}", file_id=key[:16], ord=n)
            for n, part in enumerate(parts)]))
    found = [row for row in found if not store.has_file(row[0][:16])]
    if not found:
        return 0
    vectors = embed_texts([chunk.content for _, _, chunks in found for chunk in chunks])
    position = 0
    for key, article, chunks in found:
        store.add_document({"file_id": key[:16], "filename": article["title"], "source": article["url"], "sha256": key,
                            "n_units": 1, "lineage": {"kind": "help article"}},
                           chunks, vectors[position:position + len(chunks)])
        position += len(chunks)
    return position


def help_center(path: Path | None = None) -> HybridRetriever:
    """The articles in this file, or in DocMind's own library, with the search that suits them."""
    search = CONFIG.retriever
    search.mode, search.top_k_dense, search.top_k_sparse = "hybrid_rerank", CANDIDATES, CANDIDATES
    if search.reranker_model != "lexical":  # The stand-in for tests.
        search.reranker_model, search.reranker_revision = RANKER
    return HybridRetriever(CorpusStore(path))
