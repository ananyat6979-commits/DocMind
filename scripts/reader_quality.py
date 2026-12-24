"""Measure the reader on questions whose right answers are known.

    python scripts/reader_quality.py prepare questions.json --split tuning --each 100
    python scripts/reader_quality.py ask questions.json answers.json --url http://127.0.0.1:11434 --model qwen2.5:7b
    python scripts/reader_quality.py report answers.json [answers-of-a-change.json] [--floor 0.7]

The questions come from SQuAD 2.0. Half of them have an answer in the documents. The other half were
written to look as if they had one. Every article is loaded and searched like any other document, so
the reader gets the passages that the API would give it.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from docmind.evaluation.metrics import answer_em, answer_f1, is_relevant, normalize  # noqa: E402

SQUAD = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
SQUAD_SHA256 = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def articles(split: str) -> list[dict[str, Any]]:
    """The two halves share no article. Earlier studies in this repository used the same halves."""
    raw = urllib.request.urlopen(SQUAD, timeout=120).read()
    if hashlib.sha256(raw).hexdigest() != SQUAD_SHA256:
        raise ValueError("SQuAD 2.0 is not the file that this study used")
    found = sorted(json.loads(raw)["data"], key=lambda a: digest("squad-review-v1:" + a["title"]))
    middle = len(found) // 2
    return found[:middle] if split == "tuning" else found[middle:]


def used_before() -> set[str]:
    """Questions that chose an earlier prompt say little about this one."""
    designs = (ROOT / "reports/releases").glob("r1[123]/design.json")
    return {row["id"] for path in designs for row in json.loads(path.read_text()).get("rows", [])}


def prepare(split: str, each: int) -> dict[str, Any]:
    from docmind.ingestion.pipeline import ingest
    from docmind.retrieval.hybrid import HybridRetriever
    from docmind.store import CorpusStore

    chosen: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as folder:
        store = CorpusStore(Path(folder) / "library.db")
        candidates = []
        for article in articles(split):
            path = Path(folder) / f"{article['title']}.txt"
            path.write_text("\n\n".join(p["context"] for p in article["paragraphs"]), encoding="utf-8")
            ingest(path, store=store, expected_language="en")
            candidates += [
                (paragraph["context"], article["title"], question)
                for paragraph in article["paragraphs"] for question in paragraph["qas"]
            ]
        candidates.sort(key=lambda c: digest("reader-quality-v1:" + c[2]["id"]))
        retriever, seen, skip = HybridRetriever(store), set(), used_before()
        missing = {True: each, False: each}
        for context, title, question in candidates:
            answerable = not question["is_impossible"]
            if not missing[answerable] or (context, answerable) in seen or question["id"] in skip:
                continue
            passages = retriever.search(question["question"])
            around = [
                context[max(0, a["answer_start"] - 20) : a["answer_start"] + len(a["text"]) + 20]
                for a in question["answers"]
            ]
            if answerable and not any(is_relevant(p.chunk.content, around) for p in passages):
                continue  # The search missed it. This study is about the reader.
            seen.add((context, answerable))
            missing[answerable] -= 1
            chosen.append({
                "id": question["id"], "article": title, "question": question["question"],
                "references": sorted({a["text"] for a in question["answers"]}),
                "passages": [
                    # The API gives random IDs. Here they stay the same, so that a run can be repeated.
                    {"id": str(uuid.uuid5(uuid.NAMESPACE_URL, p.chunk.content)), "text": p.chunk.content}
                    for p in passages
                ],
            })
        if any(missing.values()):
            raise ValueError(f"Not enough questions: {missing} are missing")
    return {"source": SQUAD, "source_sha256": SQUAD_SHA256, "license": "CC-BY-SA-4.0",
            "split": split, "questions": sorted(chosen, key=lambda q: q["id"])}


class Passages:
    """Stands where the search is, and returns what it found when the questions were prepared."""

    def __init__(self, passages: list[dict[str, str]]) -> None:
        self.passages = passages

    def search(self, question: str, file_ids: Any = None) -> list[Any]:
        from docmind.models import Chunk, SearchResult

        return [
            SearchResult(Chunk(p["text"], "article", "article.txt", i, chunk_id=p["id"], file_id="article"),
                         1.0 / (i + 1), "dense")
            for i, p in enumerate(self.passages)
        ]


async def ask_all(questions: list[dict[str, Any]], parallel: int, seconds: float) -> list[dict[str, Any]]:
    from docmind.agent.reader import CitedReader
    from docmind.llm.gateway import GatewayLLM

    places = asyncio.Semaphore(parallel)

    async def ask(question: dict[str, Any]) -> dict[str, Any]:
        async with places:
            started, llm = time.monotonic(), GatewayLLM()
            row = {"id": question["id"], "article": question["article"], "answerable": bool(question["references"])}
            try:
                answer = await CitedReader(Passages(question["passages"]), llm, seconds).arun(question["question"])
            except Exception as exc:  # A question without an answer stays in the result, as a failure.
                row.update(outcome=type(exc).__name__, answer="", shown="")
            else:
                outcome = "not_found" if answer.abstained else (
                    "answered" if answer.finish_reason == "final_answer" else answer.finish_reason)
                row.update(outcome=outcome, answer=answer.short_answer or "",
                           shown=answer.answer if outcome == "answered" else "",
                           quotes=[e["status"] for e in answer.evidence],
                           output_tokens=answer.timings.get("completion_tokens"))
                if draft := answer.citation_report.get("withdrawn"):
                    row["withdrawn"] = {**{key: row[key] for key in ("id", "article", "answerable")},
                                        "outcome": "answered", "answer": draft["short_answer"] or "",
                                        "shown": draft["answer"], "quotes": [e["status"] for e in draft["claims"]]}
            finally:
                await llm.aclose()
            row["seconds"] = round(time.monotonic() - started, 2)
            print(json.dumps(row), flush=True)
            return row

    return list(await asyncio.gather(*map(ask, questions)))


def shows(text: str, references: list[str]) -> bool:
    """Whether a right answer is in the text. Whole words only, so that 3 is not found in 1923."""
    def words(value: str) -> str:
        return " " + " ".join(re.findall(r"\w+", normalize(value))) + " "

    return any(words(reference) in words(text) for reference in references)


def score(rows: list[dict[str, Any]], questions: dict[str, dict[str, Any]]) -> None:
    """SQuAD's own rules: overlap with the closest right answer. Where there is none, only "not found" is right."""
    for row in rows + [r["withdrawn"] for r in rows if "withdrawn" in r]:
        references = questions[row["id"]]["references"]
        row["found"] = float(shows(row["shown"], references))
        if not references:
            row["f1"] = row["exact"] = float(row["outcome"] == "not_found")
        elif row["outcome"] == "answered":
            row["f1"] = round(max(answer_f1(row["answer"], r) for r in references), 4)
            row["exact"] = max(answer_em(row["answer"], r) for r in references)
        else:
            row["f1"] = row["exact"] = 0.0


def summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    """One number per question of interest. The first runs did not keep everything, so some are not a number."""
    def share(chosen: list[dict[str, Any]], outcome: str) -> float:
        return sum(r["outcome"] == outcome for r in chosen) / len(chosen)

    has = [r for r in rows if r["answerable"]]
    none = [r for r in rows if not r["answerable"]]
    given = [r.get("quotes") for r in rows if r["outcome"] == "answered"]
    return {
        "questions": len(rows),
        "f1": float(np.mean([r["f1"] for r in rows])),
        "exact": float(np.mean([r["exact"] for r in rows])),
        "f1_where_there_is_an_answer": float(np.mean([r["f1"] for r in has])),
        "found": float(np.mean([r.get("found", np.nan) for r in has])),
        "missed": share(has, "not_found"),
        "invented": share(none, "answered"),
        "quoted": np.nan if None in given else (
            sum(bool(q) and set(q) <= {"literal", "normalized"} for q in given) / max(1, len(given))),
        "unusable": sum(r["outcome"] not in ("answered", "not_found") for r in rows) / len(rows),
    }


def difference(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> dict[str, list[float]]:
    """After minus before on the same questions, with 95% intervals. Whole articles are drawn again,
    because the questions about one article are alike."""
    pairs = {r["id"]: r for r in after}
    if len(pairs) != len(before) or any(r["id"] not in pairs for r in before):
        raise ValueError("Both files must answer the same questions")
    by_article: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for row in before:
        by_article.setdefault(row["article"], []).append((row, pairs[row["id"]]))
    groups, random = list(by_article.values()), np.random.default_rng(7)
    drawn = []
    for _ in range(2000):
        sample = [pair for i in random.integers(0, len(groups), len(groups)) for pair in groups[i]]
        old, new = summary([p[0] for p in sample]), summary([p[1] for p in sample])
        drawn.append({name: new[name] - old[name] for name in new})
    old, new = summary(before), summary(after)
    return {
        name: [new[name] - old[name], *np.quantile([d[name] for d in drawn], [0.025, 0.975])]
        for name in new if name != "questions"
    }


def load(files: list[Path]) -> list[dict[str, Any]]:
    """The runs in these files. Parts of one run have the same name and are put together."""
    runs: dict[str, dict[str, Any]] = {}
    for path in files:
        part = json.loads(path.read_text())
        run = runs.setdefault(part["name"], {**part, "rows": []})
        if any(run.get(key) != part.get(key) for key in part if key != "rows"):
            raise ValueError(f"{path} is not a part of the run {part['name']}")
        run["rows"] += part["rows"]
    return list(runs.values())


def report(runs: list[dict[str, Any]]) -> str:
    lines = ["| | " + " | ".join(run["name"] for run in runs) + (" | Difference |" if len(runs) == 2 else " |"),
             "| --- |" + " --- |" * (len(runs) + (len(runs) == 2))]
    change = difference(runs[0]["rows"], runs[1]["rows"]) if len(runs) == 2 else {}
    found = [summary(run["rows"]) for run in runs]
    labels = {"f1": "Right, by overlap with the right answer (F1)", "exact": "Right, word for word",
              "f1_where_there_is_an_answer": "F1 where the passages hold the answer",
              "found": "A right answer is in the text shown, where the passages hold one",
              "missed": "Said \"not found\" although they hold it", "invented": "Answered although there is no answer",
              "quoted": "Answers with every quote found, the others are held back",
              "unusable": "Unusable output or error"}
    for name, label in labels.items():
        cells = ["not kept" if np.isnan(one[name]) else f"{100 * one[name]:.1f}%" for one in found]
        if change:
            middle, low, high = (100 * value for value in change[name])
            cells.append("" if np.isnan(middle) else f"{middle:+.1f} ({low:+.1f} to {high:+.1f})")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write(path: Path, result: dict[str, Any], many: str) -> None:
    """One question or answer per line, so that a diff shows which ones changed."""
    head = json.dumps({key: value for key, value in result.items() if key != many}, ensure_ascii=False)
    lines = ",\n".join(json.dumps(one, ensure_ascii=False) for one in result[many])
    path.write_text(f'{head[:-1]}, "{many}": [\n{lines}\n]}}\n', encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    making = commands.add_parser("prepare")
    making.add_argument("out", type=Path)
    making.add_argument("--split", choices=("tuning", "final"), required=True)
    making.add_argument("--each", type=int, required=True, help="questions with, and as many without an answer")
    asking = commands.add_parser("ask")
    asking.add_argument("questions", type=Path)
    asking.add_argument("out", type=Path)
    asking.add_argument("--url", required=True, help="an OpenAI-compatible server, or several with commas")
    asking.add_argument("--model", required=True)
    asking.add_argument("--name", default="reader")
    asking.add_argument("--prompt", type=Path, help="try these instructions instead of the reader's own")
    asking.add_argument("--no-second-look", action="store_true", help="take the first answer as it is")
    asking.add_argument("--parallel", type=int, default=1)
    asking.add_argument("--seconds", type=float, default=600.0, help="time limit for one question")
    asking.add_argument("--part", default="1/1", help="ask only this part, such as 2/4")
    reporting = commands.add_parser("report")
    reporting.add_argument("answers", type=Path, nargs="+")
    reporting.add_argument("--first-answers", action="store_true", help="as if there had been no second look")
    reporting.add_argument("--floor", type=float, default=0.0, help="fail if the last F1 is below this")
    args = parser.parse_args()

    if args.command == "prepare":
        write(args.out, prepare(args.split, args.each), "questions")
    elif args.command == "ask":
        os.environ.update(DOCMIND_LLM_PROVIDER="gateway", DOCMIND_GATEWAY_URL=args.url, DOCMIND_LLM_MODEL=args.model)
        from docmind.agent import reader

        if args.prompt:
            reader.SYSTEM = args.prompt.read_text(encoding="utf-8")
        if args.no_second_look:
            reader.CitedReader.second_look = lambda *_: None
        questions = json.loads(args.questions.read_text())["questions"]
        part, parts = map(int, args.part.split("/"))
        rows = asyncio.run(ask_all(questions[part - 1 :: parts], args.parallel, args.seconds))
        score(rows, {q["id"]: q for q in questions})
        result = {"name": args.name, "model": args.model, "prompt_sha256": digest(reader.SYSTEM),
                  "second_look_sha256": None if args.no_second_look else digest(reader.SECOND_LOOK),
                  "questions_sha256": digest(json.dumps(questions, sort_keys=True)), "rows": rows}
        write(args.out, result, "rows")
    else:
        runs = load(args.answers)
        if args.first_answers:
            for run in runs:
                run["rows"] = [row.get("withdrawn", row) for row in run["rows"]]
        print(report(runs))
        if (f1 := summary(runs[-1]["rows"])["f1"]) < args.floor:
            raise SystemExit(f"The reader got worse: F1 is {f1:.3f}, and has to be at least {args.floor}")


if __name__ == "__main__":
    main()
