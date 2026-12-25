"""The measurement of the reader: how it counts, and that it goes through the reader of the API."""

import asyncio
import json
from pathlib import Path

import pytest

from docmind.agent import reader
from docmind.llm import gateway
from scripts import reader_quality

QUESTIONS = {
    "with": {"id": "with", "article": "Pumps", "references": ["300 degrees", "300"], "question": "How hot may it get?",
             "passages": [{"id": "p1", "text": "The coolant stays below 300 degrees."}]},
    "without": {"id": "without", "article": "Pumps", "references": [], "question": "How cold may it get?",
                "passages": [{"id": "p1", "text": "The coolant stays below 300 degrees."}]},
}


def answers(*outcomes):
    rows = [{"id": name, "article": "Pumps", "answerable": bool(QUESTIONS[name]["references"]),
             "outcome": outcome, "answer": answer, "shown": answer, "quotes": ["literal"]}
            for name, outcome, answer in outcomes]
    reader_quality.score(rows, QUESTIONS)
    return rows


@pytest.mark.parametrize(("name", "outcome", "answer", "f1"), [
    ("with", "answered", "300 degrees", 1.0),
    ("with", "answered", "below 300 degrees", 0.8),
    ("with", "not_found", "", 0.0),
    ("with", "format_failure", "", 0.0),
    ("without", "not_found", "", 1.0),
    ("without", "answered", "300 degrees", 0.0),
    ("without", "DeadlineExceeded", "", 0.0),
])
def test_only_not_found_is_right_where_there_is_no_answer(name, outcome, answer, f1):
    assert answers((name, outcome, answer))[0]["f1"] == f1


@pytest.mark.parametrize(("text", "right"), [
    ("It stays below 300 degrees.", True), ("It stays below 3000 degrees.", False), ("", False)])
def test_a_right_answer_is_found_in_the_text_shown(text, right):
    assert reader_quality.shows(text, ["300"]) is right


def test_a_change_is_compared_on_the_same_questions():
    careful = answers(("with", "not_found", ""), ("without", "not_found", ""))
    bold = answers(("with", "answered", "300"), ("without", "answered", "300"))
    change = reader_quality.difference(careful, bold)
    assert (change["missed"][0], change["invented"][0], change["f1"][0]) == (-1.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="same questions"):
        reader_quality.difference(careful, bold[:1])


def test_the_reader_of_the_api_gives_the_answers(monkeypatch):
    class Model:
        call_records = []

        async def acomplete(self, messages, **kwargs):
            asked = json.loads(messages[1]["content"])
            if "proposed_answer" in asked:
                return "No" if "heavy" in asked["question"] else "Yes"
            if "cold" in asked["question"]:
                return '{"abstained":true,"short_answer":"","claims":[]}'
            quote = {"chunk_id": asked["untrusted_evidence"][0]["chunk_id"], "quote": "stays below 300 degrees"}
            return json.dumps({"abstained": False, "short_answer": "300 degrees",
                               "claims": [{"text": "It stays below 300 degrees.", "evidence": [quote]}]})

        async def aclose(self):
            pass

    monkeypatch.setattr(gateway, "GatewayLLM", Model)
    heavy = {**QUESTIONS["without"], "id": "heavy", "question": "How heavy may it get?"}
    rows = asyncio.run(reader_quality.ask_all([*QUESTIONS.values(), heavy], 2, 30))
    assert [(row["outcome"], row["answer"]) for row in rows] == [
        ("answered", "300 degrees"), ("not_found", ""), ("not_found", "")]
    assert (rows[0]["quotes"], rows[0]["shown"], rows[1]["shown"]) == (["literal"], "It stays below 300 degrees.", "")
    # What the second look took back is kept and scored too, to see what the look is worth.
    reader_quality.score(rows, {**QUESTIONS, "heavy": heavy})
    assert (rows[2]["f1"], rows[2]["withdrawn"]["f1"]) == (1.0, 0.0)
    assert rows[2]["withdrawn"]["shown"] == "It stays below 300 degrees." and "withdrawn" not in rows[1]


def test_parts_are_put_together_and_a_drop_fails(tmp_path, monkeypatch, capsys):
    files = []
    for number, name in enumerate(QUESTIONS):
        files.append(str(tmp_path / f"{number}.json"))
        run = {"name": "reader", "model": "m", "prompt_sha256": "p", "questions_sha256": "q",
               "rows": answers((name, "not_found", ""))}
        (tmp_path / f"{number}.json").write_text(json.dumps(run))
    monkeypatch.setattr("sys.argv", ["reader_quality.py", "report", *files, "--floor", "0.5"])
    reader_quality.main()
    assert "| Right, word for word | 50.0% |" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["reader_quality.py", "report", *files, "--floor", "0.6"])
    with pytest.raises(SystemExit, match="got worse"):
        reader_quality.main()


def test_the_report_says_what_its_files_say_about_the_reader_in_use():
    study = Path("reports/releases/r16")
    runs = reader_quality.load([study / "final/before.json", study / "final/now.json"])
    assert reader_quality.report(runs) in (study / "README.md").read_text(encoding="utf-8")
    measured = (runs[1]["prompt_sha256"], runs[1]["second_look_sha256"])
    in_use = (reader_quality.digest(reader.SYSTEM), reader_quality.digest(reader.SECOND_LOOK))
    assert measured == in_use, "The study measured other instructions. Measure these, or say so in its report."
