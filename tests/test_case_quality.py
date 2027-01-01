"""The numbers of the study have to follow from its records. Nothing here calls a model."""
import json

import pytest

from scripts import case_quality as quality

PAGE = {"text": "Click Edit.", "title": "Editing", "url": "https://help.example/edit"}


def answer(number, way, score, doubtful=False, invented=""):
    """Customer `number` and one draft. No draft if the score is 0."""
    copied = way == "picks"
    return {"id": f"expert-{number}", "set": "expert", "way": way, "message": f"Question {number}", "expert": f"Answer {number}", "missing": False,
            "urls": [f"https://help.example/{number}"], "read": [PAGE], "searches": ["a", "b"], "passages": [PAGE] if copied and score else [],
            "reply": "Click Edit." if score else None, **({"doubtful": doubtful} if copied else {}),
            "usage": {"prompt_tokens": 1000, "completion_tokens": 50, "calls": 2, "seconds": 3.0},
            **({"match": {"why": "", "score": score}, "support": {"invented": invented, "found": bool(invented)}} if score else {})}


@pytest.fixture
def answers():
    return [answer(1, "picks", 5), answer(2, "picks", 2, doubtful=True), answer(3, "picks", 0), answer(4, "picks", 4),
            answer(1, "writes", 5), answer(2, "writes", 4), answer(3, "writes", 1, invented="Call us."), answer(4, "writes", 0)]


def test_the_report_counts_what_is_in_the_records(answers, tmp_path):
    other = [{**a, "match": {"why": "", "score": 3}} if a["reply"] else a for a in answers]
    for name, rows, judge in (("one", answers, "one"), ("two", other, "two")):
        (tmp_path / f"{name}.json").write_text(json.dumps({"model": "m:7b", "answers": rows, "judge": judge}), encoding="utf-8")
    quality.pack([tmp_path / "one.json", tmp_path / "two.json"], tmp_path / "records")
    files = sorted((tmp_path / "records").glob("*.json"))
    assert [f.name for f in files] == ["m-7b-picks-expert.json", "m-7b-writes-expert.json"]
    records = [a for f in files for a in json.loads(f.read_text(encoding="utf-8"))["answers"]]
    assert "message" not in records[0] and "expert" not in records[0]
    picks, writes, difference = quality.report(records)
    assert (picks["cases"], picks["drafts"], picks["solved"][0]) == (4, 3, .5)
    assert picks["without doubt"] == [2, 2] and picks["doubtful"] == [1, 0] and picks["gap"][0] == 1
    assert writes["solved"][0] == .5 and writes["invented"] == 1 and writes["tokens"] == [1000, 50]
    assert picks["solved, second judge"][0] == 0 and picks["judges agree"] == [1, 3]
    assert difference["way"] == "writes minus picks" and difference["solved"][0] == 0 and difference["solved"][1] < 0 < difference["solved"][2]


def test_known_replies_are_judged_only_for_what_they_are_for(answers, monkeypatch):
    asked = []

    def call(url, model, system, user, properties):
        asked.append((list(properties)[-1], user["reply"]))
        return {"why": "", "score": 1} if "score" in properties else {"invented": "", "found": False}

    monkeypatch.setattr(quality, "call", call)
    known = quality.controls(answers[:4], 1)
    assert [k["set"] for k in known] == list(quality.CONTROLS) and known[0]["reply"] == known[0]["expert"] != known[1]["reply"]
    quality.judge(known, ["a server"], "a judge", 1, ["match", "support"])
    assert [kind for kind, _ in asked] == ["score", "score", "found"] and asked[2][1].startswith("Click Edit.\n\n")


def test_the_page_shows_both_drafts_of_each_customer(answers):
    shown = quality.page(answers, "a model")
    assert [c["message"] for c in shown["cases"]] == [f"Question {n}" for n in range(1, 5)]
    third = shown["cases"][2]
    assert "passages" not in third["picks"] and third["writes"]["invented"] == "Call us." and third["picks"]["tokens"] == 1050
