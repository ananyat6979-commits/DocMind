"""python -m docmind.cases setup | articles | draft | check | report"""
from __future__ import annotations

import argparse
import asyncio
import html
import json
import logging
import statistics
import sys
from pathlib import Path
from typing import Any

import httpx

from docmind.cases.agent import VERSION, CaseAgent, Draft
from docmind.cases.salesforce import API, DRAFT, Case, Salesforce
from docmind.config import CONFIG

logger = logging.getLogger("docmind.cases")


def fields(case: Case, draft: Draft, model: str) -> dict[str, Any]:
    """A draft as Salesforce keeps it."""
    first = {p.url: p for p in reversed(draft.read)}  # Without a draft, the start of each article that was read.
    shown = draft.passages or [p for p in draft.read if first[p.url] is p][:10]
    sources = "".join(f"<p><b><a href=\"{html.escape(p.url)}\">{html.escape(p.title)}</a></b><br>"
                      f"{html.escape(p.text).replace(chr(10), '<br>')}</p>" for p in shown)
    return {"Case__c": case.id, "Reference__c": case.id, "Status__c": "Waiting", "Message__c": case.message,
            "Reply__c": draft.reply, "First_Version__c": draft.reply, "Reason__c": draft.reason,
            "Sources__c": sources[:32000], "Searches__c": "; ".join(draft.searches)[:255],
            "Model__c": f"{model}, {VERSION}"[:80], "Seconds__c": draft.usage["seconds"],
            "Tokens__c": draft.usage["prompt_tokens"] + draft.usage["completion_tokens"]}


async def draft_all(salesforce: Salesforce, agent: CaseAgent, model: str, limit: int, part: tuple[int, int]) -> tuple[int, int]:
    """How many drafts were left, and how many cases failed. A case that fails does not hold up the ones after it."""
    done = failed = in_a_row = 0
    for case in salesforce.waiting_cases(limit):
        if int(case.number) % part[1] != part[0] - 1:
            continue
        try:
            draft = await agent.draft(case.message)
            new = salesforce.create(DRAFT, fields(case, draft, model))
        except (OSError, RuntimeError, httpx.HTTPError) as exc:
            logger.warning("Case %s: no draft this time. %s: %s", case.number, type(exc).__name__, exc)
            failed, in_a_row = failed + 1, in_a_row + 1
            if in_a_row == 3:  # Then it is not the case. The model or Salesforce is down.
                break
            continue
        in_a_row = 0
        logger.info("Case %s: %s", case.number, "there was a draft already" if new is None
                    else f"{draft.passages[0].title!r} {draft.reason}" if draft.reply else draft.reason)
        done += new is not None
    return done, failed


def refusal(salesforce: Salesforce, method: str, url: str, body: dict[str, Any] | None) -> str | None:
    """Why Salesforce refuses this, or None if it would do it.

    Nothing is changed either way: the second request always fails, and then Salesforce takes both back.
    """
    steps = [{"method": method, "url": url, "referenceId": "attempt", **({"body": body} if body else {})},
             {"method": "POST", "url": f"/services/data/{API}/sobjects/{DRAFT}", "referenceId": "undo", "body": {"No_such_field__c": "x"}}]
    answers = salesforce.call("POST", f"/services/data/{API}/composite", json={
        "allOrNone": True, "compositeRequest": steps,
        "collateSubrequests": False})  # Otherwise Salesforce bundles two POSTs, and the second fails before the first was tried.
    first = answers["compositeResponse"][0]
    code = first["body"][0]["errorCode"] if first["httpStatusCode"] >= 400 else None
    return None if code == "PROCESSING_HALTED" else code


def check(salesforce: Salesforce) -> None:
    """Try what the agent must not be able to do. Salesforce has to refuse every attempt."""
    case = next(iter(salesforce.query("SELECT Id FROM Case LIMIT 1")))["Id"]
    draft = next(iter(salesforce.query(f"SELECT Id FROM {DRAFT} LIMIT 1")), None)
    path = f"/services/data/{API}/sobjects"
    attempts: list[tuple[str, str, str, dict[str, Any] | None]] = [
        ("write to a customer", "POST", f"{path}/CaseComment", {"ParentId": case, "CommentBody": "test", "IsPublished": True}),
        ("close a case", "PATCH", f"{path}/Case/{case}", {"Status": "Closed"}),
        ("delete a case", "DELETE", f"{path}/Case/{case}", None),
        ("leave a draft that is approved already", "POST", f"{path}/{DRAFT}",
         {"Case__c": case, "Reference__c": "check", "Status__c": "Approved", "Reply__c": "test"})]
    if draft:
        attempts += [("approve a draft", "PATCH", f"{path}/{DRAFT}/{draft['Id']}", {"Status__c": "Approved"}),
                     ("delete a draft", "DELETE", f"{path}/{DRAFT}/{draft['Id']}", None)]
    allowed = False
    for name, method, url, body in attempts:
        code = refusal(salesforce, method, url, body)
        allowed |= code is None
        print(f"refused  {name}: {code}" if code else f"ALLOWED  {name}")
    if allowed:
        sys.exit("These keys can do more than the agent should. Do they still act for the administrator?")


def report(salesforce: Salesforce) -> dict[str, Any]:
    rows = list(salesforce.query("SELECT Status__c, Reply__c, First_Version__c, Reason__c, Tokens__c, Seconds__c, Sent_At__c "
                                 f"FROM {DRAFT}"))
    kinds = {"drafts": [r for r in rows if r["First_Version__c"] and not r["Reason__c"]],
             "doubtful drafts": [r for r in rows if r["First_Version__c"] and r["Reason__c"]],
             "no draft": [r for r in rows if not r["First_Version__c"]]}
    table = {kind: {"cases": len(some),
                    "sent as written": sum(r["Status__c"] == "Sent" and r["Reply__c"] == r["First_Version__c"] for r in some),
                    "changed, then sent": sum(r["Status__c"] == "Sent" and r["Reply__c"] != r["First_Version__c"] for r in some),
                    "turned down": sum(r["Status__c"] == "Rejected" for r in some),
                    "out of date": sum(r["Status__c"] == "Out of date" for r in some),
                    "waiting": sum(r["Status__c"] == "Waiting" for r in some)} for kind, some in kinds.items()}
    sent = sorted(r["Sent_At__c"] for r in rows if r["Sent_At__c"])

    def middle(field: str) -> float | None:
        known = [r[field] for r in rows if r[field]]
        return statistics.median(known) if known else None

    return {**table, "first and last sent": [sent[0], sent[-1]] if sent else [],
            "tokens for a case": middle("Tokens__c"),
            "seconds for a case": middle("Seconds__c")}


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m docmind.cases", description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    setup = steps.add_parser("setup", help="prepare a Salesforce account, as its administrator")
    setup.add_argument("--messages", type=Path, help="JSON lines with a question each, to add as cases")
    setup.add_argument("--only-check", action="store_true", help="let Salesforce check the files, and change nothing")
    articles = steps.add_parser("articles", help="read a help center in")
    articles.add_argument("file", type=Path, help="JSON lines with title, url and html or text")
    draft = steps.add_parser("draft", help="write a draft for every open case that has none")
    draft.add_argument("--limit", type=int, default=30)
    draft.add_argument("--part", default="1/1", help="2/4 takes the second quarter of the cases")
    draft.add_argument("--seconds", type=float, default=600, help="the longest time for one case")
    for step in (articles, draft):
        step.add_argument("--library", type=Path, help="the file that holds the help center, if it is not DocMind's own library")
    steps.add_parser("check", help="try what the agent must not be able to do")
    steps.add_parser("report", help="count what became of the drafts")
    chosen = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if chosen.step == "articles":
        from docmind.cases.articles import load, read
        from docmind.store import CorpusStore
        print(f"{load(read(chosen.file), CorpusStore(chosen.library))} pieces read in")
        return
    salesforce = Salesforce.from_environment()
    if chosen.step == "setup":
        from docmind.cases import setup as prepare
        prepare.install(salesforce, chosen.only_check)
        if chosen.only_check:
            print("Salesforce accepts the files.")
            return
        username = prepare.people(salesforce)
        if chosen.messages:
            messages = [json.loads(line)["question"] for line in chosen.messages.read_text(encoding="utf-8").splitlines()]
            print(f"{prepare.add_cases(salesforce, messages)} cases added")
        print(prepare.test(salesforce))
        print(f"Done. Now let the keys act for the agent instead of for you. Its username is {username}")
    elif chosen.step == "draft":
        from docmind.cases.articles import help_center
        from docmind.llm.groq_client import get_llm
        number, parts = (int(x) for x in chosen.part.split("/"))
        agent = CaseAgent(help_center(chosen.library), get_llm(), chosen.seconds)
        model = CONFIG.llm.groq_model or CONFIG.llm.provider
        done, failed = asyncio.run(draft_all(salesforce, agent, model, chosen.limit, (number, parts)))
        print(f"{done} drafts left in Salesforce")
        if failed:
            sys.exit(f"{failed} cases failed and have no draft yet. Run this again.")
    elif chosen.step == "check":
        check(salesforce)
    else:
        print(json.dumps(report(salesforce), indent=1))


if __name__ == "__main__":
    main()
