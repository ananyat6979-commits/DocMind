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

from docmind.cases.agent import VERSION, CaseAgent, Draft
from docmind.cases.salesforce import DRAFT, Case, Salesforce, SalesforceError
from docmind.config import CONFIG

logger = logging.getLogger("docmind.cases")


def fields(case: Case, draft: Draft, model: str) -> dict[str, Any]:
    """A draft as Salesforce keeps it."""
    shown = draft.passages or draft.withdrawn or draft.read[:10]
    sources = "".join(f"<p><b><a href=\"{html.escape(p.url)}\">{html.escape(p.title)}</a></b><br>"
                      f"{html.escape(p.text).replace(chr(10), '<br>')}</p>" for p in shown)
    return {"Case__c": case.id, "Reference__c": case.id, "Status__c": "Waiting", "Message__c": case.message,
            "Reply__c": draft.reply, "First_Version__c": draft.reply, "Reason__c": draft.reason,
            "Sources__c": sources[:32000], "Searches__c": "; ".join(draft.searches)[:255],
            "Model__c": f"{model}, {VERSION}"[:80], "Seconds__c": draft.usage["seconds"],
            "Tokens__c": draft.usage["prompt_tokens"] + draft.usage["completion_tokens"]}


async def draft_all(salesforce: Salesforce, agent: CaseAgent, model: str, limit: int, part: tuple[int, int]) -> int:
    done = 0
    for case in salesforce.waiting_cases(limit):
        if int(case.number) % part[1] != part[0] - 1:
            continue
        draft = await agent.draft(case.message)
        new = salesforce.create(DRAFT, fields(case, draft, model))
        logger.info("Case %s: %s", case.number, "there was a draft already" if new is None
                    else draft.reason if draft.reply is None else f"a draft from {draft.passages[0].title!r}")
        done += new is not None
    return done


def check(salesforce: Salesforce) -> None:
    """Try what the agent must not be able to do. Every attempt has to fail."""
    case = next(iter(salesforce.query("SELECT Id FROM Case LIMIT 1")))["Id"]
    draft = next(iter(salesforce.query(f"SELECT Id FROM {DRAFT} LIMIT 1")), None)
    path = "/services/data/v65.0/sobjects"
    attempts: list[tuple[str, str, str, dict[str, Any] | None]] = [
        ("write to a customer", "POST", f"{path}/CaseComment",
         {"ParentId": case, "CommentBody": "test", "IsPublished": True}),
        ("close a case", "PATCH", f"{path}/Case/{case}", {"Status": "Closed"}),
        ("delete a case", "DELETE", f"{path}/Case/{case}", None),
        ("leave a draft that is approved already", "POST", f"{path}/{DRAFT}",
         {"Case__c": case, "Reference__c": "check", "Status__c": "Approved", "Reply__c": "test"})]
    if draft:
        attempts += [("approve a draft", "PATCH", f"{path}/{DRAFT}/{draft['Id']}", {"Status__c": "Approved"}),
                     ("delete a draft", "DELETE", f"{path}/{DRAFT}/{draft['Id']}", None)]
    allowed = []
    for name, method, url, body in attempts:
        try:
            salesforce.call(method, url, json=body)
            allowed.append(name)
            print(f"ALLOWED  {name}")
        except SalesforceError as exc:
            print(f"refused  {name}: {exc.code}")
    if allowed:
        sys.exit("The agent's account can do more than it should. Is it still the administrator's?")


def report(salesforce: Salesforce) -> dict[str, Any]:
    rows = list(salesforce.query("SELECT Status__c, Reply__c, First_Version__c, Tokens__c, Seconds__c, Sent_At__c "
                                 f"FROM {DRAFT}"))
    written = [row for row in rows if row["First_Version__c"]]
    sent = [row for row in rows if row["Status__c"] == "Sent"]
    decided = sorted(row["Sent_At__c"] for row in sent if row["Sent_At__c"])
    return {"cases": len(rows), "drafts": len(written), "left to a person": len(rows) - len(written),
            "sent as written": sum(row["Reply__c"] == row["First_Version__c"] for row in sent if row["First_Version__c"]),
            "changed, then sent": sum(row["Reply__c"] != row["First_Version__c"] for row in sent if row["First_Version__c"]),
            "turned down": sum(row["Status__c"] == "Rejected" for row in written),
            "written by a person": sum(not row["First_Version__c"] for row in sent),
            "waiting": sum(row["Status__c"] == "Waiting" for row in rows),
            "first and last sent": [decided[0], decided[-1]] if decided else [],
            "tokens for a case": statistics.median(row["Tokens__c"] for row in rows) if rows else None,
            "seconds for a case": statistics.median(row["Seconds__c"] for row in rows) if rows else None}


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
    steps.add_parser("check", help="try what the agent must not be able to do")
    steps.add_parser("report", help="count what became of the drafts")
    chosen = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if chosen.step == "articles":
        from docmind.cases.articles import load, read
        from docmind.store import CorpusStore
        print(f"{load(read(chosen.file), CorpusStore())} pieces read in")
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
        print(f"Done. Now let the keys act for the agent instead of for you. Its username is {username}")
    elif chosen.step == "draft":
        from docmind.llm.groq_client import get_llm
        from docmind.retrieval.hybrid import HybridRetriever
        number, parts = (int(x) for x in chosen.part.split("/"))
        agent = CaseAgent(HybridRetriever(), get_llm(), chosen.seconds)
        model = CONFIG.llm.groq_model or CONFIG.llm.provider
        print(f"{asyncio.run(draft_all(salesforce, agent, model, chosen.limit, (number, parts)))} drafts left in Salesforce")
    elif chosen.step == "check":
        check(salesforce)
    else:
        print(json.dumps(report(salesforce), indent=1))


if __name__ == "__main__":
    main()
