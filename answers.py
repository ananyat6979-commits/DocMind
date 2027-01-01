"""python answers.py 3/20: the practice questions of this part, one line for each answer."""
import asyncio
import json
import sys
from pathlib import Path

from docmind.cases.agent import CaseAgent
from docmind.cases.articles import help_center
from docmind.llm.gateway import GatewayLLM
from scripts.case_quality import questions

part, parts = map(int, sys.argv[1].split("/"))


async def main() -> None:
    library = help_center(Path("study/help.db"))
    for row in questions(Path("study"), "simulated")[part - 1::parts]:
        llm = GatewayLLM()
        try:
            draft = await CaseAgent(library, llm, 1800).draft(row["message"])
            result = {"reply": draft.reply, "reason": draft.reason, "wants": draft.wants, "searches": draft.searches,
                      "doubtful": bool(draft.reply and draft.reason), "passages": [vars(p) for p in draft.passages],
                      "read": [{"title": p.title, "url": p.url} for p in {p.url: p for p in draft.read}.values()],
                      "usage": draft.usage, "first": draft.first}
        except Exception as exc:
            result = {"reply": None, "reason": f"{type(exc).__name__}: {exc}", "searches": [], "passages": [], "read": [], "usage": {}, "first": {}}
        finally:
            await llm.aclose()
        print("ANSWER " + json.dumps({"way": "picks", "set": "simulated", **row, **result}), flush=True)


asyncio.run(main())
