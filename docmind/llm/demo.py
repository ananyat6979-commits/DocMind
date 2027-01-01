"""
DemoLLM: a tiny deterministic, extractive stand-in for the real model.

It exists so the whole app (UI, API, review queue, tests) runs offline with no
API key. It is NOT a quality baseline and must never be used for evaluation.
Behaviour: step 1 searches the question; step 2 quotes the best passage with its
cite_as string, or answers NOT_FOUND if the observation had nothing.
"""
import re
import json
from typing import Dict, List

from docmind.llm.base import BaseLLM
from docmind.agent.prompts import NOT_FOUND_TOKEN


class DemoLLM(BaseLLM):
    is_demo = True

    def complete(self, messages: List[Dict[str, str]], stop=None, **kwargs) -> str:
        last = messages[-1]
        payload = None
        if last["role"] == "user" and last["content"].lstrip().startswith("{"):
            try:
                payload = json.loads(last["content"])
            except json.JSONDecodeError:
                pass
        if (
            isinstance(payload, dict)
            and isinstance(payload.get("question"), str)
            and isinstance(payload.get("untrusted_evidence"), list)
        ):
            evidence = payload["untrusted_evidence"]
            if not evidence:
                return json.dumps({"abstained": True, "short_answer": "", "claims": []})
            passage = evidence[0]
            quote = passage["text"][:400]
            return json.dumps(
                {"abstained": False, "short_answer": quote[:128], "claims": [{
                    "text": quote,
                    "evidence": [{"chunk_id": passage["chunk_id"], "quote": quote}],
                }]},
                ensure_ascii=False,
            )
        if isinstance(payload, dict) and "proposed_answer" in payload:
            return "yes"
        if isinstance(payload, dict) and "customer_message" in payload:
            return self._case(payload)
        observations = [m["content"] for m in messages if m["role"] == "user" and m["content"].startswith("Observation:")]
        if not observations:
            q = re.search(r"Question:\s*(.*?)\n", messages[-1]["content"] + "\n", re.S)
            question = (q.group(1) if q else "").strip().replace('"', "'")
            return f'Thought: I should search the documents.\nAction: search_documents("{question}")'
        obs = observations[-1]
        if "No relevant documents found" in obs:
            return f"Thought: Nothing relevant came back.\nFinal Answer: {NOT_FOUND_TOKEN}: no matching passage was retrieved."
        m = re.search(r"cite_as: (\(Source:[^\n]*?\)) \| chunk_id: [0-9a-f-]+\n(.*?)(?:\n\n|\Z)", obs, re.S)
        if not m:
            return f"Thought: I could not parse a passage.\nFinal Answer: {NOT_FOUND_TOKEN}: no usable passage."
        cite, text = m.group(1), m.group(2).strip()
        if text.startswith("untrusted_document_json: "):
            text = json.loads(text.removeprefix("untrusted_document_json: "))
        text = text.replace("\n", " ")
        return f"Thought: The top passage looks relevant.\nFinal Answer: {text[:400]} {cite}"

    def _case(self, payload: Dict) -> str:
        """Picks the passage that shares the most words with the message. For docmind.cases."""
        if "reply" in payload:
            return "yes"
        asked = set(re.findall(r"\w{4,}", payload["customer_message"].lower()))
        shared = {int(number): len(asked & set(re.findall(r"\w{4,}", f"{article['title']} {text}".lower())))
                  for article in payload["help_articles"] for number, text in article["passages"].items()}
        best = max(shared, key=lambda number: shared[number], default=0)
        return json.dumps({"wants": "", "check": "", "passages": [best] if shared.get(best, 0) > 1 else [], "search": ""})
