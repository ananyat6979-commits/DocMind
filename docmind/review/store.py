"""
Review queue: persistent human-in-the-loop decisions.

Lifecycle of an answer:
  draft                    current policy permits an explicitly unverified draft
  auto_approved            historical automatic decision, retained for compatibility
  pending                  policy flagged it; waiting for a reviewer
  approved | edited | rejected    reviewer decision (edited keeps the corrected text)

Approved and edited items export to a JSON testset, so every review improves the
evaluation set (the feedback loop that makes this more than a UI button).
"""
import json
import time
from typing import Dict, List, Optional

from docmind.db import connect
from docmind.models import AgentResponse

SCHEMA = """
CREATE TABLE IF NOT EXISTS reviews (
    response_id    TEXT PRIMARY KEY,
    created_at     REAL NOT NULL,
    user           TEXT NOT NULL,
    question       TEXT NOT NULL,
    answer         TEXT NOT NULL,
    sources_json   TEXT NOT NULL,
    reasons_json   TEXT NOT NULL,
    status         TEXT NOT NULL,
    reviewer       TEXT,
    edited_answer  TEXT,
    note           TEXT,
    decided_at     REAL
);
CREATE INDEX IF NOT EXISTS idx_reviews_status ON reviews(status, created_at);
"""

DECISIONS = {"approved", "edited", "rejected"}


class SelfReview(Exception):
    """The person who asked the question tried to approve its answer."""


def _source_payload(resp: AgentResponse) -> List[Dict]:
    cited = {s.chunk.chunk_id for s in resp.cited_sources}
    return [
        {
            "chunk_id": s.chunk.chunk_id,
            "file_id": s.chunk.file_id,
            "filename": s.chunk.filename(),
            "page": s.chunk.metadata.get("page"),
            "section": s.chunk.metadata.get("section"),
            "content": s.chunk.content,
            "score": round(float(s.score), 4),
            "cited": s.chunk.chunk_id in cited,
        }
        for s in resp.sources
    ]


class ReviewStore:
    def __init__(self, db_path=None):
        self.db_path = db_path
        with connect(self.db_path) as conn:
            conn.executescript(SCHEMA)
            columns = {r["name"] for r in conn.execute("PRAGMA table_info(reviews)")}
            if "response_info" not in columns:
                conn.execute("ALTER TABLE reviews ADD COLUMN response_info TEXT NOT NULL DEFAULT '{}'")

    def record(self, resp: AgentResponse, user: str = "anonymous") -> str:
        status = "pending" if resp.needs_review else ("draft" if resp.release_policy_version != "legacy" else "auto_approved")
        with connect(self.db_path) as conn:
            from docmind.postgres import Connection
            if isinstance(conn,Connection):
                conn.corpus_lock(shared=True)
                corpus_present = True
            else:
                conn.execute("BEGIN IMMEDIATE")
                corpus_present = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'").fetchone() is not None
            if corpus_present:
                for source in resp.sources:
                    if not conn.execute("SELECT 1 FROM chunks WHERE chunk_id=? AND file_id=?",(source.chunk.chunk_id,source.chunk.file_id)).fetchone():
                        raise ValueError("Corpus changed during answer generation; retry the query")
            conn.execute(
                "INSERT OR REPLACE INTO reviews(response_id, created_at, user, question, answer, sources_json,"
                " reasons_json, status, response_info) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (resp.response_id, time.time(), user, resp.query, resp.answer,
                 json.dumps(_source_payload(resp)), json.dumps(resp.review_reasons), status,
                 json.dumps({"abstained":resp.abstained,"latency_ms":resp.latency_ms,"llm_calls":resp.llm_calls,
                     "citation_report":resp.citation_report,"finish_reason":resp.finish_reason,
                     "release_policy_version":resp.release_policy_version,"release_mode":resp.release_mode,
                     "release_state":resp.release_state,"hold_reasons":resp.hold_reasons,
                     "warnings":resp.warnings,"evidence":resp.evidence,"document_context":resp.document_context})),
            )
        return status

    def get(self, response_id: str) -> Optional[Dict]:
        with connect(self.db_path) as conn:
            row = conn.execute("SELECT * FROM reviews WHERE response_id=?", (response_id,)).fetchone()
        return self._decode(row) if row else None

    def status_of(self, response_id: str) -> Optional[str]:
        item = self.get(response_id)
        return item["status"] if item else None

    def pending(self, limit: int = 50) -> List[Dict]:
        with connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM reviews WHERE status='pending' ORDER BY created_at LIMIT ?", (limit,)
            ).fetchall()
        return [self._decode(r) for r in rows]

    def decide(self, response_id: str, decision: str, reviewer: str,
               edited_answer: Optional[str] = None, note: str = "") -> bool:
        if decision not in DECISIONS:
            raise ValueError(f"decision must be one of {sorted(DECISIONS)}")
        if decision == "edited" and not (edited_answer and edited_answer.strip()):
            raise ValueError("edited decision requires edited_answer")
        with connect(self.db_path) as conn:
            row = conn.execute("SELECT user FROM reviews WHERE response_id=?", (response_id,)).fetchone()
            if row and row["user"] == reviewer and decision != "rejected":
                raise SelfReview("Someone other than the person who asked must approve this answer")
            cur = conn.execute(
                "UPDATE reviews SET status=?, reviewer=?, edited_answer=?, note=?, decided_at=?"
                " WHERE response_id=? AND status IN ('pending','draft')",
                (decision, reviewer, edited_answer if decision == "edited" else None, note, time.time(), response_id),
            )
            return cur.rowcount > 0

    def stats(self) -> Dict[str, int]:
        with connect(self.db_path) as conn:
            rows = conn.execute("SELECT status, COUNT(*) AS n FROM reviews GROUP BY status").fetchall()
        out = {r["status"]: r["n"] for r in rows}
        out["total"] = sum(out.values())
        return out

    def export_testset(self, path: str) -> int:
        """Write reviewer-approved/edited Q&A (with their evidence) as a testset."""
        with connect(self.db_path) as conn:
            rows = conn.execute("SELECT * FROM reviews WHERE status IN ('approved','edited')").fetchall()
        items = []
        for r in rows:
            d = self._decode(r)
            items.append({
                "id": d["response_id"],
                "question": d["question"],
                "ground_truth": d["edited_answer"] or d["answer"],
                "answerable": bool(d["edited_answer"]) or not d["response_info"].get("abstained", "abstained" in d["reasons"]),
                "verified": True,
                "verification_source": "Human review decision",
                "references": [d["edited_answer"] or d["answer"]],
                "contexts": [s["content"] for s in d["sources"] if s.get("cited")] or [s["content"] for s in d["sources"]],
                "origin": "human_reviewed",
            })
        with open(path, "w", encoding="utf-8") as f:
            json.dump(items, f, indent=2, ensure_ascii=False)
        return len(items)

    @staticmethod
    def _decode(row) -> Dict:
        d = dict(row)
        d["sources"] = json.loads(d.pop("sources_json"))
        d["reasons"] = json.loads(d.pop("reasons_json"))
        d["response_info"] = json.loads(d.get("response_info") or "{}")
        return d
