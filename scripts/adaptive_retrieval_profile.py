"""Bounded local comparison of single-call and adaptive retrieval."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from docmind.evaluation.paired import balanced_pool, digest, score
from paired_core_profile import prepare as prepare_pool


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=True), encoding="utf-8")
    temporary.replace(path)


def freeze_adaptive_design(pool, pilot_pair_seconds, remaining_seconds, maximum=40):
    """Freeze a balanced cohort after ten outcome-blind paired timing observations."""
    if len(pilot_pair_seconds) != 10 or any(
        not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0 for value in pilot_pair_seconds
    ):
        raise ValueError("Ten positive paired timing observations are required")
    if len({row["id"] for row in pool}) != len(pool):
        raise ValueError("Duplicate question identities")
    pair_bound = max(pilot_pair_seconds) * 1.25
    usable = max(0.0, remaining_seconds - 120.0) * 0.8
    count = min(maximum, len(pool), int(usable / pair_bound)) // 5 * 5
    cohort = balanced_pool(pool, set(), count)
    rows = [
        {
            "id": row["id"],
            "type": row["type"],
            "order": ["single", "adaptive"] if index % 2 == 0 else ["adaptive", "single"],
        }
        for index, row in enumerate(cohort)
    ]
    mix = {kind: sum(row["type"] == kind for row in rows) for kind in ("bridge", "comparison")}
    if rows and mix != {"bridge": len(rows) * 3 // 5, "comparison": len(rows) * 2 // 5}:
        raise ValueError("Frozen cohort does not meet the 60/40 question mix")
    return {
        "version": "adaptive-retrieval-v1",
        "seed": 7,
        "rows": rows,
        "cohort_sha256": digest(rows),
        "question_mix": mix,
        "pilot_pairs": 10,
        "pilot_worst_pair_seconds": max(pilot_pair_seconds),
        "timing_margin": 1.25,
        "reserve_fraction": 0.2,
        "finalization_reserve_seconds": 120,
        "selection_uses_outcomes": False,
        "max_calls": 4,
        "same_initial_evidence_required": True,
        "scope": "English HotpotQA supplied distractors, adaptive dense retrieval versus one-call dense baseline",
    }


class CandidateRetriever:
    """Dense search over one question's supplied HotpotQA article candidates."""

    def __init__(self, vectors, results, initial_order, initial_query_vector, query_encoder, top_k=5):
        self.vectors = vectors
        self.results = results
        self.initial_order = list(initial_order)
        self.initial_query_vector = initial_query_vector
        self.query_encoder = query_encoder
        self.top_k = min(top_k, len(results))
        self.search_calls = 0
        self.queries = []
        self.retrieved_ids = []
        self.query_seconds = 0.0

    def _results(self, indices, scores):
        from docmind.models import SearchResult

        return [
            SearchResult(self.results[index].chunk, float(scores[index]), "dense")
            for index in indices[: self.top_k]
        ]

    def initial_results(self):
        scores = self.vectors @ self.initial_query_vector
        return self._results(self.initial_order, scores)

    def search(self, question, file_ids=None):
        import numpy as np

        started = time.monotonic()
        if self.search_calls == 0:
            query = question
            scores = self.vectors @ self.initial_query_vector
            indices = self.initial_order
        else:
            query = question
            vector = self.query_encoder.encode(
                ["query: " + query], normalize_embeddings=True
            )[0]
            scores = self.vectors @ vector
            indices = np.argsort(-scores, kind="stable")[: self.top_k].tolist()
        found = self._results(indices, scores)
        self.search_calls += 1
        self.query_seconds += time.monotonic() - started
        self.queries.append(query)
        self.retrieved_ids.append([result.chunk.chunk_id for result in found])
        return found


def summarize(design, records):
    import numpy as np

    requested = design["rows"]
    allowed = {(row["id"], arm) for row in requested for arm in ("single", "adaptive")}
    lookup = {}
    for record in records:
        key = (record["id"], record["arm"])
        if key in lookup or key not in allowed:
            raise ValueError("Duplicate attempt or record outside frozen design")
        lookup[key] = record
    arms = {}
    vectors = {}
    for arm in ("single", "adaptive"):
        rows = [
            lookup.get(
                (question["id"], arm),
                {"status": "unserved", "exact_match": 0, "token_f1": 0.0, "calls": 0},
            )
            for question in requested
        ]
        completed = [row for row in rows if row["status"] == "completed"]
        correct = sum(int(row.get("exact_match", 0)) for row in rows)
        vectors[arm] = np.asarray([int(row.get("exact_match", 0)) for row in rows], dtype=float)
        measured = [row for row in rows if row["status"] != "unserved"]
        known_tokens = [row.get("tokens") for row in measured]
        tokens = sum(known_tokens) if known_tokens and all(x is not None for x in known_tokens) else None
        elapsed = sum(row.get("elapsed_seconds", 0.0) for row in measured)
        calls = sum(row.get("calls", 0) for row in rows)
        arms[arm] = {
            "requested": len(rows),
            "completed": len(completed),
            "correct": correct,
            "requested_exact_match": correct / len(rows) if rows else None,
            "completed_exact_match": (
                sum(int(row.get("exact_match", 0)) for row in completed) / len(completed)
                if completed
                else None
            ),
            "requested_token_f1": (
                sum(float(row.get("token_f1", 0.0)) for row in rows) / len(rows)
                if rows
                else None
            ),
            "statuses": {
                status: sum(row["status"] == status for row in rows)
                for status in sorted({row["status"] for row in rows})
            },
            "format_failures": sum(row["status"] == "format_failure" for row in rows),
            "truncations": sum(bool(row.get("truncated")) for row in rows),
            "calls": calls,
            "mean_calls_per_requested": calls / len(rows) if rows else None,
            "followup_searches": sum(row.get("followup_searches", 0) for row in rows),
            "questions_with_new_evidence": sum(
                row.get("new_unique_chunks", 0) > 0 for row in rows
            ),
            "tokens_on_measured_attempts": tokens,
            "tokens_per_correct": tokens / correct if tokens is not None and correct else None,
            "elapsed_seconds_on_measured_attempts": elapsed,
            "seconds_per_correct": elapsed / correct if correct else None,
        }
    differences = vectors["adaptive"] - vectors["single"]
    interval = None
    if len(differences):
        rng = np.random.default_rng(7)
        samples = rng.choice(
            differences, size=(4000, len(differences)), replace=True
        ).mean(axis=1)
        interval = [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]
    initial_hashes = {}
    for row in records:
        initial_hashes.setdefault(row["id"], set()).add(row["initial_evidence_sha256"])
    if any(len(values) != 1 for values in initial_hashes.values()):
        raise ValueError("Paired arms did not receive identical initial evidence")
    recorded_pairs = [
        [lookup[(row["id"], arm)] for arm in ("single", "adaptive")]
        for row in requested
        if all((row["id"], arm) in lookup for arm in ("single", "adaptive"))
    ]
    completed_pairs = [
        (single, adaptive)
        for single, adaptive in recorded_pairs
        if single["status"] == adaptive["status"] == "completed"
    ]
    return {
        "status": (
            "measured" if completed_pairs else
            "unmeasured; no completed pairs" if requested else
            "unmeasured; timing pilot left no evaluation budget"
        ),
        "scope": design["scope"],
        "cohort_sha256": design["cohort_sha256"],
        "question_mix": design["question_mix"],
        "requested_questions": len(requested),
        "recorded_pairs": len(recorded_pairs),
        "completed_pairs": len(completed_pairs),
        "paired_completed_exact_match_difference_adaptive_minus_single": (
            sum(adaptive["exact_match"] - single["exact_match"]
                for single, adaptive in completed_pairs) / len(completed_pairs)
            if completed_pairs else None
        ),
        "arms": arms,
        "paired_requested_exact_match_difference_adaptive_minus_single": (
            float(differences.mean()) if len(differences) else None
        ),
        "paired_bootstrap_95_interval": interval,
        "interval_method": "4000 seeded question-pair bootstrap resamples; nominal, not a promotion rule",
        "initial_evidence_identical_for_recorded_pairs": True,
        "retrieval_scope": "The ten supplied distractor articles only. This is not full-wiki retrieval.",
    }


def finalize(out):
    if not (out / "design.json").exists():
        write(out / "summary.json", {"status": "unmeasured; timing pilot did not freeze a cohort"})
        return
    design = json.loads((out / "design.json").read_text(encoding="utf-8"))
    records_path = out / "private" / "records.json"
    records = json.loads(records_path.read_text(encoding="utf-8")) if records_path.exists() else []
    result = summarize(design, records)
    write(out / "summary.json", result)
    private_keys = {"question", "reference", "answer", "short_answer", "evidence", "retrieval_trace"}
    write(out / "numeric_records.json", [{k: v for k, v in row.items() if k not in private_keys} for row in records])


def record_failed_run(out, started, verified_free_gpu_seconds, error):
    elapsed = time.time() - started
    if not (out / "compute_usage.json").exists():
        write(
            out / "compute_usage.json",
            {
                "elapsed_wall_seconds_including_setup": elapsed,
                "charged_gpu_seconds_two_devices": int(elapsed * 2 + 0.999),
                "verified_free_gpu_seconds_ceiling": verified_free_gpu_seconds,
                "paid_compute": False,
                "session_ceiling_seconds": min(4800, verified_free_gpu_seconds // 2),
                "status": "incomplete",
            },
        )
    write(
        out / "run_failure.json",
        {
            "status": "incomplete",
            "error_type": type(error).__name__,
            "elapsed_wall_seconds": elapsed,
        },
    )
    finalize(out)


def prepare(source, out):
    manifest = prepare_pool(source, out)
    manifest.update(
        study_kind="adaptive_retrieval_diagnostic",
        adaptive_runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        adaptive_question_cap=40,
    )
    write(out / "input_manifest.json", manifest)
    return manifest


def run(out, verified_free_gpu_seconds):
    if not 1 <= verified_free_gpu_seconds <= 3000:
        raise ValueError("Verified remaining project compute must be between 1 and 3000 GPU-seconds")
    profile_started = time.time()
    wall_cap = min(4800, verified_free_gpu_seconds // 2)
    deadline = min(
        float(os.getenv("DOCMIND_EVAL_DEADLINE_UNIX", profile_started + wall_cap)),
        profile_started + wall_cap,
    )
    session_ceiling = deadline - profile_started
    if deadline - profile_started < 180:
        raise ValueError("Insufficient verified free compute for setup and the timing pilot")
    os.environ.pop("GROQ_API_KEY", None)
    os.environ.update(
        DOCMIND_TEST_MODE="0",
        DOCMIND_SECRETS_FILE=str(out / "absent.env"),
        DOCMIND_HOME=str(out / "runtime"),
        DOCMIND_ATTRIBUTION="0",
        TOKENIZERS_PARALLELISM="false",
    )
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    from docmind.agent.reader import CitedReader, CitedReActReader
    from docmind.llm.local_reader import LocalReader
    from docmind.models import Chunk, SearchResult

    torch.manual_seed(7)
    np.random.seed(7)
    torch.set_num_threads(2)
    manifest = json.loads((out / "input_manifest.json").read_text(encoding="utf-8"))
    pool = json.loads((out / "private" / "pool.json").read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in pool}
    embedder = SentenceTransformer(
        "intfloat/multilingual-e5-small",
        revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
        device="cuda:0",
    )
    reader = LocalReader(max_input_tokens=8192, max_new_tokens=512)
    actual_dtype = str(next(reader.model.parameters()).dtype)
    reader_info = {
        **reader.identity,
        "actual_dtype": actual_dtype,
        "gpu": torch.cuda.get_device_name(0),
        "allocated_device_count": torch.cuda.device_count(),
        "cuda": torch.version.cuda,
        "embedding_device": "cuda:0",
    }
    write(out / "reader_identity.json", reader_info)
    if actual_dtype != "torch.float16" or reader_info["attention"] != "sdpa":
        raise ValueError("The pinned FP16 SDPA profile did not initialize as specified")

    shared_preparation_seconds = 0.0

    def prepare_question(item):
        nonlocal shared_preparation_seconds
        started = time.monotonic()
        groups = {}
        for title, text in zip(item["titles"], item["texts"]):
            groups.setdefault(title, [])
            if text not in groups[title]:
                groups[title].append(text)
        texts = ["\n".join([title, *groups[title]]) for title in groups]
        vectors = embedder.encode(["passage: " + text for text in texts], normalize_embeddings=True)
        query_vector = embedder.encode(
            ["query: " + item["question"]], normalize_embeddings=True
        )[0]
        order = np.argsort(-(vectors @ query_vector), kind="stable")[:5].tolist()
        results = []
        for index, text in enumerate(texts):
            content = reader.tokenizer.decode(
                reader.tokenizer.encode(text, add_special_tokens=False)[:384]
            )
            identity = hashlib.sha256(
                (item["id"] + ":" + str(index) + ":" + content).encode("utf-8")
            ).hexdigest()
            chunk = Chunk(
                content,
                identity,
                "hotpot-public",
                index,
                chunk_id=identity,
                file_id=identity,
                metadata={
                    "filename": "HotpotQA supplied article " + str(index),
                    "language_info": {"language": "en"},
                    "document_language_info": {"language": "en"},
                },
            )
            results.append(SearchResult(chunk, 0.0, "dense"))
        shared_preparation_seconds += time.monotonic() - started
        return vectors, results, order, query_vector

    def one(item, arm, prepared, pilot=False):
        start = time.monotonic()
        call_start = len(reader.call_records)
        retriever = CandidateRetriever(*prepared, embedder)
        initial = retriever.initial_results()
        initial_hash = digest([(r.chunk.chunk_id, r.chunk.content) for r in initial])
        record = {
            "id": item["id"],
            "type": item["type"],
            "arm": arm,
            "status": "error",
            "exact_match": 0,
            "token_f1": 0.0,
            "initial_evidence_sha256": initial_hash,
            "output_token_cap": reader.max_new_tokens,
        }
        remaining = deadline - time.time() - 20
        if remaining <= 0:
            record.update(status="unserved", elapsed_seconds=time.monotonic() - start, calls=0)
            return record
        try:
            retriever.search_calls = 0
            retriever.queries.clear()
            retriever.retrieved_ids.clear()
            engine = (
                CitedReader(retriever, reader, deadline_seconds=min(180, remaining))
                if arm == "single"
                else CitedReActReader(
                    retriever, reader, deadline_seconds=min(180, remaining), adaptive=True, max_calls=4
                )
            )
            engine.output_tokens = reader.max_new_tokens
            response = engine.run(item["question"])
            quote_report = response.citation_report.get("quote_validation", {})
            format_failure = (
                response.finish_reason == "format_failure"
                or not quote_report.get("short_answer_explicit", False)
                or not quote_report.get("short_answer_valid", False)
            )
            record.update(
                status="format_failure" if format_failure else "completed",
                format_failure=format_failure,
                answer=response.answer,
                short_answer=response.short_answer,
                evidence=response.evidence,
                abstained=response.abstained,
                release_state=response.release_state,
                finish_reason=response.finish_reason,
                hold_reasons=response.hold_reasons,
                retrieval_trace=[
                    {"query": q, "chunk_ids": ids}
                    for q, ids in zip(retriever.queries, retriever.retrieved_ids)
                ],
                followup_searches=max(0, retriever.search_calls - 1),
                new_unique_chunks=max(
                    0,
                    len({cid for ids in retriever.retrieved_ids for cid in ids})
                    - len(initial),
                ),
            )
            if not pilot and not format_failure:
                record.update(score("" if response.abstained else response.short_answer or "", item["reference"]))
            else:
                record.update(exact_match=0, token_f1=0.0)
        except Exception as exc:
            record["error"] = type(exc).__name__
        finally:
            calls = reader.call_records[call_start:]
            known = all(c.get("input_tokens") is not None and c.get("output_tokens") is not None for c in calls)
            record.update(
                call_records=calls,
                calls=len(calls),
                tokens=sum(c["input_tokens"] + c["output_tokens"] for c in calls) if known else None,
                truncated=any(c.get("max_length_reached") for c in calls),
                numerical_failure=any(c.get("numerical_failure") for c in calls),
                retrieval_seconds=retriever.query_seconds,
                elapsed_seconds=time.monotonic() - start,
            )
        return record

    def timing_pilot(identifiers, records, stage):
        timings = []
        for index, identifier in enumerate(identifiers):
            started = time.monotonic()
            if time.time() >= deadline - 20:
                raise TimeoutError("The timing pilot reached its compute deadline")
            item = by_id[identifier]
            prepared = prepare_question(item)
            arms = ("single", "adaptive") if index % 2 == 0 else ("adaptive", "single")
            for arm in arms:
                records.append(one(item, arm, prepared, pilot=True))
            write(out / "private" / "pilot_records.json", records)
            pair = records[-2:]
            if any(row["status"] in ("error", "unserved") or row["numerical_failure"] for row in pair):
                raise RuntimeError("Timing pilot failed; no evaluation cohort was frozen")
            timings.append(time.monotonic() - started)
        write(out / "pilot_design.json", {"stage": stage, "question_ids": identifiers, "pair_seconds": timings})
        return timings

    pilot_records = []
    timing_ids = manifest["pilot_ids"]
    timings = timing_pilot(timing_ids, pilot_records, "512-token pilot")
    if any(record["truncated"] for record in pilot_records):
        reader.max_new_tokens = 1024
        timings = timing_pilot(manifest["reserve_pilot_ids"], pilot_records, "fresh 1024-token pilot")
    design = freeze_adaptive_design(
        [by_id[i] for i in manifest["evaluation_pool_ids"]],
        timings,
        deadline - time.time(),
    )
    design["output_token_cap"] = reader.max_new_tokens
    design["requested_wall_cap_seconds"] = wall_cap
    design["charged_device_count"] = 2
    write(out / "design.json", design)
    records = []
    write(out / "private" / "records.json", records)
    for question in design["rows"]:
        if time.time() >= deadline - 20:
            break
        item = by_id[question["id"]]
        prepared = prepare_question(item)
        for arm in question["order"]:
            record = one(item, arm, prepared)
            records.append(record)
            write(out / "private" / "records.json", records)
            finalize(out)
            if time.time() >= deadline - 20:
                break
        if time.time() >= deadline - 20:
            break
    elapsed = time.time() - profile_started
    write(
        out / "compute_usage.json",
        {
            "elapsed_wall_seconds_including_setup": elapsed,
            "charged_gpu_seconds_two_devices": int(elapsed * 2 + 0.999),
            "verified_free_gpu_seconds_ceiling": verified_free_gpu_seconds,
            "paid_compute": False,
            "allocated_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "session_ceiling_seconds": session_ceiling,
            "shared_question_preparation_seconds": shared_preparation_seconds,
        },
    )
    write(out / "memory.json", {"peak_allocated_device0_bytes": torch.cuda.max_memory_allocated(0)})
    finalize(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--verified-free-gpu-seconds", type=int)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        finalize(out)
    else:
        if (out / "input_manifest.json").exists():
            parser.error("Use a fresh immutable experiment directory")
        if args.source is None:
            parser.error("--source is required")
        prepare(args.source, out)
        if not args.prepare_only:
            if args.verified_free_gpu_seconds is None:
                parser.error("A verified free-compute budget is required for inference")
            started = time.time()
            try:
                run(out, args.verified_free_gpu_seconds)
            except Exception as exc:
                record_failed_run(
                    out, started, args.verified_free_gpu_seconds, exc
                )
                raise
