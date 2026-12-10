"""Score explicit reader decisions without rewarding failed or blank outputs."""

from collections import Counter
from functools import lru_cache
import hashlib
import random
import re
import string

import numpy as np

from scripts.analyze_independent_review import percentile


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def pair_scores(prediction, reference):
    left, right = normalize(prediction), normalize(reference)
    exact = float(left == right)
    a, b = left.split(), right.split()
    if not a or not b:
        return exact, float(a == b)
    overlap = sum((Counter(a) & Counter(b)).values())
    return exact, 2 * overlap / (len(a) + len(b))


def score(row, example):
    if row["status"] != "completed":
        return {"exact_match": 0.0, "token_f1": 0.0, "category": row["status"]}
    if row.get("finish_reason") == "format_failure":
        return {"exact_match": 0.0, "token_f1": 0.0, "category": "format_failure"}
    if row.get("abstained") is True:
        value = float(not example["answerable"])
        return {
            "exact_match": value,
            "token_f1": value,
            "category": "false_abstention"
            if example["answerable"]
            else "correct_abstention",
        }
    short = row.get("short_answer")
    if not isinstance(short, str) or not short.strip():
        return {"exact_match": 0.0, "token_f1": 0.0, "category": "invalid_metric_field"}
    if not example["answerable"]:
        return {
            "exact_match": 0.0,
            "token_f1": 0.0,
            "category": "answered_unanswerable",
        }
    references = [answer["text"] for answer in example["answers"]]
    if not references:
        raise ValueError("Answerable public reference has no answer span")
    values = [pair_scores(short, reference) for reference in references]
    return {
        "exact_match": max(v[0] for v in values),
        "token_f1": max(v[1] for v in values),
        "category": "short_answer_scored",
    }


def interval(values):
    if not values:
        return {"n": 0, "mean": None, "ci95": None}
    rng = random.Random(19)
    means = [
        sum(values[rng.randrange(len(values))] for _ in values) / len(values)
        for _ in range(2000)
    ]
    return {
        "n": len(values),
        "mean": sum(values) / len(values),
        "ci95": [percentile(means, 0.025), percentile(means, 0.975)],
    }


_ARTICLE_RESAMPLES = 2000


@lru_cache(maxsize=4)
def _article_draws(cluster_count):
    rng = random.Random(19)
    draw_count = _ARTICLE_RESAMPLES * cluster_count
    draws = np.fromiter(
        (rng.randrange(cluster_count) for _ in range(draw_count)),
        dtype=np.intp,
        count=draw_count,
    ).reshape(_ARTICLE_RESAMPLES, cluster_count)
    draws.setflags(write=False)
    return draws


def article_interval(rows, values):
    groups = {}
    for row, value in zip(rows, values):
        if row.get("article_sha256") is None:
            return {"ci95": None, "status": "Article identity unavailable"}
        groups.setdefault(row["article_sha256"], []).append(value)
    if len(groups) < 10:
        return {
            "ci95": None,
            "article_clusters": len(groups),
            "status": "Fewer than ten articles; no cluster interval",
        }
    clusters = list(groups.values())
    cluster_count = len(clusters)
    totals = np.array([sum(cluster) for cluster in clusters], dtype=float)
    counts = np.array([len(cluster) for cluster in clusters])
    if cluster_count <= 1024:
        draws = _article_draws(cluster_count)
        means = (totals[draws].sum(axis=1) / counts[draws].sum(axis=1)).tolist()
    else:
        rng = random.Random(19)
        means = []
        for _ in range(_ARTICLE_RESAMPLES):
            draws = [rng.randrange(cluster_count) for _ in clusters]
            means.append(float(totals[draws].sum() / counts[draws].sum()))
    return {
        "ci95": [percentile(means, 0.025), percentile(means, 0.975)],
        "article_clusters": len(groups),
        "requested_questions": len(rows),
        "status": "Nominal article-cluster sensitivity, selected sample only",
    }


def summarize(examples, records):
    lookup = {row["id"]: row for row in records}
    expected = {row["id"] for row in examples}
    if (
        len(lookup) != len(records)
        or len(expected) != len(examples)
        or not set(lookup) <= expected
    ):
        raise ValueError("Repeated or unexpected experiment records")
    numeric = []
    for example in examples:
        row = lookup.get(example["id"], {"id": example["id"], "status": "unserved"})
        if (
            row["id"] in lookup
            and row.get("context_sha256") != example["context_sha256"]
        ):
            raise ValueError("Changed paragraph cannot reuse a public reference")
        numeric.append(
            {
                "id": example["id"],
                "context_sha256": example["context_sha256"],
                "answerable": example["answerable"],
                "article_sha256": hashlib.sha256(example["title"].encode()).hexdigest()
                if "title" in example
                else None,
                "status": row["status"],
                "release_state": row.get("release_state"),
                **score(row, example),
            }
        )
    output = {
        "requested_questions": len(examples),
        "numeric_records": numeric,
        "scope": "Selected public-reference supplied-paragraph CPU profile; short-answer metrics are not human full-answer correctness",
        "categories": dict(Counter(r["category"] for r in numeric)),
        "requested_cohort": {},
        "completed_only": {},
        "strata": {},
        "always_abstain_baseline": interval(
            [float(not e["answerable"]) for e in examples]
        ),
        "population_release_risk": None,
        "completed_release_states": dict(
            Counter(
                r.get("release_state", "unknown")
                for r in records
                if r["status"] == "completed"
            )
        ),
    }
    for metric in ("exact_match", "token_f1"):
        output["requested_cohort"][metric] = interval([r[metric] for r in numeric])
        output["completed_only"][metric] = interval(
            [r[metric] for r in numeric if r["status"] == "completed"]
        )
    for answerable in (True, False):
        group = [r for r in numeric if r["answerable"] == answerable]
        output["strata"]["answerable" if answerable else "unanswerable"] = {
            metric: interval([r[metric] for r in group])
            for metric in ("exact_match", "token_f1")
        }
    output["article_cluster_sensitivity"] = {
        metric: article_interval(numeric, [r[metric] for r in numeric])
        for metric in ("exact_match", "token_f1")
    }
    differences = [r["exact_match"] - float(not r["answerable"]) for r in numeric]
    output["paired_difference_from_always_abstain"] = {
        "direction": "Reader candidate EM minus always abstain",
        "question_bootstrap": interval(differences),
        "article_cluster_sensitivity": article_interval(numeric, differences),
    }
    return output
