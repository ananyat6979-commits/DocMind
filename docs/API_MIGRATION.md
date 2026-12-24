# API migration from v1 to v2

## Ingestion

`POST /ingest` now accepts only paths below `DOCMIND_HOME/data`. Use
`POST /upload` for multipart document uploads. Ingestion returns `file_ids`,
`chunks_added`, and `cached` instead of only a chunk count.

### PDF extraction failures

Single-file ingestion distinguishes a PDF with no extractable text from a PDF
whose extracted text failed quality checks. Synchronous routes return 422 with
guidance. Background jobs expose code UnusablePdfTextError and the corresponding
action in error_detail. Both cases require a new usable source export or OCR
outside DocMind before retrying, depending on the failure.

## Querying

`POST /query` accepts an optional `file_ids` list to scope retrieval. Its
response now includes a response ID, abstention status, review status, review
reasons, citation validity, cited-source flags, and LLM call count. Omit
the field or pass null to search the authenticated corpus. An explicit
list must contain at least one document ID. An empty list returns 422.

## Review and feedback

`POST /feedback` records useful or not useful feedback. `GET /review/pending`
and `POST /review/{response_id}` expose the review queue. Configure
`DOCMIND_API_KEY` and `DOCMIND_REVIEWER_PIN` before exposing these endpoints.

## Compatibility

Clients written for v1 must update their response parsing and use `/upload`
when they previously sent arbitrary server paths to `/ingest`.

## Authentication and pending answers

Missing API configuration now returns 503, and an invalid `X-API-Key` returns 401. Review access additionally requires `X-Reviewer-Pin`. Pending answers are withheld by default; clients must inspect review status rather than treating an empty pending response as an approved answer. Source entries include `file_id` and disambiguated labels when filenames collide.

## Background ingestion and operations

Use `POST /uploads/jobs` for a multipart upload or `POST /ingest/jobs` for an allowed server path. Both return 202 and a job ID. Poll `GET /ingest/jobs/{job_id}`; queued jobs can be cancelled with DELETE. Existing synchronous routes remain available. `/health` reports liveness only. `/ready` and `/metrics` require the API key. Request IDs are returned and correlated with structured logs.

## Corpus migration

Embedding signatures now include model revision. Existing corpora without compatible lineage must be rebuilt into an isolated directory, then switched over deliberately. Changing chunker configuration does not silently reuse cached chunks. Back up authorized data before migration.


## E5 dense default

The measured English/Hindi component release defaults to pinned multilingual E5-small with dense retrieval. Existing BGE vectors, even with 384 dimensions, are a different representation. The identity records inference-library versions for provenance. Version-only changes now warn and require fresh baselines rather than causing a read outage. Representation changes still make `/ready` and `/query` return 503; the original documents remain listed.

Keep the old store and authorized uploads for rollback. Create an isolated `DOCMIND_HOME` for the new corpus and re-ingest retained source files through the authenticated ingestion path. For Compose, stop the old stack while retaining its volumes, then start a separately named project such as `docker compose -p docmind-e5 up --build`. Re-upload authorized source files to its new API library. Historical responses and review labels remain associated with their original inputs.

`DOCMIND_RETRIEVAL_MODE=hybrid_rerank` explicitly enables the legacy-style search path. `DOCMIND_USE_RERANKER` controls whether that optional scorer is available; dense requests do not invoke it. Clear old `DOCMIND_MIN_RERANK_SCORE` values when switching modes. They cannot be applied to cosine scores. A configured reranker review threshold without reranker scores routes to review. Any new threshold requires a fresh calibration study; these component results do not validate a risk bound.


## Extraction quality policy v2

The policy now flags repeated long digit artifacts, while retaining ordinary numeric fragments and distinct identifier tables. Re-ingest retained uploads into a fresh isolated store to apply the new quarantine decisions. Existing production responses retrieved from stale or missing extraction-policy lineage require review. Re-uploading the same bytes does not silently reuse an old preprocessing cache; an explicit rebuild or isolated ingestion is required.

The new parser equivalence manifest is `reports/releases/r2/parser_equivalence_quality_v2.json`. Historical manifests and neural results remain unchanged. Quality metadata changed, so historical downstream artifacts are not automatically evidence for this policy.


## Answer-language review gate

Fresh query routing checks the generated answer as well as the question and evidence. Citation metadata is removed before language detection. A non-English or uncertain linguistic answer receives `answer_language_unvalidated`; numbers-only values are language-neutral but still pass the existing citation and attribution checks. Short linguistic answers can therefore require review. This change does not establish language-detector accuracy, real-PDF withholding rates or Hindi claim support. Stored responses retain their recorded status. Re-query or re-review old automatic responses when applying the new policy; existing human approvals are not revoked automatically by a detector update.


## Current quoted-draft policy

The current release policy is `cited-draft-v5`. Since v5 a quote needs at least eight characters without spaces, or the answer is held. `GET /documents` no longer returns `source`, the path on the server. NLI is an optional diagnostic, off by default, and cannot grant or deny draft release. In draft mode, eligible answers are shown as unverified drafts with their located evidence; strict mode is an administrator opt-in requiring human approval. Hard holds cover invalid citations or quotes, quarantined or partial cited pages, unvalidated languages, incomplete-document absence or completeness claims, and fallback, format or deadline failures. Complete-document abstentions are visible with a warning that retrieval may have missed information; incomplete-document abstentions remain held. Stored responses retain their original policy version and decision.

## Quoted draft policy

The initial rollout introduced `release_policy_version=cited-draft-v1`, `release_state`, `warnings`, `evidence` and `document_context`. Eligible answers have review status `draft`, never `auto_approved`; this is not human gold. Existing stored records keep their policy and decisions. A reviewer may approve, edit or reject a draft explicitly. Edited answers expose neither stale quote matches nor old attribution. Approved/edited records alone are eligible for reviewed-label export.

The default reader replaces the serialized interactive loop. It asks the model once for an answer and, if there is one, once more whether it fits the question. So `llm_calls` is 2 for an answer and 1 for "not found" at once, and a hosted model sees two requests per answer. If the second one fails, the question fails as it would at the first. `DOCMIND_ANSWER_STRATEGY=react` selects the bounded frozen-evidence control. `DOCMIND_RELEASE_MODE=strict` holds all fresh answers for human approval. A hard hold hides both text and quotes, regardless of the legacy visibility setting. Quota, availability and deadline failures return 429, 503 and 504 respectively. Hosted calls use explicit async I/O and disabled SDK retries; native retrieval and optional diagnostics use bounded workers.

Recursive chunking applies to a new empty corpus. Existing corpus ingestion inherits its recorded recipe unless explicitly supplied. Cached documents retain chunk IDs and old full metadata remains readable. An explicit rebuild/re-chunk creates new chunk identities and invalidates dependent answers; this is not re-embedding. There is no automatic atomic re-embedding command. Preserve the original store, reviews and uploads, and build a separate corpus using the recovery procedure above.

Extraction quality v3 permits only recognized line-leading Word bullet glyphs followed by text. Other private-use corruption remains quarantined. Cached v2 extraction remains readable with its original metadata; reprocessing is explicit. Historical neural measurements do not validate changed extraction.

The fresh v3 parser equivalence manifest is `reports/releases/r4/parser_equivalence_quality_v3.json`. It compares current extraction only and does not retroactively validate historical downstream outputs.

## Language policy v5

New ingestion records `language-v5`. Document-level selection considers readable, nonquarantined prose. It can corroborate pooled English when individual units are short or uncertain, but requires at least 40 readable letters, three English marker words, an English detector score of at least 0.9 and a margin of at least 0.4. A confidently recognized foreign-language unit blocks the all-unknown fallback. These thresholds are conservative routing heuristics, not validated language accuracy or a claim of Hindi answer capability.

Cached documents carrying `language-v1` through `language-v4` metadata remain readable with their saved metadata and chunk identities on ordinary cache hits. Rebuild a document explicitly to apply v5, using the existing `ingest(path, store=store, rebuild_index=True)` path or an isolated corpus. Rebuilding creates new chunk IDs and can invalidate responses that refer to the old chunks. Keep the original store and historical decisions intact. Do not describe the rebuild as identity-preserving re-embedding, and do not relabel historical measurements as v5 results.

## Language sampler v4

At the v4 release, new ingestion recorded `language-v4`. This repairs corrupted Hindi danda/double-danda sentence delimiters in the language hint sampler and prevents typographic apostrophes from accidentally splitting sampled text. It changes language-hint sampling, not extracted source text or evidence offsets. Hindi answers still require review; this repair is not Hindi answer-quality validation.

Cached v3 documents remain readable with their recorded metadata and chunk identities. A repeated upload keeps that cache unchanged. To refresh its language metadata, deliberately reprocess retained authorized source files using the existing rebuild path or an isolated corpus. The Python pipeline argument is `ingest(path, store=store, rebuild_index=True)`. An explicit rebuild creates new chunk IDs; old responses referencing removed chunks remain subject to the existing deleted-evidence protections. Do not describe this reprocessing as an identity-preserving re-embedding.

Historical neural measurements retain their original preprocessing versions. Do not silently relabel them as measurements of the new sampler. The frozen second-review packet continues to show its exact original question, answer and evidence inputs.


## Optional support-diagnostic units

The quote-first reader's optional NLI diagnostic now distinguishes `n_claims`, `n_scored_claims` and `n_evidence_pairs`. One claim may cite multiple evidence entries, so their counts can differ. `score_unit` is `located_evidence_pair`; `scores` and `evidence_pair_supported_fraction` use that denominator. `supported_fraction` remains an equal compatibility alias for existing consumers. This is not a claim-support probability or human-verification status. Historical saved diagnostics retain their recorded fields. NLI remains off by default and does not change release decisions.
