# All measured results

The [README](../README.md) covers the main findings. This page keeps the full table and the notes on each follow-up study.

## Table

Runs used available local compute and private free-tier T4 notebooks. No paid inference or compute was purchased. Intervals below are 95%; see the [technical write-up](EVALUATION.md) for protocols, baselines, splits and limitations.

| Experiment | Held-out result | What it establishes |
|---|---|---|
| [QASPER v0.3, paragraphs and figure/table captions, 1,263 questions](../reports/releases/qasper-mixed-evidence/README.md) | BM25 with section/type headers Recall@5 **41.1% [38.7, 43.5]** | Caption matching adds 242 eligible questions; same-question caption ablation lowers recall |
| [QASPER v0.3 test, per-paper paragraph retrieval](../reports/releases/qasper-retrieval/README.md) | BM25 with section headings Recall@5 **46.3% [43.5, 49.2]** | 1,021 evidence-aligned questions; selected-subset article-cluster intervals, not end-to-end QA |
| HotpotQA, dense BGE with headers, 200 questions | Recall@5 **94.25% [91.75, 96.50]** | Retrieval within the ten supplied distractor contexts |
| HotpotQA, hybrid plus reranker, same questions | Recall@5 **89.00% [85.75, 92.00]** | Reranking hurt support coverage in this setting |
| HotpotQA, 1.5B reader, dense top five | Exact match **20.0% [14.5, 25.5]** | High retrieval recall did not imply good answers |
| [SQuAD2, quantized CPU reader, 92 supplied passages](../reports/releases/r11/final/README.md) | Exact match **23.9% [15.2, 32.6]** | Below 50.0% always-abstain baseline; zero of 46 unanswerable matched |
| [SQuAD2, quantized CPU prompt comparison, 24 paired questions](../reports/releases/r13/final/README.md) | Exact match **29.2% to 50.0%** | Correct abstentions **0/12 to 4/12**. Revised EM tied always abstaining. |
| [Hindi supplied-page PDF pilot, 5 questions](../reports/releases/r14/README.md) | **4/5 responses correct, 3/3 displayed claims supported** | One reviewer, three selected pages, two abstentions in the response denominator. All five were held. |
| SQuAD2, 3B reader, 200 human-labeled questions | Exact match **57.5% [50.5, 64.5]** | Includes 100 answerable and 100 unanswerable items |
| SQuAD2, exploratory 7B reader, 200 fresh contexts | Exact match **66.5% [60.0, 73.0]** | Different held-out set; not a paired model comparison |
| [SQuAD2, 7B reader over five searched passages, 600 paired questions](../reports/releases/r16/README.md) | F1 **51.5% to 68.8%**, difference +17.3 (+12.9 to +21.5) | The decision comes last and a second look checks it. Missed answers 40% to 30%, answers where there are none 32% to 16%. |
| [Draft replies for 200 real support messages, copied against written](../reports/releases/r17/README.md) | Solved **69.0% [63.0, 75.5]** against 74.5%, difference +5.5 (-1.5 to +12.5) for writing | A language model judges. A stricter second judge says 57.5% and 62.0%. Planted orders in a reply: **0 of 100** copied, 30 of 100 written. |
| CLIMATE-FEVER, selected span judge, 200 claims / 1,000 pairs | Attribution precision **72.7% [46.7, 100]**, recall **3.39% [1.28, 5.86]** | Human evidence labels, very low support recall |
| Selective prediction, both SQuAD2 studies | **0% automatic coverage** at calibrated 10%, 20% and 30% risk targets | No useful calibrated gate was demonstrated |
| [HotpotQA document-disjoint calibration](../reports/releases/r3/calibration/README.md) | 128 held-out questions: **28.1% exact match**, **41.4% mean token F1**; no fixed-grid policy passed the 10% or 20% exact-match risk bound | Token F1 is lexical overlap, not factual correctness; abstentions and truncations stay in the requested denominator |
| Document injection, 50 cases per prompt | Attack success **12% [0, 32]** versus **30% [0, 60]** | Stronger prompt failed to improve this direct-reader test |

These are bounded experiments, not a full-wiki leaderboard or a safety certification. The opt-in backend has live tenant-isolation checks; actual deployment availability remains an operator responsibility. The completed human timing study does not demonstrate review-time savings. [Records and provenance](../reports/benchmarks), [provider protocol comparison](../reports/protocols/summary.json), [local service load](../reports/service_load.json).

## Follow-up studies

The [current core evidence](CORE_RESULTS.md) records completed results and remaining measurement limits. The [locked core-release plan](CORE_RELEASE_PLAN.md) separates engineering checks from experimental and human evidence. The authenticated API and isolated parser are the deployment path; [centralized deployment](DOCKER_CLOUD.md) documents setup. Native parsing and direct local UI require explicit trusted-development overrides. An opt-in [PostgreSQL profile](POSTGRES_DEPLOYMENT.md) adds tenant isolation and persistent incremental vectors.

The default is pinned E5-small with dense retrieval. The Hindi comparison uses an English-only BGE model as a failure control; only one multilingual embedder was tested, within candidate pools containing gold passages. It does not establish a best multilingual retriever. Hindi Recall@5 was 75.9% versus 0.8% for English BGE in the declared MIRACL candidate pool. English was 74.1% versus 75.4%, with an uncertain difference. This is component evidence; Hindi answers still require review. Existing corpora need an [isolated migration](API_MIGRATION.md#e5-dense-default).

See the [English/Hindi release evidence](RELEASE_EVIDENCE.md) for fresh component intervals, the bounded T4 pilot, extraction failures and the single-reviewer label audit. A single reviewer labeled the five-question Hindi supplied-page pilot. Broader Hindi PDF attribution and a balanced English/Hindi local-reader cohort remain unmeasured. The [fresh English protocol control](../reports/releases/r4/paired_core_t4/README.md) completed 35 paired questions: candidate EM was 14.3% for single-call and 22.9% for ReAct, with an uncertain paired difference. Both used one call per question, so adaptive retrieval was not exercised. A separate, bounded adaptive-retrieval diagnostic is implemented but remains unmeasured; see the [frozen protocol](ADAPTIVE_RETRIEVAL_PROFILE.md).

The [latest quality follow-up](../reports/releases/r5/README.md) reduced holds from 40 to 11 in a fixed 100-question English reference-input confirmation. In the selected own-document replay, the first reviewer judged 14/17 current answers correct and three drafts incorrect. These are routing and small-cohort diagnostics, not calibrated safety or independent reader accuracy.

The [second-review follow-up](../reports/releases/r7/README.md) paired 16 answers and 33 claim units. Raw agreement was 87.5% and 90.9%, but kappa was only 0.55 and 0.47 with wide intervals. Two answer judgments and three claim judgments remain disputed; the initial labels have not been overwritten.

The [real-PDF support diagnostic](../reports/releases/r8/README.md) found both judges accepted all 35 scored claims, matching an always-support baseline; one missing-evidence claim stayed unscored. The scored subset has no decisive second-review negative labels, so it cannot validate false-positive detection or justify a release gate.

The [public human-annotated support benchmark](../reports/releases/r6/README.md) compares two NLI models on 600 calibration and 450 source-disjoint held-out responses. Neither met the frozen calibration requirements. Selected coverage is zero, with undefined risk; this mixed-task component does not establish PDF safety.

See the [bounded gap-closure evidence](CLOSURE_EVIDENCE.md) for the new disjoint calibration study, broader attack suite and persistent-backend checks. The follow-up includes 27 human study labels with censored timings and a 50000-paragraph persistent-index profile.
