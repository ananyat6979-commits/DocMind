# Adaptive retrieval diagnostic

## Status

The first free T4 attempt stopped during dependency imports before any reader calls. The isolated recovery later timed out during its pre-inference dependency and device check. Both attempts produced zero reader calls. The verified archive recovery reached generation. Its 512-token timing pilot timed out on the final adaptive attempt, leaving the paired single-call attempt unserved and the held-out cohort unfrozen. The project's 21,600 GPU-second allowance is exhausted. The comparison remains unmeasured. See the [attempt record](../reports/releases/adaptive-retrieval/README.md). The frozen-evidence result in the core report used one call in each arm, so it cannot support a conclusion about adaptive retrieval.

## Question and scope

This diagnostic compares a single-call reader with a bounded multi-step reader that can run additional dense searches over the supplied HotpotQA article passages. Both arms start from the same five retrieved passages for each question. The adaptive arm cannot search outside that question's supplied articles.

This is a cost and quality diagnostic on a small public-reference sample. It is not a general product benchmark, a hosted-service result, or a promotion test. A maximum of 40 pairs may be requested. The timing pilot can reduce that cohort before outcome inspection. The script retains all requested rows, including unserved rows and failures.

## Frozen protocol

- Source: the exact HotpotQA parquet whose SHA-256 is configured in `scripts/calibration_closure.py`. The preparation code checks the source hash and excludes question IDs already present in historical reports.
- Mix: 60 percent bridge questions and 40 percent comparison questions.
- Reader: Qwen3-4B-Instruct-2507 at revision `cdbee75f17c01a7cc42f958dc650907174af0554`, FP16, greedy decoding, seed 7, with thinking disabled by using this non-thinking checkpoint.
- Embedder: multilingual E5-small at revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`.
- The ten paired timing questions alternate arm order. If any timing output truncates, the script records that pilot and runs one fresh ten-question pilot at 1024 output tokens. Evaluation failures are not retried.
- The evaluation cohort is selected after the timing pilot, before its answers are examined. Its size uses the slowest observed pilot pair, a 25 percent timing margin, a 20 percent reserve, and at least 120 seconds reserved for finalization. The count is rounded down to a multiple of five.
- The runner records actual FP16 dtype, SDPA attention, device identity, memory, call counts, token counts, elapsed time, retrieval traces and whether the arms began with identical evidence.
- Exact match and token F1 are public-reference diagnostics, not human full-answer correctness. Nominal intervals on this small sample are descriptive.

## Free-compute procedure

Run from the repository root in a fresh Python 3.13 environment on Linux with CUDA 13.0. Create the environment without system site packages. The notebook image can contain optional packages such as TorchVision that are incompatible with the project's locked PyTorch build. Install the hash-locked dependencies described in [locks/README.md](../locks/README.md):

    python3.13 -m venv .venv-adaptive
    .venv-adaptive/bin/python -m pip install --require-hashes -r locks/cuda-linux-py313.txt --extra-index-url https://download.pytorch.org/whl/cu130
    .venv-adaptive/bin/python -c 'from transformers import PreTrainedModel; from sentence_transformers import SentenceTransformer'

Preflight these imports on CPU. Stage the pinned model snapshots and source data before allocating GPUs when the provider supports mounting cached outputs. Shared question preparation is performed once per scheduled pair on the same initial evidence. The timing pilot includes that work and the runner reports its total separately.

Obtain the exact source parquet described above. Before starting, verify the free GPU allocation still available in the notebook account. The budget argument is an operator-supplied ceiling, not an account meter. The runner charges two allocated devices and rejects values above 3000 GPU-seconds.

Example, only when at least 1800 free GPU-seconds are confirmed:

    python -m scripts.adaptive_retrieval_profile --source /path/to/hotpotqa.parquet --out .kaggle-adaptive-retrieval/run-001 --verified-free-gpu-seconds 1800

The example grants a 900-second wall ceiling because two devices are charged. The runner requires at least 180 wall seconds for setup and the pilot. It also respects `DOCMIND_EVAL_DEADLINE_UNIX` when set. Model loading and other synchronous setup cannot be forcibly interrupted mid-operation, so the configured ceiling is a conservative guard rather than a hard operating-system kill boundary.

Use a new output folder for every run. The output directory is git-ignored. Keep `private/pool.json`, `private/records.json` and `private/pilot_records.json` private. The script writes a numeric summary and per-arm records with answer and source text fields removed. The summary distinguishes recorded pairs, jointly completed pairs, follow-up searches and questions for which the search found new evidence. Inspect those files before sharing them.

If the timing pilot fails or does not leave enough budget to freeze a cohort, the summary explicitly reports that the study is unmeasured. Do not rerun failures or choose a new cohort after seeing evaluation outcomes. Preserve the entire output directory for a reproducible result.

## Interpretation limits

A result can only describe this reader, this supplied-passage candidate pool, and the completed requested cohort. It cannot establish the benefit or lack of benefit of adaptive retrieval on a full document library or for other models. The sample is small and has limited power. Report format failures separately from wrong answers, and show requested-cohort alongside completed-only metrics. Keep the product default unchanged until larger, independent evidence supports a change.
