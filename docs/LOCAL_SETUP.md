# Local setup and reproduction

Install the locked environment from the [README](../README.md#run-it) first.

## Keys and services

Use the [centralized deployment](DOCKER_CLOUD.md) for individual credentials and the isolated parser. The following shared-key setup is development compatibility mode. Set the keys and passwords in `.env` privately. The UI requires `DOCMIND_APP_PASSWORD`; the API requires `DOCMIND_API_KEY`; review operations require `DOCMIND_REVIEWER_PIN`; document deletion and rebuild in the UI require `DOCMIND_ADMIN_PIN`. Missing credentials disable the corresponding access. Select a currently available hosted model with `python scripts/list_models.py`, then set `DOCMIND_LLM_MODEL`. `DOCMIND_SECRETS_FILE` can point to a private dotenv file outside the checkout. Never put secrets in a notebook or archive.

Run the API and UI in separate terminals. PDF/DOCX ingestion requires the parser service; native parsing is an explicit trusted-input override documented in the deployment guide.

```powershell
python scripts/cache_models.py
streamlit run app.py
python -m docmind.api.server --host 127.0.0.1 --port 8000
python scripts/verify_benchmark_reports.py
```

For development checks, install `pytest pyyaml httpx ruff mypy` in the locked environment and run `python -m pytest -q`. The test suite uses hash embeddings and a demo reader without downloading models. `DOCMIND_TEST_MODE=1` uses explicit development backends and must stay off in a deployed service. Run `cache_models.py` once with network access to cache the pinned retrieval and attribution models. Optional NLI diagnostics read cached weights and cannot grant or deny draft release. Docker bakes those weights into the image; see [deployment](DOCKER_CLOUD.md).

## Reproduce the evidence

```powershell
python scripts/materialize_public_corpus.py
python scripts/verify_benchmark_reports.py
python scripts/public_benchmark.py --device cuda --batch-size 32 --allow-download
python scripts/attribution_benchmark.py --device cuda
python scripts/qa_and_robustness.py --device cuda
python scripts/selective_benchmark.py --device cuda
python scripts/judge_comparison.py --device cuda
python scripts/critic_benchmark.py
```

The last three commands require GPU libraries beyond the lightweight test dependencies. See [free-compute instructions](CLOUD.md) before running them. The public corpus downloader verifies source hashes and all 200 original human annotations. Experiments publish explicit source snapshots because some runs preceded later correctness fixes. Rerunning writes new outputs; keep the published artifacts unchanged or regenerate their manifest deliberately.

For your own documents, draft labels with `scripts/make_testset.py`, verify them with `scripts/verify_testset.py`, then use `scripts/evaluate.py`. Reference scoring is local by default. Failed questions remain in the denominator. Optional legacy judge integration is outside the supported dependency set.
