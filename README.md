# DocMind

DocMind answers questions about PDF, Word and text files. It finds the relevant passages, asks a language model for a draft, and shows the draft next to the exact quotes it used. Every draft is marked unverified until a person approves, corrects or rejects it.

[Look through recorded runs](https://ananyat6979-commits.github.io/DocMind/) · [How it works](docs/DESIGN.md) · [All results](docs/RESULTS.md) · [Security](SECURITY.md)

[![CI](https://github.com/ananyat6979-commits/DocMind/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ananyat6979-commits/DocMind/actions/workflows/ci.yml)
[![Container and provenance](https://github.com/ananyat6979-commits/DocMind/actions/workflows/docker.yml/badge.svg?branch=main)](https://github.com/ananyat6979-commits/DocMind/actions/workflows/docker.yml)

## What a small model did with the right passages

I gave a 1.5B model 200 HotpotQA questions, with the five best passages for each. Every question needs two particular passages to answer. Each square is one question.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/figures/questions-small-dark.svg">
  <source media="(max-width: 600px)" srcset="docs/figures/questions-small-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/questions-dark.svg">
  <img src="docs/figures/questions-light.svg" alt="200 questions by outcome. 40 matched the reference answer, 51 gave a different answer, 109 said they could not find one. 95 of those 109 had both passages." width="100%">
</picture>

Search had found both passages for 177 of the 200. The model still said it could not find an answer in 95 of those. A different answer is not always a wrong one, because this test only accepts an exact match. [Per-question records](reports/benchmarks) · [Evaluation](docs/EVALUATION.md)

## What else I measured

- **Reranking.** Adding keyword search and a reranker lowered the share of needed passages found in the top five from 94.3% to 89.0% on the same questions.
- **Finding answers.** The 7B model had to decide whether there is an answer before it had looked for one. Now it copies the closest sentence first, and a second short question checks each answer. On 600 new questions the score (F1) rose from 51.5% to 68.8%. "Not found" for answers that were there went from 40% to 30%, and answers to questions that have none from 32% to 16% ([study](reports/releases/r16/README.md)).
- **Hindi search.** Given candidate sets that always contain the answer, E5 put 75.9% of the relevant Hindi passages in its top five and an English-only model 0.8%. English was about equal, so E5 is the default. Hindi answers are always held for review.
- **Automatic approval.** Confidence scores were calibrated to accept answers at a 10%, 20% or 30% error rate. None of the settings let a single answer through, which is why a person decides.
- **Quotes.** In a review of 25 claims, 24 had all their quotes located in the source, and two of those 24 were still unsupported.
- **Injected instructions.** Attacks hidden in documents succeeded in 12% of cases with a plain prompt and 30% with a stricter one. There were 50 cases, too few to say which prompt is better.

The [full table](docs/RESULTS.md) has intervals, baselines and the smaller follow-up studies.

## Run it

These commands are for Python 3.11 on Windows. Linux has its own [locked environment](locks/README.md).

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --require-hashes -r locks/cpu-windows-py311.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps --no-build-isolation
Copy-Item .env.example .env
```

Set the passwords and keys in `.env`, then start the interface and the API in separate terminals:

```powershell
python scripts/cache_models.py
streamlit run app.py
python -m docmind.api.server --host 127.0.0.1 --port 8000
```

To try it with local models and no key, use the [setup in Stratum](https://github.com/ananyat6979-commits/Stratum/tree/main/system), my model gateway. One Docker command starts DocMind with two model servers, PostgreSQL and a dashboard. That is also where I [put it under load and break parts of it](https://github.com/ananyat6979-commits/Stratum/blob/main/docs/postmortems/2026-12-22-one-worker-down.md).

PDF and Word files are parsed in a separate confined service, which has to be running before you upload one. [Local setup](docs/LOCAL_SETUP.md) lists each key and how to repeat the experiments, and [deployment](docs/DOCKER_CLOUD.md) covers Docker. There is also a [PostgreSQL profile](docs/POSTGRES_DEPLOYMENT.md) with separate libraries per tenant.

A signed container image is published as `ghcr.io/ananyat6979-commits/docmind@sha256:9ad5e65a22b328d596c8eb96c04235f95b4d752df6e347669ed3439ded6c0e2d` ([provenance](reports/releases/r15/deployment/image_publication.json)).

To check that the published numbers match the saved records, run `python scripts/verify_benchmark_reports.py`. For the tests, install `pytest pyyaml httpx ruff mypy` and run `python -m pytest -q`. They download no models.

## Limits

- Scanned PDFs need OCR first.
- With a hosted model, the retrieved text is sent to Groq.
- The default SQLite storage supports one service process.
- The experiments used small open models on free GPUs. They do not predict how a larger hosted model would answer.
- A document can still carry instructions that mislead the model.

## License

Application code: MIT. Public benchmark data has separate upstream terms, described in the [data card](data/public/README.md).
