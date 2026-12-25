# DocMind

DocMind answers questions about PDF, Word and text files. It finds the relevant passages, asks a language model for a draft, and shows the draft next to the exact quotes it used. Every draft is marked unverified until a person approves, corrects or rejects it.

[Look through recorded runs](https://ananyat6979-commits.github.io/DocMind/) · [How it works](docs/DESIGN.md) · [All results](docs/RESULTS.md) · [Security](SECURITY.md)

[![CI](https://github.com/ananyat6979-commits/DocMind/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ananyat6979-commits/DocMind/actions/workflows/ci.yml)
[![Container and provenance](https://github.com/ananyat6979-commits/DocMind/actions/workflows/docker.yml/badge.svg?branch=main)](https://github.com/ananyat6979-commits/DocMind/actions/workflows/docker.yml)

## In simple words

Say you ask a question in a library. The librarian finds the right pages, and someone else reads them and writes you an answer, with the quotes marked. DocMind does this with your PDFs and Word files. You can then approve, correct or reject the answer.

<p>
<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/library-small.svg">
  <img width="100%" src="docs/figures/library.svg" alt="A comic about a library, in three pictures. The librarian finds the two right pages for 177 of 200 questions. The reader has both pages open, with the answer marked, and still says it is not in there, 95 of those 177 times. Two piles of cards show the questions that got no answer: 14 because the search missed a page, and 95 because of the reader.">
</picture>
</p>

**The reader gave up more than half the time, with the answer in front of it.** I used 200 questions with known answers, and a small language model as the reader. For 177 of them, both pages it needed were on the table, and in 95 of those it still said the answer wasn't there. Only 14 questions went unanswered because a page was missing, so the reader is the part to fix.

So I looked for the reason. The reader had to say whether there was an answer before it had looked for one. Now it first copies the sentence that comes closest, compares it with the question, and only then decides. After that it takes a second look, and can take its answer back. I tried it on 600 new questions, half of them without an answer. It gave a right answer to 64% of those that have one, up from 49%. Of those that have none, it still answered 16%, down from 32%. It also gives up on 30% of the questions that have an answer, so there's more to do. This was one small model on English text from Wikipedia, and every answer now takes two requests instead of one. [Test of the new reader](reports/releases/r16/README.md)

### How it works, step by step

The language model never sees your whole file. DocMind finds the five passages that fit your question best, and the model has to answer from those, with quotes. This is called retrieval-augmented generation, or RAG.

When you add a file:

1. A separate program opens it and takes out the text, with the page numbers. That program is cut off from the network, can't change your files and only gets a little memory, because a PDF or Word file from outside can be broken or harmful. [Its limits](deployment/compose.parser.yml)
2. The text is cut into passages of up to 1,200 characters, between paragraphs where possible. Each passage repeats about 100 characters from the end of the one before, so a sentence that got cut can still be found. [Code](docmind/ingestion/chunker.py)
3. A small model called E5 turns each passage into 384 numbers that stand for its meaning. Passages about the same thing get similar numbers, even if they use different words. This is called an embedding. I chose E5 because it also [finds passages in Hindi](#what-else-i-measured). [Code](docmind/embeddings.py)

When you ask a question:

4. The question is turned into 384 numbers too, and the five passages with the closest numbers are picked. Adding a keyword search and a second model that sorts the results again [made it worse](#what-else-i-measured), so both are switched off. [Code](docmind/retrieval/dense.py)
5. The language model gets the question and the five passages. For every claim it makes, it has to give the exact quote and say which passage it's from. It can also say that the answer isn't there. To decide that, it first copies the sentence that comes closest and compares it with the question. If it does answer, it gets one more short question, with only the quoted passage in view: does this text really give that answer? If not, the answer is taken back. [Code](docmind/agent/reader.py)
6. Ordinary code, with no AI in it, looks for each quote in its passage and compares the numbers in the claim with the numbers in the quote. If something doesn't match, the answer is held back. [Code](docmind/evidence.py)
7. A quote can be real and still not prove the claim. In a review of 25 claims, that happened twice. So every answer is marked unverified until you approve, correct or reject it. [Code](docmind/review/release.py)

It's written in Python, with FastAPI for the service and Streamlit for the screens. The passages and their numbers are stored in PostgreSQL with pgvector, or in SQLite when it runs on one laptop. The language model can be a hosted one (Groq) or a local one that gets its questions through [Stratum](https://github.com/ananyat6979-commits/Stratum).

Here are the same seven steps in the library.

<p>
<picture>
  <source media="(max-width: 600px)" srcset="docs/figures/library-path-small.svg">
  <img width="100%" src="docs/figures/library-path.svg" alt="The seven steps of DocMind, drawn as a library. Once, when you add a file. One: PDF and Word files are opened in a separate, locked room. Two: the text is cut into passages. Three: each passage gets a place on a map, where passages that mean similar things sit close together. Every time you ask a question. Four: your question lands on the same map, and the five closest passages are picked up. Five: the reader writes an answer from those five, with a quote for every claim. Six: every quote is looked up in your file, and the answer is held back if one is missing. Seven: you approve it, correct it or reject it.">
</picture>
</p>

The rest of this page goes into detail. To start it yourself, go to [Run it](#run-it).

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
