# Does the reader find the answers that are there?

On two GPUs, DocMind's 7B model said "not found" to 38% of the questions. In a session before that I had looked at six such questions, and for four of them the passages in front of the model held the answer. This study measures how often that happens, finds the reason, and tests a way out.

| | Before | Now | Difference |
| --- | --- | --- | --- |
| Right, by overlap with the right answer (F1) | 51.5% | 68.8% | +17.3 (+12.9 to +21.5) |
| Right, word for word | 48.0% | 65.2% | +17.2 (+12.7 to +21.3) |
| F1 where the passages hold the answer | 35.7% | 55.5% | +19.9 (+11.9 to +28.2) |
| A right answer is in the text shown, where the passages hold one | 49.3% | 63.7% | +14.3 (+6.1 to +22.4) |
| Said "not found" although they hold it | 39.7% | 30.3% | -9.3 (-18.9 to +0.3) |
| Answered although there is no answer | 32.3% | 16.0% | -16.3 (-22.3 to -9.9) |
| Answers with every quote found, the others are held back | 85.6% | 94.1% | +8.6 (+4.0 to +13.1) |
| Unusable output or error | 0.3% | 1.2% | +0.8 (+0.0 to +1.5) |

These are 600 questions that had not been used to choose anything, half of them without an answer. Each version answered all of them once. Whoever always says "not found" is right in 50% of the cases, so by this score the old version was hardly better than that. The last column has the 95% interval of the difference.

So DocMind now shows more right answers, and half as many answers to questions that have none. It also says "not found" less often where there is an answer. That difference alone could still be chance, because its interval just includes zero.

## What was wrong

The model writes its reply from left to right, and what it has written decides what comes next. The instructions asked for the decision first: is there an answer? So the model decided before it had looked for one. I moved the decision and asked 200 other questions:

| Version | What the model does | Questions | F1 | F1 before | "Not found" although there is an answer | Answered although there is none |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `before` | Decides first whether there is an answer | 200 | 53.8% | 53.8% | 40% | 25% |
| `search` | Decides first, and gives up only if no sentence has the answer | 80 | 52.7% | 59.7% | 25% | 40% |
| `order` | Writes the answer, then decides | 100 | 27.6% | 58.7% | 2% | 78% |
| `order-search` | Both of these | 120 | 34.0% | 50.2% | 0% | 83% |
| `closest` | Copies the closest sentence, then decides | 200 | 44.3% | 53.8% | 7% | 70% |
| `gap` | Copies it, says what the question asks for that it does not say, then decides | 40 | 42.2% | 59.7% | 35% | 60% |
| `check` | Copies it, compares it with the question, then decides | 200 | 62.4% | 53.8% | 19% | 33% |
| `examples` | The same, with three worked examples | 200 | 65.4% | 53.8% | 17% | 30% |
| `second-look` | The same, and a second look at each answer | 200 | 70.8% | 53.8% | 33% | 10% |
| `now` | The same, and passages have numbers | 200 | 72.6% | 53.8% | 25% | 10% |

Where a version stopped early, "F1 before" is that of the same questions, as in every row.

- **Answer first, then decide.** Once an answer is written down, the model no longer says that there is none.
- **Look first, then decide.** With the closest sentence in front of it, the model finds most of the answers. Asked to compare that sentence with the question, it notices more often that the sentence is about something else.

## What DocMind does now

1. **It looks, compares and then decides.** The model copies the closest sentence, says in a few words what the question asks for and whether the sentence states exactly that, and only then decides. Three worked examples show it what a near miss looks like.
2. **It takes a second look.** If there is an answer, the same model gets one more short question, with only the quoted passage in view: does the text give this answer to exactly this question? If it says no, the answer is taken back. On the 600 questions it took back 99 of 355 answers. 61 of them were answers to questions that have none, 23 were right and 15 wrong. Without it the score would have been 60.3%: only 18% "not found" where there is an answer, but answers to 36% of the questions that have none.
3. **It names passages by number.** Each passage used to have an ID of 36 characters that the model had to copy, and it often named the wrong one. Then DocMind held the answer back because the quote was not where it should be, and the second look read the wrong text. Now the passages have the numbers 1 to 5. If a quote is in exactly one other passage, that one is used. In 18 of the 112 answers of `examples`, a quote was not in the passage that it named. With the numbers it is 9 of 118.

## How it was measured

- **Questions.** The 35 articles of the SQuAD 2.0 development set, split into two halves that share no article. DocMind loads and searches each article like any other document. Half of the questions have an answer in the passages that the search returned. The other half were written to look as if they had one. Questions of earlier studies in this repository are left out.
- **Score.** F1 is the overlap of words with the closest right answer. "Not found" counts as right only where there is no answer.
- **Intervals.** 95%, by drawing whole articles again 2,000 times, because questions about one article are alike.
- **Model.** Qwen2.5 7B in Ollama's 4-bit version, temperature 0, on GitHub's free machines without a GPU.
- **The rule for the choice** was public [before any new version had been measured](https://github.com/ananyat6979-commits/DocMind/blob/66456dd/reports/releases/r16/README.md): the highest F1 on the 200 questions, unless that version answers questions without an answer more than 5 points more often than before. It then had to beat the old version on the 600 others, with the whole interval above zero.
- **What changed on the way.** That plan had six versions. I stopped `order`, `order-search` and `search` early, when they were clearly behind, and `quote-search` before it had answered anything. `check`, `examples`, `gap`, the second look and the numbers came later, after I had read answers to the 200 questions. `gap` was stopped after 40. `now` also asks for the reply on one line, because the model had begun to spread it over many, and for one word in the second look. The [wording of the second look](instructions/second-look.md) was chosen from five on the same 200 questions.

## What this does not show

- It is one small model, one kind of text and one language. Other models may need other instructions.
- One run is not exact. The same instructions gave another first answer to 32 of the 200 questions when they were asked again, although the temperature is 0, and that alone moved F1 by 3.5 points. GitHub's machines have different processors, but it happened between equal ones too. So a few points between two versions in the second table mean nothing.
- A question counts as unanswerable if its own article has no answer. Some of the replies counted as wrong are true statements from the passages that answer a slightly different question.
- The second look comes from the same model, so it cannot catch what the model does not understand. [An earlier study](../r3/calibration/README.md) found such a check useless for deciding which answers may go out without a person, and this one does not change that.
- It costs more. An answer needs two requests, and a question 136 tokens of output on average instead of 71. On these machines half of the questions took 72 seconds or less, before it was 59.
- 1.2% of the replies could not be read, before it was 0.3%. In the one case that I could repeat, the model copied a sentence that ends with a quotation mark and forgot to close the field after it. A schema that the model server enforces would prevent that. It is not built.

## Files

[tuning](tuning) and [final](final) have every answer, [instructions](instructions) every version but the one in use, which is in [reader.py](../../../docmind/agent/reader.py). `gate.json` has the 80 questions of the [check on pull requests](../../../.github/workflows/reader-quality.yml). To compute the first table again:

```sh
python scripts/reader_quality.py report reports/releases/r16/final/before.json reports/releases/r16/final/now.json
```

Two files of [tuning](tuning) that hold the same questions can be compared in the same way.

Questions, passages and right answers come from [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) by Rajpurkar, Jia and Liang, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). `gate.json` and the texts quoted in the answers stay under that licence. The articles were cut into passages here.
