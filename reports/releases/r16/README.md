# Does the reader find the answers that are there?

On two GPUs, DocMind's 7B model said "not found" to 38% of the questions, and for four of the six different ones among them the passages did hold the answer. This study measures how often that happens and whether better instructions help.

## Plan

Written on 24 December 2026, before any version but today's had been measured.

- **Questions.** The 35 articles of the SQuAD 2.0 development set, split into two halves that share no article. DocMind loads and searches each article like any other document. Half of the questions have an answer in the passages that the search returned. The other half were written to look as if they had one. Questions of earlier studies in this repository are left out.
- **Versions.** [Six sets of instructions](instructions). `now` is today's. `order` lets the model write its claims before it decides whether there is an answer. `search` tells it to look for the sentence with the answer and to give up only if there is none. `order-search` is both, `quote-search` also puts each quote before its claim, and `closest` makes it copy the closest sentence first.
- **Choice.** All six answer the same 200 questions of the first half. The highest F1 goes on, unless that version answers questions without an answer more than 5 points more often than today's. A "not found" is right only where there is no answer, so always giving up scores 50%.
- **Test.** The chosen version and today's answer the same 600 questions of the second half, once. The new one replaces today's if the 95% interval of the difference in F1 is above zero and the 5 points above hold here too. Whole articles are drawn again for the interval, because questions about one article are alike.
- **Model.** Qwen2.5 7B in Ollama's 4-bit version, temperature 0, on GitHub's free machines without a GPU.
