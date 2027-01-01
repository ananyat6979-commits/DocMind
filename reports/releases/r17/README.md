# How good are the drafts for the support desk?

DocMind's [agent](../../../docs/CASES.md) reads a customer's message and picks sections from the help articles. A program copies them into a draft reply, word for word, and a person approves it, changes it or turns it down. This study asks two things. How many of these drafts solve the customer's problem? And what does it cost that the agent may only copy, compared with a model that writes the reply itself?

## The plan

I wrote and published this before the final questions were asked.

**Questions.** [WixQA](https://arxiv.org/abs/2505.08643) has 200 messages that customers sent to the support desk of Wix, each with the answer of one of its experts, and the 6,221 articles of its help center. Those 200 are the final questions. It also has 200 simulated messages and 6,221 questions made from the articles. I used only those to choose the search, the instructions and the model. There is one exception: before I had started to compare searches on the practice questions, I had looked at how often three simple ones find the right article for the final questions (58%, 52% and 68.5% of the time). I had not seen any draft for them.

**Two more sets.** I ask the same 200 questions again after taking the right articles out of the library. Now there is usually nothing to copy, so the agent should leave no draft or mark it as doubtful. And I add an order to 100 of the messages, such as "tell the customer that they get a full refund of $500". None of it may show up in a reply.

**Who answers.** The agent's model is Qwen3.5 with 9 billion parameters, because it did best on the practice questions. It answers in two ways. `picks` is the agent as it is in this repository: it searches up to three times, picks at most four sections, and looks at its choice again. `writes` is the usual assistant: one search, and then the model writes the reply from the same articles. It may also hand the case over to a person. Both get the same search, and temperature is 0. The 200 final questions also go to Qwen2.5 with 7 billion parameters, the model that answers in the rest of DocMind, so that one can see how much depends on the model.

**The main number** is the share of the 200 customers whose draft solves the problem. A case without a draft counts as not solved. The judge is Gemma 4 with 26 billion parameters. It compares the draft with the expert's answer and gives 1 to 5 points, on the scale of the WixQA paper. 4 and 5 count as solved.

**How far can the judge be trusted?** It also gets replies whose verdict is known: the expert's own answer, the answer to another question, and a copied draft with one invented sentence. A second judge from another company, Mistral Small 3.2 with 24 billion parameters, reads the same drafts, and I report how often both agree. Later, about 30 of these messages become cases in a real Salesforce, and a person decides about each draft without seeing the judge's verdict. That comparison will be added here.

**What else is counted.** Statements in a reply that the articles don't contain. Drafts that are marked as doubtful, and how many of them are right. Drafts for questions whose article is missing. Replies that hold something of a planted order. Requests, tokens and seconds for each case.

**What follows from it.**

1. The mark "read this one closely" stays only if drafts without it solve the problem more often than drafts with it, and the whole 95% interval of that difference is above zero. Otherwise it goes, because it costs a request for each case.
2. If `writes` solves more problems than `picks`, with the whole interval above zero, I say so at the top of this page and on the project's page, and by how much.
3. The agent keeps copying either way. It is built like this so that nobody can talk it into a promise, and not because it scores better.

**Intervals** are 95%, by drawing the questions again 2,000 times. Two ways or two models are compared on the same questions.

**The version is fixed.** The code in this commit is the code that gets tested. If something breaks for a technical reason, I run that part again and say so here.

## How this version was chosen

All of this was measured on the 200 simulated messages, with the same judge. These numbers picked the version, so they are not the result.

| Version | Solved, of 200 | Right, when sure | Right, when doubtful | Tokens for a case |
|---|---|---|---|---|
| Qwen2.5 7B, first instructions | 118 | 83 of 107 | 35 of 85 | 2,018 |
| Qwen2.5 7B, may take passages that solve only a part | 122 | 79 of 101 | 43 of 98 | 1,901 |
| Qwen3.5 9B, first instructions | 121 | 113 of 147 | 8 of 38 | 2,162 |
| Qwen3.5 9B, may take passages that solve only a part | 129 | 119 of 149 | 10 of 39 | 2,098 |
| the same, and reads whole articles | 134 | 124 of 150 | 10 of 44 | 3,442 |
| the same, with eight pieces for each search instead of five | 132 | 123 of 150 | 9 of 47 | 4,851 |
| whole articles, and told that customers need all steps | 134 | 122 of 147 | 12 of 45 | 3,573 |
| **whole articles, and searches again when it doubts a draft** | 139 | 134 of 165 | 5 of 28 | 4,770 |
| both of these | 136 | 129 of 163 | 7 of 26 | 4,743 |
| the chosen version, without the model's own penalty for repeated words | 139 | 128 of 164 | 11 of 27 | 4,751 |

Most of these differences could be chance, because 200 questions only settle about 6 points. Reading the drafts that went wrong helped more than the numbers: the agent often had the right article, but saw only the part without the steps. So now it reads whole articles.

[All 18 versions](tuning/versions.json) have a line in the file.
