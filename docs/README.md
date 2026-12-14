# Documentation — Module 2 Media Agent

This folder explains the homework from the inside: what each part does, why the
answers are what they are, and how to run it again.

| File | Language | What it covers |
| --- | --- | --- |
| [`01-EXPLAINER.ar.md`](01-EXPLAINER.ar.md) | العربية | شرح كامل من الصفر: الفكرة، المكونات، كل سؤال، والدروس |
| [`02-ARCHITECTURE.md`](02-ARCHITECTURE.md) | English | The five layers, sequence diagrams, data model, code map |
| [`03-HOMEWORK-WALKTHROUGH.md`](03-HOMEWORK-WALKTHROUGH.md) | English | Q1–Q6 with the exact code path and the answer for each |
| [`04-JUDGE-NOTES.md`](04-JUDGE-NOTES.md) | English | The judge experiments, the signature blind spot, brief design |
| [`05-KAGGLE-RUNBOOK.md`](05-KAGGLE-RUNBOOK.md) | English | Reproduce on a free T4: secrets, dataset, pitfalls, outputs |
| [`06-GLM-NOTES.md`](06-GLM-NOTES.md) | English | What happened when we tried the GLM free route |
| [`07-INTERVIEW.ar.md`](07-INTERVIEW.ar.md) | العربية | فصل الإنترفيو: pitch، architecture، أسئلة وأجوبة، STAR stories |
| [`08-MODULE1-VS-MODULE2.ar.md`](08-MODULE1-VS-MODULE2.ar.md) | العربية | إيه اللي اتعلمناه في Module 1، وإيه الجديد في Module 2 |
| `Module-2-Media-Agent-AR.pdf` | العربية | نسخة PDF من الشرح + الإنترفيو + المقارنة (لو موجودة) |

## The short version

| Question | Raw result | Answer |
| --- | --- | --- |
| Q1 — tool calls with an Endpoint | 3 | **3** |
| Q2 — images from a Job | 4 | **4** |
| Q3 — cost per image | $0.0302 reference; **$0.0190** measured on the T4 Job | **$0.03** |
| Q4 — PASS with the short brief | 2 of 3 | **2** |
| Q5 — judge matches in 15 calls | 11 of 15 | **12** (closest) |
| Q6 — reviews with one batch | 2 | **2** |

The six answers are also written to `results/local-answers.json` and
`results/q5-15.json`, with the judge's problems and fixes for every call. The
completed Kaggle T4 run is in `results/kaggle-v3/` (run time ~12.5 minutes;
Q2 Job 132.3 s; Joy Bird 4/4 PASS).

## Reading order

1. Start with the Arabic explainer if you want the whole story in one place.
2. Read `02-ARCHITECTURE.md` to see how the pieces fit together.
3. Use `03-HOMEWORK-WALKTHROUGH.md` as the answer key with evidence.
4. Read `04-JUDGE-NOTES.md` for the most interesting finding.
5. Use `05-KAGGLE-RUNBOOK.md` when you run it yourself.

## The one idea to remember

> The prompt asks; the code decides.

The judge can be fooled, the model can be sweet-talked, and a brief only checks
what it names. The only hard guarantee is the `gate` function: a keyframe without
a cached `PASS` review cannot reach `generate_video`, no matter what the agent
says.
