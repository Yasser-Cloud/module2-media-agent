# Homework 2 — Media Agent

**Production AI Agents for Generative Media (2026 cohort), Module 2.**

An agent gets a GPU as a typed tool: it loads an image model, makes a keyframe, and stops
the GPU. A second flow makes several keyframe options in one Job-like batch. Then a separate
judge reviews every keyframe against a brief, and code — not the prompt — decides whether a
keyframe may become a video.

The course runs this on Nebius Serverless Endpoints and Jobs. This account never received the
Nebius GPU promo, so the same control flow and the same typed tools run on **Kaggle's free T4**.
The model, size and seed are unchanged: **Sana 1600M fp16, 832×480, seed 7, 20 steps**.

## The homework idea, verbatim

Q1 and Q2 pass this exact string to the agents, as the homework asks (it replaces Emma's idea
in the 2.3 notebook):

```python
IDEA = (
    "Leo's birthday card. Leo, 9, wished for a red bicycle. Show the bicycle with a big bow "
    "on its handlebars, on a green lawn on a sunny morning, with balloons tied to a fence "
    "behind it, in a whimsical children's-book style. "
    "No people, no faces, no text, no logos."
)
```

The agent receives that text unchanged. The prompts printed in the `TOOL CALL` lines are the
agent's own render prompts for the same idea — the 2.3 notebook asks it to write different
prompts for one idea. Q4–Q6 stay on the 2.4 notebook's Emma brief and fixtures, because those
questions say to go back to 2.4 and change only its "Must not show" line.

## Documentation

The `docs/` folder explains the run from the inside:

| File | Language | What it covers |
| --- | --- | --- |
| [`docs/01-EXPLAINER.ar.md`](docs/01-EXPLAINER.ar.md) | العربية | شرح كامل: الفكرة، المكونات، كل سؤال، والدروس |
| [`docs/02-ARCHITECTURE.md`](docs/02-ARCHITECTURE.md) | English | The five layers, sequence diagrams, data model, code map |
| [`docs/03-HOMEWORK-WALKTHROUGH.md`](docs/03-HOMEWORK-WALKTHROUGH.md) | English | Q1–Q6 with the exact code path and the answer for each |
| [`docs/04-JUDGE-NOTES.md`](docs/04-JUDGE-NOTES.md) | English | The judge experiments, the signature blind spot, brief design |
| [`docs/05-KAGGLE-RUNBOOK.md`](docs/05-KAGGLE-RUNBOOK.md) | English | Reproduce on a free T4: secrets, dataset, pitfalls, outputs |
| [`docs/06-GLM-NOTES.md`](docs/06-GLM-NOTES.md) | English | What happened when we tried the GLM free route |
| [`docs/07-INTERVIEW.ar.md`](docs/07-INTERVIEW.ar.md) | العربية | فصل الإنترفيو: pitch، architecture، أسئلة وأجوبة، STAR stories |
| [`docs/08-MODULE1-VS-MODULE2.ar.md`](docs/08-MODULE1-VS-MODULE2.ar.md) | العربية | إيه اللي اتعلمناه في Module 1، وإيه الجديد في Module 2 |
| [`docs/Module-2-Media-Agent-AR.pdf`](docs/Module-2-Media-Agent-AR.pdf) | العربية | نسخة PDF من الشرح + الإنترفيو + المقارنة |

## Answers

| Question | This run | Answer |
| --- | --- | --- |
| Q1. Tool calls with an Endpoint | 3 tool calls (`start_endpoint`, `generate_image`, `stop_endpoint`) | **3** |
| Q2. Images from a Job | first call with 6 prompts refused; retry with 4 prompts made 4 images | **4** |
| Q3. Cost per image with a Job | reference 210 s → **$0.0302**; measured Kaggle Job 132.3 s → **$0.0190** | **$0.03** |
| Q4. Judging with a shorter brief | 2 of 3 images got `PASS` | **2** |
| Q5. Judge consistency | 11/15 matches; the closest option is **12** | **12** |
| Q6. Reviews with one batch | 2 reviews; no second batch and no video | **2** |

Q5 detail: `02-first-image.png` passed 5/5, `2b_gift_under_stars.webp` failed 5/5, and
`h100_k01_illustration.png` was called `RETRY` once and `PASS` four times (the corner
signature was called an "illegible mark"). 11/15 is closest to 12.

Q3 detail: the homework defines the cost with the course's spot H100 price, so the answer uses
$2.07/hour and the reference 210 s Job: `210 / 3600 * 2.07 / 4 = $0.0302`. The real Kaggle T4
Job in this run took **132.3 s** and produced 4 images, so the measured number is **$0.0190**.
Kaggle's T4 is free; the point of the question is the formula, and both values round to the
closest option, **$0.03** (the options are 0.003, 0.03, 0.10, 0.30).

## Measured Kaggle run (v3)

Kernel version 3 completed on a free T4 on 15 December 2026: about **12.5 minutes** of
execution after roughly six minutes in the GPU queue. The artifacts are committed in
[`results/kaggle-v3/`](results/kaggle-v3/).

| Measurement | Value |
| --- | --- |
| Q1 tool calls | 3 (`start_endpoint`, `generate_image`, `stop_endpoint`) |
| Q2 images | 4 (6-prompt call refused, 4-prompt call accepted) |
| Q2 Job wall clock | **132.3 s** for 4 images |
| Q3 measured cost/image | **$0.0190**; reference arithmetic $0.0302 → option **$0.03** |
| Q4 PASS | 2/3 on the short brief |
| Q5 consistency | 11/15 → option **12** |
| Q6 reviews | 2, `clips = None` |
| Joy Bird | 4 options, 4 `PASS`, no second batch |
| Judge model | `deepseek/deepseek-v4.1-flash-1017-free` |

The version-3 log also records the env-mount bug from version 2 and the fix: Kaggle mounts
a private dataset at `/kaggle/input/datasets/<owner>/<slug>/env`, not
`/kaggle/input/<slug>/env`.

## Course → Kaggle mapping

| Course (2.3 / 2.4) | This repository |
| --- | --- |
| `start_endpoint` creates a Sana Endpoint | loads the Sana 1600M pipeline on the T4 |
| `generate_image` calls the Endpoint | runs one Sana generation and saves it |
| `stop_endpoint` stops the Endpoint | drops the pipeline and empties the CUDA cache |
| `generate_keyframe_options` starts a spot H100 Job | one Sana load, N images, one wall-clock measurement |
| `image_judge` + `Card` replay | unchanged, on the real course fixtures |

The agent, judge, `Review` type, `Card` dataclass, `gate` and replay batches are the code from
lessons 2.3 and 2.4. Only the GPU layer changed.

## What the judge caught and missed

The judge is a separate PydanticAI agent with a typed `Review` output (`PASS` / `RETRY`,
problems, fix). On the three course fixtures:

- It caught the person in `2b_gift_under_stars.webp` **5/5**.
- It caught the corner signature in `h100_k01_illustration.png` only **1/5**; it usually called
  the scribble "illegible" and passed the image. The brief says "no readable text or letters",
  and the model read that narrowly.

For the Q6 replay, the brief now says explicitly that signatures and watermarks count as
text-like marks. That makes the replay follow the lesson: two `RETRY` reviews, no second batch,
no video. The Q4/Q5 runs keep the unmodified brief.

This is exactly the lesson's point: a judge only checks what the brief names. A missed
signature is a false acceptance, and the next step (a video) would have wasted a GPU.

## Learning in Public — The Joy Bird

The agent also ran on **The Joy Bird**, the character from Homework 1: a small olive-green
bulbul with a cream chest, a coral beak and a brown leather satchel, on a blossoming spring
branch in warm gouache. The brief forbids people, faces, text, logos, watermarks and
signatures. Four options were generated, reviewed, and retried once if none passed. In the
committed v3 run the judge passed **4/4 on the first round**, so no second batch was needed.

A visual check is less flattering: the brown leather satchel is unambiguous in only one of
the four images; in the others the brown marking reads more like a wing patch. All four
still got `PASS`. That is the Homework 1 finding repeating itself — the judge confirms that
the brief names the satchel, not that the pixels contain it. `PASS` is a filter, not a
guarantee.

The judge also reviewed the spring illustration from Homework 1 (`assets/joybird-spring-illustration.png`).
It passed **3/3**, but it noticed the little brown satchel was missing. The brief's "Must show"
named the bird, the branch, the blossoms and the petals — not the satchel. A judge only checks
what the brief names, and a false PASS is how a bad keyframe reaches the expensive video step.

## Files

| File | What it is |
| --- | --- |
| `media_agent_kaggle.ipynb` | the full run: Q1–Q6 + Learning in Public, with Sana on a Kaggle T4 |
| `media_agent_kaggle.py` | the same notebook in percent format (source of truth) |
| `agent_utils.py` | provider-agnostic OpenAI-compatible model factory, `NamedCallback`, gallery |
| `run_agent_test.py` | local Q1/Q2/Q6 control-flow run with placeholder images (no GPU) |
| `run_judge_test.py` | local Q4/Q5 judge run on the real fixtures |
| `run_q5.py` | the 15-call Q5 consistency run |
| `probe_llm.py` | text/vision/tool probe for any OpenAI-compatible model; never prints the key |
| `judge-fixtures/` | the three labelled images and the replay clip from the course |
| `results/` | raw JSON from the local runs (answers, verdicts, tokens) |
| `results/kaggle-v3/` | the completed T4 run: `results.json`, `answers.md`, generated images |

## Reproduce

### Kaggle (the real GPU run)

1. Open `media_agent_kaggle.ipynb` on Kaggle with a **T4 GPU** and Internet enabled.
2. Add `LLM_API_KEY` (and optionally `LLM_BASE_URL`, `AGENT_MODEL`, `JUDGE_MODEL`) as a
   Kaggle Secret, or attach a private dataset with an `env` file.
3. Run all cells. The notebook writes `out/results.json`, `answers.md` and a zip of the images.

### Local (no GPU)

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # Windows
# .venv/bin/pip install -r requirements.txt     # Linux/macOS
```

Create `.env` (never commit it):

```text
TOKENROUTER_API_KEY=...
TOKENROUTER_BASE_URL=https://api.tokenrouter.com/v1
AGENT_MODEL=deepseek/deepseek-v4.1-flash-1017-free
JUDGE_MODEL=deepseek/deepseek-v4.1-flash-1017-free
```

Then:

```bash
python run_agent_test.py   # Q1, Q2, Q6 with placeholder images
python run_judge_test.py   # Q4 and one Q5 round on the real fixtures
python run_q5.py           # Q5: 15 judge calls
```

The GPU tools in `run_agent_test.py` return placeholder images. The judge, the `Review`
validation, the `Card` replay and the gate are the real code.

## Notes

- The LLM is the free `deepseek/deepseek-v4.1-flash-1017-free` model on TokenRouter's
  OpenAI-compatible endpoint. It supports vision and tool calls at $0.00 balance. The course's
  GLM-5.3 free route returned `insufficient_user_quota` for this account.
- No credentials are in this repository. `.env` is gitignored; the Kaggle key lives in a
  private Kaggle dataset or a Kaggle Secret.
- The Nebius promo code never arrived; the support ticket is still open. This is a substitute
  for the GPU layer, not for the lesson's control flow.

## License

MIT — see `LICENSE`.
