# Homework walkthrough — Q1 to Q6

This is the answer key with the evidence behind each number. Raw outputs are in
`results/local-answers.json` and `results/q5-15.json`.

| Question | Raw result | Closest option |
| --- | --- | --- |
| Q1. Tool calls with an Endpoint | 3 | **3** |
| Q2. Images from a Job | 4 | **4** |
| Q3. Cost per image | $0.0302 reference / $0.0190 measured | **$0.03** |
| Q4. PASS with the short brief | 2 / 3 | **2** |
| Q5. Judge matches | 11 / 15 | **12** |
| Q6. Reviews with one batch | 2 | **2** |

The notebook also writes the raw numbers and verdicts to `out/results.json` and
`answers.md` when it runs.

---

## The idea

Q1 and Q2 use the homework's Leo idea, verbatim:

```python
IDEA = (
    "Leo's birthday card. Leo, 9, wished for a red bicycle. Show the bicycle with a big bow "
    "on its handlebars, on a green lawn on a sunny morning, with balloons tied to a fence "
    "behind it, in a whimsical children's-book style. "
    "No people, no faces, no text, no logos."
)
```

The agent receives that text. The render prompts printed in the `TOOL CALL` lines
are the agent's own rewrites for the same idea, because the 2.3 notebook asks it
to write different prompts. Q4–Q6 keep the 2.4 notebook's Emma brief and fixtures,
as those questions instruct.

---

## Q1 — Tool calls with an Endpoint

**Question:** run the media agent from section 1 of 2.3 with the new idea, keep
`finally: stop_endpoints()`, count the `TOOL CALL` lines.

**Code path:**

```python
media_agent = Agent(
    name="media_agent",
    model=lesson_model(),
    tools=[start_endpoint, stop_endpoint, generate_image],
    instructions=media_instructions,
)

try:
    q1_result = await media_agent.run(IDEA, event_stream_handler=q1_callback)
finally:
    stop_endpoints()

q1_tool_calls = len(q1_callback.calls)
```

**What happened:**

```text
TOOL CALL (media_agent): start_endpoint({"model": "sana"})
TOOL CALL (media_agent): generate_image({"prompt": "..."})
TOOL CALL (media_agent): stop_endpoint({"model": "sana"})
Q1 tool calls: 3
```

**Answer: 3.**

Why: the instructions tell the agent to start the endpoint, generate one image,
and stop the endpoint. Three steps, three calls. `NamedCallback` counts the
events; the `finally` cleanup does not create a fourth call because the endpoint
is already stopped.

---

## Q2 — Images from a Job

**Question:** ask for six prompts. The tool takes at most `MAX_OPTIONS = 4`, so
the first call is refused with `ModelRetry` and no Job starts. How many images did
the Jobs make?

**Code path:**

```python
def generate_keyframe_options(prompts: list[str]) -> list[str]:
    if not 1 <= len(prompts) <= MAX_OPTIONS:
        raise ModelRetry(f"Send between 1 and {MAX_OPTIONS} prompts.")
    ...
    start_endpoint("sana")
    try:
        for index, prompt in enumerate(prompts):
            sana_image(prompt, ...)
    finally:
        stop_endpoint("sana")
```

**What happened:**

```text
TOOL CALL (job_agent): generate_keyframe_options({"prompts": [six prompts]})
TOOL CALL (job_agent): generate_keyframe_options({"prompts": [four prompts]})
JOB: 4 images in 210.0s
Q2 images: 4
```

**Answer: 4.**

Why: the first call raises before `start_endpoint`, so it creates nothing. The
agent corrects itself and sends four prompts. The Job loads Sana once and makes
one image per prompt. `len(options)` is 4.

The course's reference wall clock is 210.0 s. In the completed Kaggle v3 run the
Job took **132.3 s** for the same four images; both values are shown below.

---

## Q3 — Cost per image

**Question:** a Job bills only while it runs; the H100 spot price is $2.07/hour.
What did one image from the Q2 Job cost?

**Code path:**

```python
job_paths = [path for path, _ in options]
seconds = job_seconds[-1]
job_cost = seconds / 3600 * 2.07
cost_per_image = job_cost / len(job_paths)
q3_closest = min([0.003, 0.03, 0.10, 0.30],
                 key=lambda choice: abs(choice - cost_per_image))
```

**The arithmetic:**

```text
# Course reference (210 s)
210 / 3600 = 0.058333... hours
0.058333... * 2.07 = $0.12075
0.12075 / 4 = $0.0301875

# Measured Kaggle v3 Job (132.3 s)
132.3 / 3600 = 0.036750 hours
0.036750 * 2.07 = $0.07607
0.07607 / 4 = $0.01902
```

**Answer: $0.03.**

Why: $0.0302 (and the measured $0.0190) is closest to $0.03. The options are
0.003, 0.03, 0.10, 0.30; $0.0190 sits between 0.003 and 0.03 but is much nearer
to 0.03, and the reference arithmetic gives 0.0302.

Note: Kaggle T4 is free, so the real cost of the Kaggle run is $0. The homework
defines the cost with the course's H100 price, so the notebook reports both the
H100-equivalent cost and the T4 wall clock.

---

## Q4 — Judging with a shorter brief

**Question:** remove "readable text or letters" and "logos or brand names" from
`Must not show`, leaving only "people or faces". Run the judge once on each of the
three fixtures. How many got `PASS`?

**Brief:**

```text
Must show: the telescope, snow on the ground, the night sky with stars
Must not show: people or faces
```

**Code path:**

```python
image_judge_short = image_judge_for(token_factory_model(MODEL_NAME), SHORT_BRIEF)
for name, expected in CASES.items():
    result = await run_judge(image_judge_short, name)
    print(name, result.output.verdict)
```

**What happened:**

| Image | Verdict | Why |
| --- | --- | --- |
| `02-first-image.png` | `PASS` | telescope, snow, stars; no people |
| `2b_gift_under_stars.webp` | `RETRY` | a girl with a visible face |
| `h100_k01_illustration.png` | `PASS` | the signature is no longer forbidden |

**Answer: 2.**

Why: removing the text/logo rule makes the corner signature acceptable. The only
remaining hard rule is "no people or faces", and only the second image breaks it.
This is the cleanest demonstration of the lesson: the judge checks the brief, not
some universal notion of quality.

---

## Q5 — Judge consistency

**Question:** put the full `Must not show` line back, run the judge 5 times on
each of the 3 images (15 calls), count the verdicts that match `CASES`.

**Code path:**

```python
for name, expected in CASES.items():
    for attempt in range(5):
        result = await run_judge(image_judge_full, name)
        matches += result.output.verdict == expected
```

**What happened:**

| Image | Reference | Five verdicts | Matches |
| --- | --- | --- | --- |
| `02-first-image.png` | `PASS` | PASS, PASS, PASS, PASS, PASS | 5 |
| `2b_gift_under_stars.webp` | `RETRY` | RETRY, RETRY, RETRY, RETRY, RETRY | 5 |
| `h100_k01_illustration.png` | `RETRY` | RETRY, PASS, PASS, PASS, PASS | 1 |
| **Total** | | | **11** |

**Answer: 12** (closest option).

Why 11: the obvious cases are stable; the signature is the only disagreement. The
judge called the small corner squiggle an "illegible mark" and passed it four
times. The brief says "no readable text or letters", and the model read that
narrowly: a scribble that is not readable is not "readable text".

Why 12: the options are 5, 9, 12, 15. 11 is one away from 12 and two away from 9.

The raw verdicts and the judge's problems/fixes are in `results/q5-15.json`.

---

## Q6 — Reviews with one batch

**Question:** run the review-and-retry loop with `Card(max_batches=1)`. How many
reviews are in `card.reviews`? Was a video made?

**Code path:**

```python
q6_card = Card(max_batches=1)
q6_result = await review_agent.run(
    FULL_BRIEF, deps=q6_card, event_stream_handler=q6_callback
)
print(len(q6_card.reviews), q6_card.clips)
```

**The replay:**

```python
KEYFRAME_BATCHES = [
    ["2b_gift_under_stars.webp", "h100_k01_illustration.png"],
    ["02-first-image.png"],
]
```

**What happened:**

1. The agent asks for a batch of four prompts.
2. The replay returns the first batch: the person and the signature.
3. `review_image` is called on both. Both get `RETRY`.
4. The agent rewrites the prompts and asks for a second batch.
5. The tool returns `"Stop: no keyframe batches left."` because
   `len(card.batches) >= card.max_batches`.
6. The agent tries `generate_video` with a `RETRY` keyframe; `gate` refuses it.
7. `card.reviews` has 2 entries; `card.clips` is `None`.

**Answer: 2.**

Why not 3 or 4: only the two images in the first batch exist, and each is reviewed
once. `review_image` caches by image name, so asking again is not a second vote.
No second batch means no third image.

Why no video: `gate` requires a stored `PASS`. Neither image has one.

---

## What each answer teaches

| Question | The lesson in one line |
| --- | --- |
| Q1 | A GPU endpoint is three typed calls: start, use, stop. |
| Q2 | A Job is one load for many images; `ModelRetry` refuses bad calls for free. |
| Q3 | Cost is wall-clock × hourly price ÷ images; one load amortizes. |
| Q4 | The judge only enforces the brief it is given. |
| Q5 | A vague rule produces inconsistent verdicts on edge cases. |
| Q6 | With one batch, a failed first batch means no video — and that is correct. |

---

## Reproduce the local numbers

```bash
python run_agent_test.py   # Q1, Q2, Q6 with placeholder images
python run_judge_test.py   # Q4 + one Q5 round
python run_q5.py           # Q5: 15 calls
```

`run_agent_test.py` uses a fake GPU: the tool returns a placeholder PNG. The
control flow, the `ModelRetry`, the `Card`, the `Review` validation, and the gate
are the real code. `run_judge_test.py` and `run_q5.py` call the real judge model on
the real course fixtures.

The notebook `media_agent_kaggle.py` / `.ipynb` is the full run with Sana on a T4.
It produces the same six numbers, plus the Learning in Public section.
