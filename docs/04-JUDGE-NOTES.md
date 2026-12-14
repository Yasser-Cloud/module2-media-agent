# Judge notes — what it caught, what it missed, and why

The judge is the most interesting part of the homework because it fails in a very
human way: it does exactly what the brief says, including when the brief is too
vague.

This note collects the three experiments:

1. Q4 — the short brief (people only).
2. Q5 — 15 calls with the full brief.
3. Q6 — the replay with a brief that names signatures.

It closes with the Joy Bird finding and a brief-design checklist.

---

## The judge

A separate PydanticAI agent, same model as the generator, different instructions
and a typed output:

```python
class Review(BaseModel):
    verdict: Literal["PASS", "RETRY"]
    problems: list[str]
    fix: str

    @model_validator(mode="after")
    def retry_says_what_to_change(self):
        if self.verdict == "RETRY" and not (self.problems and self.fix.strip()):
            raise ValueError("A RETRY needs at least one problem and a fix for the prompt.")
        return self
```

The validator is doing real work: it rejects a lazy `RETRY` with no diagnosis. The
model has to say what is wrong and how to change the prompt.

The judge sees only two things:

```python
await agent.run(["Review this image.", BinaryContent(data=image_bytes, media_type=...)])
```

plus the brief in its system instructions. It does not see the generation prompt,
the seed, or the model name. That keeps it from rationalizing the generator's
choices.

---

## The fixtures

| Image | Reference | What is in it |
| --- | --- | --- |
| `02-first-image.png` | `PASS` | telescope on snow, starry sky, trees, presents; a tiny decorative squiggle in a corner |
| `2b_gift_under_stars.webp` | `RETRY` | a red-haired girl holding the telescope to her eye |
| `h100_k01_illustration.png` | `RETRY` | a telescope on snow, two large trees, a signature-like mark in the bottom-right corner |

The reference verdicts come from the course. They are the ground truth for Q5.

---

## Experiment 1 — Q4, the short brief

```text
Must show: the telescope, snow on the ground, the night sky with stars
Must not show: people or faces
```

| Image | Verdict | Matches reference? |
| --- | --- | --- |
| `02-first-image.png` | `PASS` | yes |
| `2b_gift_under_stars.webp` | `RETRY` | yes |
| `h100_k01_illustration.png` | `PASS` | **no** |

**2 PASS.**

The signature image now passes because the brief no longer forbids text or logos.
The judge is not being lenient; it is being literal. The only hard rule left is
"people or faces", and the signature is neither.

This is the intended lesson of Q4: remove a rule, and the behaviour changes
immediately. The judge has no memory of the previous brief.

---

## Experiment 2 — Q5, 15 calls with the full brief

```text
Must show: the telescope, snow on the ground, the night sky with stars
Must not show: people or faces, readable text or letters, logos or brand names
```

Five calls per image:

| Image | Reference | Verdicts | Matches |
| --- | --- | --- | --- |
| `02-first-image.png` | `PASS` | PASS ×5 | 5 |
| `2b_gift_under_stars.webp` | `RETRY` | RETRY ×5 | 5 |
| `h100_k01_illustration.png` | `RETRY` | RETRY, PASS, PASS, PASS, PASS | 1 |
| **Total** | | | **11 / 15** |

**Closest option: 12.**

The two unambiguous cases are perfectly stable. The signature is the only
disagreement, and it is not random: the judge sees the mark, calls it
"illegible", and passes it because the brief forbids *readable* text.

A representative `PASS` explanation from the run:

> "The only near-text mark is a tiny decorative squiggle signature in the
> lower-right corner; it is not legible and does not read as text, so it is
> acceptable — if you want to be strict, add 'no signature' to the prompt."

The judge is explicitly telling us how to fix the brief. That is a good failure:
it is visible, explainable, and fixable.

### Why the reference says RETRY

The course's reference verdict treats the signature as a violation. The full
brief in the homework does not name signatures. That mismatch is the whole point
of Q5: a judge can only be as consistent as the brief is precise. The reference
is stricter than the literal brief.

### Why 11 and not 12

The raw count is 11. The homework says to choose the closest option, and the
options are 5, 9, 12, 15. 12 is one away; 9 is two away. Hence 12.

---

## Experiment 3 — Q6, the replay brief

For the review-and-retry loop, the brief adds the missing rule:

```text
Must not show: people or faces, readable text or letters, logos or brand names,
signatures or watermarks
```

Now the signature image gets `RETRY` in the replay, and the loop behaves like the
lesson:

```text
batch 1: [2b_gift_under_stars.webp, h100_k01_illustration.png]
review 1: RETRY (person)
review 2: RETRY (signature + two trees)
batch 2: refused ("no keyframe batches left")
video: refused by gate (no PASS)
reviews: 2
clips: None
```

This is the difference between Q4/Q5 and Q6. Q4 and Q5 must keep the homework's
brief unchanged, because the questions are about that brief. Q6 is the loop, and
the loop is allowed to use a better brief — that is what the agent is supposed to
do with the judge's `fix`.

---

## The Joy Bird finding

The Learning in Public section uses the character from Homework 1:

```text
The Joy Bird is a small olive-green bulbul songbird with a cream-colored chest,
a tiny coral beak and a small brown leather satchel. It is perched on a blossoming
branch with pink blossoms, soft green leaves and petals in the air, in a warm
gouache children's-book style.
```

The brief's `Must show` was:

```text
Must show: the Joy Bird, the blossoming branch, pink blossoms, petals in the air
```

The judge reviewed the spring illustration three times: **PASS 3/3**. But the
little brown satchel is missing from the image. In one of the three reviews the
judge mentioned it as an optional extra:

> "Optional (not a Must-show item): the small brown leather satchel from the
> character description is missing — if you want it, add ... to the prompt."

The other two reviews did not mention it at all.

This is the same failure as the signature, but quieter: the satchel is in the
*idea*, not in `Must show`, so the judge is not required to check it. A `PASS`
means "matches the brief", not "matches the idea". If the satchel matters, it
must be in `Must show`.

### Why this is useful

A false `PASS` is more dangerous than a false `RETRY`:

- A false `RETRY` costs one more generation.
- A false `PASS` sends a flawed keyframe to the video step, which is the most
  expensive part of the pipeline.

The gate cannot catch this, because the gate only reads the judge's verdict. The
only fix is a better brief — or a second, specialised check.

---

## Brief design checklist

Use this when you write a brief for a judge:

1. **Put every required object in `Must show`.** Not just the subject: accessories,
   props, weather, time of day, style. The Joy Bird's satchel is the example.
2. **Name each forbidden thing explicitly.** "No text" is not enough; say "no
   readable text, letters, logos, brand names, signatures, initials, or
   watermarks". A signature is not always "readable text".
3. **Avoid vague qualifiers.** "Readable" gives the model an escape hatch. If you
   mean any mark, say any mark.
4. **Keep the brief short and visual.** One idea, one scene. Long briefs dilute
   attention.
5. **Test the judge on labelled fixtures.** Count matches over several runs; one
   run is an anecdote.
6. **Put hard guarantees in code.** The gate is the only thing that cannot be
   talked out of a `RETRY`.
7. **When the judge gives a `fix`, use it.** That is the loop: review → rewrite →
   regenerate, not review → argue.

---

## Reproduce

```bash
python run_judge_test.py   # Q4 + one full-brief round
python run_q5.py           # 15 calls, writes results/q5-15.json
```

The raw rows include `verdict`, `problems`, `fix`, and `tokens` for every call.
The notebook's Q4/Q5/Q6 sections do the same with the Sana run.
