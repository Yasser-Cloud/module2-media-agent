# Architecture

The notebook is one file, but it has five layers. Each layer can be tested on its
own, and only the bottom one needs a GPU.

```text
┌────────────────────────────────────────────────────────────────────┐
│ 1. Idea / brief                                                    │
│    Leo's birthday card  ·  Emma's Christmas card  ·  The Joy Bird  │
└──────────────────────────────┬─────────────────────────────────────┘
                               │ plain text
┌──────────────────────────────▼─────────────────────────────────────┐
│ 2. LLM agents (PydanticAI)                                         │
│    media_agent  ·  job_agent  ·  review_agent  ·  image_judge      │
└──────────────────────────────┬─────────────────────────────────────┘
                               │ typed tool calls
┌──────────────────────────────▼─────────────────────────────────────┐
│ 3. Tools                                                           │
│    start_endpoint · generate_image · stop_endpoint                 │
│    generate_keyframe_options · review_image · generate_video       │
└──────────────────────────────┬─────────────────────────────────────┘
                               │ Python
┌──────────────────────────────▼─────────────────────────────────────┐
│ 4. GPU / replay                                                    │
│    Sana 1600M on T4  ·  or the three course fixtures               │
└──────────────────────────────┬─────────────────────────────────────┘
                               │ Review objects
┌──────────────────────────────▼─────────────────────────────────────┐
│ 5. Code gate                                                       │
│    gate(card, keyframe) -> refusal string | None                   │
└────────────────────────────────────────────────────────────────────┘
```

The important inversion: the LLM never owns the GPU and never decides whether a
keyframe is good enough. It asks the tools; the tools and the gate decide.

---

## 1. LLM layer

`agent_utils.py` builds one OpenAI-compatible model:

```python
def openai_model(model_name: str | None = None):
    base_url, api_key = llm_settings()
    return OpenAIChatModel(
        model_name=model_name or MODEL_NAME,
        provider=OpenAIProvider(base_url=base_url, api_key=api_key),
    )
```

The course helper name `token_factory_model()` is kept, so the lesson code reads
the same even though it points at TokenRouter instead of Nebius Token Factory.

`NamedCallback` is the observability layer: it subscribes to PydanticAI's
`FunctionToolCallEvent`, prints every call, and stores `(tool_name, args)` in
`self.calls`. That list is what Q1 and Q2 count.

```python
class NamedCallback:
    async def print_function_calls(self, ctx, event):
        if isinstance(event, FunctionToolCallEvent):
            self.calls.append((event.part.tool_name, event.part.args))
            print(f"TOOL CALL ({self.agent_name}): ...")
```

The model used for every agent is `deepseek/deepseek-v4.1-flash-1017-free` on
TokenRouter. It supports vision and tool calls at a $0 balance. The judge is the
same model, but a separate agent instance with a different system prompt and a
typed output.

---

## 2. GPU layer — the fake Endpoint

The course calls Nebius Serverless Endpoints. The Kaggle version keeps the same
tool signatures and changes only the body:

| Tool | Course | This notebook |
| --- | --- | --- |
| `start_endpoint("sana")` | create/wake an Endpoint | `load_pipeline()` |
| `generate_image(prompt)` | HTTP call to the Endpoint | one `SanaPipeline(...)` call |
| `stop_endpoint("sana")` | stop/delete the Endpoint | drop `pipe`, `gc.collect()`, `cuda.empty_cache()` |

`load_pipeline()` is lazy and idempotent: the first call downloads the weights and
loads Sana; later calls reuse `pipe`. `stop_endpoint()` sets `pipe = None`, so the
next `start_endpoint()` loads again. That mirrors the cost model: an Endpoint that
is stopped is not billing.

### T4 details

- Transformer in `float16` (T4 has no reliable bf16).
- Text encoder and VAE forced to `float32`.
- `enable_model_cpu_offload()` to fit the model on 16 GB.
- `832×480`, 20 steps, guidance 4.5, seed 7 — unchanged from `gen.py`.
- `torch.cuda.synchronize()` before saving, so the wall clock includes the work.

---

## 3. Job layer

`generate_keyframe_options(prompts)` is the Job:

```python
if not 1 <= len(prompts) <= MAX_OPTIONS:
    raise ModelRetry(...)          # the agent gets a chance to fix the call

started = time.monotonic()
start_endpoint("sana")             # one load
try:
    for prompt in prompts:
        sana_image(prompt, ...)     # N images
finally:
    stop_endpoint("sana")          # even on failure
seconds = time.monotonic() - started
```

It records three things:

- `jobs`: one dict per Job (`name`, `prompts`, `seconds`)
- `job_seconds`: the wall clock of each Job
- `options`: `(path, prompt)` for every image, which Q2 and Q6 use

The `finally` is the cost guarantee. The agent can crash, the model can time out,
the loop can raise; the endpoint is still stopped.

---

## 4. Judge layer

The judge is a separate PydanticAI agent with a typed output:

```python
class Review(BaseModel):
    verdict: Literal["PASS", "RETRY"]
    problems: list[str]
    fix: str

    @model_validator(mode="after")
    def retry_says_what_to_change(self):
        if self.verdict == "RETRY" and not (self.problems and self.fix.strip()):
            raise ValueError(...)
```

The validator is the difference between a useful review and "looks bad, try
again". A `RETRY` must name a problem and a prompt change.

`judge()` sends two content parts:

```python
await agent.run(["Review this image.", BinaryContent(data=path.read_bytes(),
                                                    media_type="image/png")])
```

The brief is injected into the system instructions:

```text
PASS only if everything in "Must show" is clearly visible and nothing
from "Must not show" is in the image. Otherwise RETRY: list the problems
and say how to change the image prompt to fix them.
```

The judge does not see the generation prompt, the seed, or the model. It only sees
the image and the brief. That is deliberate: it cannot be biased by knowing what
the generator was asked to do.

---

## 5. Card and gate

`Card` is the state of one card:

```python
@dataclass
class Card:
    max_options: int = 4
    max_batches: int = 2
    batches: dict[tuple, list[str]] = field(default_factory=dict)
    reviews: dict[str, Review] = field(default_factory=dict)
    clips: list[str] | None = None
```

- `batches` keys are the prompt tuples, so repeating the same batch returns the
  cached paths instead of starting another GPU Job.
- `reviews` caches one review per image. Asking again does not create a second
  vote (`if image not in card.reviews`).
- `clips` is `None` until a video is made.

`gate` is pure code:

```python
def gate(card: Card, keyframe: str) -> str | None:
    if card.clips is not None:
        return "This card already has its video..."
    if keyframe not in card.options():
        return f"{keyframe} isn't one of this card's keyframe options."
    review = card.reviews.get(keyframe)
    if review is None:
        return f"{keyframe} hasn't been reviewed..."
    if review.verdict != "PASS":
        return f"{keyframe} got RETRY: ..."
    return None
```

`generate_video` calls `gate` first and raises `ModelRetry(refusal)` if it returns
a string. No prompt, no jailbreak, and no clever agent can skip it: the only way
to `card.clips = [CLIP]` is a `PASS` already stored in `card.reviews`.

This is the lesson's core. A prompt is a request; a gate is a guarantee.

---

## Sequence — Q1 (Endpoint)

```text
user ── IDEA ──▶ media_agent
                    │
                    ├─ start_endpoint("sana") ──▶ load_pipeline() ──▶ T4
                    ├─ generate_image(prompt) ──▶ sana_image() ──▶ PNG
                    └─ stop_endpoint("sana") ──▶ pipe=None, empty_cache()
                    │
user ◀── path ──────┘
finally: stop_endpoints()   # even if the agent raised
```

Three tool calls. One load. One image. One stop.

## Sequence — Q2 / Q3 (Job)

```text
user ── IDEA ──▶ job_agent
                    │
                    ├─ generate_keyframe_options(6 prompts)
                    │     └─ ModelRetry("Send between 1 and 4 prompts.")
                    │
                    ├─ generate_keyframe_options(4 prompts)
                    │     ├─ start_endpoint ──▶ load once
                    │     ├─ image 0..3
                    │     ├─ stop_endpoint
                    │     └─ seconds = wall clock
                    │
user ◀── 4 paths ───┘

Q3: cost = seconds / 3600 * 2.07 / 4
```

The first call never starts a Job. `ModelRetry` is raised before `start_endpoint`,
so the failed call costs $0.

## Sequence — Q6 (one batch)

```text
brief ──▶ review_agent
             │
             ├─ generate_keyframe_options_replay(4 prompts)
             │     └─ batch 1: [person image, signature image]
             │
             ├─ review_image(person)    ──▶ RETRY
             ├─ review_image(signature) ──▶ RETRY
             │
             ├─ generate_keyframe_options_replay(fixed 4 prompts)
             │     └─ "Stop: no keyframe batches left."
             │
             └─ generate_video(...)
                   └─ gate(...) ──▶ "got RETRY: ..."
                      ModelRetry, no clip

card.reviews = 2
card.clips   = None
```

`Card(max_batches=1)` is the only change from the lesson. The replay tool has two
batches defined, but the card refuses the second one. That is why the answer is
2, not 3 or 4.

---

## Data model

```text
Review
├── verdict: "PASS" | "RETRY"
├── problems: list[str]
└── fix: str

Card
├── max_options: 4
├── max_batches: 1 or 2
├── batches: { (prompt, ...): [image, ...] }
├── reviews: { image: Review }
└── clips: list[str] | None
```

The judge returns a `Review`; the card stores it; the gate reads it. No layer
mutates another layer's data behind its back.

---

## Code map

| Lines in `media_agent_kaggle.py` | What |
| --- | --- |
| 46–75 | imports and work dirs |
| 81–134 | env: Kaggle Secrets → private dataset → local `.env` |
| 136–178 | fixtures download/copy |
| 180–245 | model factory, gallery, `NamedCallback` |
| 249–384 | Sana constants, `load_pipeline`, `start/stop`, `sana_image` |
| 386–421 | Q1 |
| 423–495 | Q2 + Job tool |
| 497–509 | Q3 |
| 511–585 | judge, `Review`, fixtures, `CASES` |
| 587–609 | Q4 |
| 611–634 | Q5 |
| 636–760 | Q6: `Card`, replay, `review_image`, `gate`, `generate_video` |
| 762–844 | Learning in Public: The Joy Bird |
| 846–934 | answers, `results.json`, `answers.md`, zip |
| 936–946 | cleanup |

---

## Failure modes and what catches them

| Failure | Caught by |
| --- | --- |
| Agent forgets to stop the Endpoint | `finally: stop_endpoints()` + cleanup cell |
| Agent asks for too many prompts | `ModelRetry` before the Job starts |
| Agent tries a second batch with `max_batches=1` | replay tool returns "no batches left" |
| Agent tries a video from a `RETRY` image | `gate` + `ModelRetry` |
| Judge passes a signature | brief fix: name signatures explicitly |
| Judge contradicts itself | 15-call consistency test (Q5) |
| OOM on T4 | fp16 transformer, fp32 text encoder/VAE, CPU offload |
| Free model quota | DeepSeek fallback; GLM probe documented |
| No Nebius promo | Kaggle T4 backend with the same tool signatures |

---

## Why this design survives a model swap

The LLM is the least stable part: routes change, quotas run out, models get
deprecated. The architecture keeps it at the edge:

- The tools are plain Python, testable without an LLM.
- The judge is a typed schema, not free text.
- The gate is a pure function.
- The replay fixtures make the whole loop testable without a GPU.

Swap DeepSeek for GLM, Claude, or a local model and the control flow does not
change. Only `lesson_model()` and `token_factory_model()` change.
