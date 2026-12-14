"""Local run of Q1, Q2 and Q6 with fake GPU tools.

The GPU work is replaced by placeholder images so the agent control flow can be
tested without a GPU.  Q4/Q5 (the judge) run on the real fixtures.  The Kaggle
notebook uses the same agents and tools with Sana behind them.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))


def load_env(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


load_env(CODE / ".env")

from PIL import Image, ImageDraw  # noqa: E402
from pydantic import BaseModel, model_validator  # noqa: E402
from pydantic_ai import Agent, BinaryContent, ModelRetry, RunContext  # noqa: E402

from agent_utils import JUDGE_MODEL_NAME, MODEL_NAME, NamedCallback, token_factory_model  # noqa: E402

FIXTURES = next(
    (path for path in (CODE / "judge-fixtures", CODE / "ref" / "judge-fixtures") if path.is_dir()),
    CODE / "judge-fixtures",
)
OUT = CODE / "out" / "fake"
OUT.mkdir(parents=True, exist_ok=True)

IDEA = (
    "Leo's birthday card. Leo, 9, wished for a red bicycle. Show the bicycle with a big bow "
    "on its handlebars, on a green lawn on a sunny morning, with balloons tied to a fence "
    "behind it, in a whimsical children's-book style. "
    "No people, no faces, no text, no logos."
)
KEYFRAME_SIZE = (832, 480)
SANA_MODEL = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
MAX_OPTIONS = 4
H100_USD_PER_HOUR = 2.07

# ------------------------------------------------------------------ fake GPU


def placeholder(prompt: str, tag: str) -> str:
    color = tuple(int(hashlib.sha256(prompt.encode()).hexdigest()[i : i + 2], 16) for i in (0, 2, 4))
    image = Image.new("RGB", KEYFRAME_SIZE, color)
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 20, KEYFRAME_SIZE[0] - 20, KEYFRAME_SIZE[1] - 20), outline=(255, 255, 255), width=4)
    draw.text((40, 40), f"{tag}\n{prompt[:150]}", fill=(255, 255, 255))
    path = OUT / f"{tag}-{int(time.time() * 1000)}.png"
    image.save(path)
    return str(path)


endpoints = {}
running_since = {}
images = []
options = []
jobs = []


def start_endpoint(model: Literal["sana"]) -> str:
    """Start a GPU endpoint for the model and wait until it's ready."""
    if model not in endpoints:
        endpoints[model] = object()
        running_since[model] = time.monotonic()
    elif model not in running_since:
        running_since[model] = time.monotonic()
    return f"The {model} endpoint is ready"


def stop_endpoint(model: Literal["sana"]) -> str:
    """Stop the GPU endpoint for the model."""
    if model not in running_since:
        return f"The {model} endpoint isn't running"
    running_since.pop(model, None)
    return f"The {model} endpoint is stopped"


def running_endpoint(model: str):
    if model not in running_since:
        raise ModelRetry(f"The {model} endpoint isn't running. Call start_endpoint('{model}') first.")
    return endpoints[model]


def generate_image(prompt: str) -> str:
    """Generate an image with the sana endpoint, save it and return the path."""
    running_endpoint("sana")
    path = placeholder(prompt, "endpoint")
    images.append((path, prompt))
    return path


def generate_keyframe_options(prompts: list[str]) -> list[str]:
    """Generate one image per prompt with sana, all in one GPU Job, and return their paths."""
    if not 1 <= len(prompts) <= MAX_OPTIONS:
        raise ModelRetry(f"Send between 1 and {MAX_OPTIONS} prompts.")
    started = time.monotonic()
    paths = [placeholder(prompt, f"job{len(jobs)}") for prompt in prompts]
    jobs.append({"prompts": prompts, "seconds": 210.0})
    seconds = jobs[-1]["seconds"]
    options.extend(zip(paths, prompts, strict=True))
    print(f"JOB (fake): {len(paths)} images in {seconds:.1f}s")
    return paths


# ------------------------------------------------------------------ Q1
async def q1() -> dict:
    media_instructions = """
You make the keyframe for an animated birthday card, based on the idea the user gives you.

You run the image model on a GPU endpoint. It costs money while it runs.
Start the sana endpoint, generate the image and stop the endpoint
as soon as you have it.

Answer with the path of the keyframe.
""".strip()
    agent = Agent(
        name="media_agent",
        model=token_factory_model(MODEL_NAME),
        tools=[start_endpoint, stop_endpoint, generate_image],
        instructions=media_instructions,
    )
    callback = NamedCallback(agent)
    try:
        result = await agent.run(IDEA, event_stream_handler=callback)
    finally:
        for model in list(running_since):
            stop_endpoint(model)
    print("Q1 output:", result.output)
    return {"tool_calls": len(callback.calls), "calls": callback.calls, "output": str(result.output)}


# ------------------------------------------------------------------ Q2
async def q2() -> dict:
    job_instructions = """
You make keyframe options for an animated birthday card, based on the idea the user gives you.

Write 6 different prompts for the idea and generate them with one call to
generate_keyframe_options. The call runs a GPU Job that takes several minutes
and costs money: call it only once.

Answer with the paths it returned.
""".strip()
    agent = Agent(
        name="job_agent",
        model=token_factory_model(MODEL_NAME),
        tools=[generate_keyframe_options],
        output_type=list[str],
        instructions=job_instructions,
    )
    callback = NamedCallback(agent)
    start = time.monotonic()
    result = await agent.run(IDEA, event_stream_handler=callback)
    elapsed = time.monotonic() - start
    print("Q2 output:", result.output)
    seconds = jobs[-1]["seconds"] if jobs else 0.0
    paths = [path for path, _ in options]
    cost_per_image = seconds / 3600 * H100_USD_PER_HOUR / len(paths) if paths else 0.0
    return {
        "tool_calls": len(callback.calls),
        "calls": callback.calls,
        "images": len(paths),
        "paths": paths,
        "job_seconds": seconds,
        "cost_per_image": cost_per_image,
        "elapsed": elapsed,
        "output": [str(x) for x in result.output],
    }


# ------------------------------------------------------------------ Q6 replay
class Review(BaseModel):
    verdict: Literal["PASS", "RETRY"]
    problems: list[str]
    fix: str

    @model_validator(mode="after")
    def retry_says_what_to_change(self):
        if self.verdict == "RETRY" and not (self.problems and self.fix.strip()):
            raise ValueError("A RETRY needs at least one problem and a fix for the prompt.")
        return self


BRIEF = """
Idea: Emma's Christmas card. Emma, 7, wished for a telescope: the telescope on snow under
a starry night sky, with a small decorated Christmas tree and wrapped presents,
in a whimsical children's-book style

Must show: the telescope, snow on the ground, the night sky with stars
Must not show: people or faces, readable text or letters, logos or brand names, signatures or watermarks
""".strip()

IMAGE_JUDGE = f"""
You review keyframes for an animated Christmas card. Compare the image with the brief:

{BRIEF}

PASS only if everything in "Must show" is clearly visible and nothing
from "Must not show" is in the image. Otherwise RETRY: list the problems
and say how to change the image prompt to fix them.
""".strip()


def image_judge_for(model) -> Agent:
    return Agent(model=model, name="image_judge", output_type=Review, instructions=IMAGE_JUDGE)


def image_content(path: Path) -> BinaryContent:
    return BinaryContent(data=path.read_bytes(), media_type=f"image/{path.suffix[1:]}")


async def judge(agent: Agent, image: Path, **kwargs):
    return await agent.run(["Review this image.", image_content(image)], **kwargs)


KEYFRAME_BATCHES = [
    ["2b_gift_under_stars.webp", "h100_k01_illustration.png"],
    ["02-first-image.png"],
]
CLIP = "h100_k01_clip.mp4"


@dataclass
class Card:
    max_options: int = 4
    max_batches: int = 2
    batches: dict[tuple, list[str]] = field(default_factory=dict)
    reviews: dict[str, Review] = field(default_factory=dict)
    clips: list[str] | None = None

    def options(self) -> list[str]:
        return [name for batch in self.batches.values() for name in batch]


def generate_keyframe_options_replay(ctx: RunContext[Card], prompts: list[str]) -> list[str] | str:
    """Generate one image per prompt as keyframe options for the card, and return their file names."""
    card = ctx.deps
    if not 1 <= len(prompts) <= card.max_options:
        raise ModelRetry(f"Send between 1 and {card.max_options} prompts.")
    key = tuple(prompts)
    if key in card.batches:
        return card.batches[key]
    if len(card.batches) >= card.max_batches:
        return "Stop: no keyframe batches left. Make the video from a keyframe that got PASS, or tell the user none did."
    card.batches[key] = KEYFRAME_BATCHES[len(card.batches) % len(KEYFRAME_BATCHES)]
    return card.batches[key]


async def review_image(ctx: RunContext[Card], image: str) -> Review:
    """Check a keyframe option against the brief before making a video from it."""
    card = ctx.deps
    if image not in card.options():
        raise ModelRetry("Pass one of the file names generate_keyframe_options returned.")
    if image not in card.reviews:
        card.reviews[image] = (await judge(image_judge, FIXTURES / image, usage=ctx.usage)).output
    return card.reviews[image]


def gate(card: Card, keyframe: str) -> str | None:
    if card.clips is not None:
        return "This card already has its video. Tell the user its name and stop."
    if keyframe not in card.options():
        return f"{keyframe} isn't one of this card's keyframe options."
    review = card.reviews.get(keyframe)
    if review is None:
        return f"{keyframe} hasn't been reviewed. Check it with review_image first."
    if review.verdict != "PASS":
        return f"{keyframe} got RETRY: {'; '.join(review.problems)}. Fix for the prompt: {review.fix}"
    return None


def generate_video(ctx: RunContext[Card], prompt: str, keyframe: str) -> str:
    """Make a 5-second clip from a keyframe that got PASS from review_image, and return the clip's name."""
    card = ctx.deps
    refusal = gate(card, keyframe)
    if refusal:
        raise ModelRetry(refusal)
    card.clips = [CLIP]
    return CLIP


media_instructions = """
You make an animated Christmas card from the brief the user gives you.

1. Write 4 different prompts for the keyframe and generate them with one call
   to generate_keyframe_options.
2. Check every option with review_image.
3. If no option got PASS, call generate_keyframe_options once more, with prompts
   changed by the reviews' fix, and check the new options with review_image.
4. If an option got PASS, call generate_video once, with that keyframe and a prompt
   that says what moves: a slow camera drift, softly falling snow, twinkling lights.
   No people, no faces, no text.
5. Tell the user the clip's name and which keyframe passed. Nobody reviewed the clip
   itself, so don't say the clip is good.
6. If no option got PASS, tell the user why there is no video.
""".strip()

image_judge = image_judge_for(token_factory_model(JUDGE_MODEL_NAME))

media_agent = Agent(
    name="media_agent",
    model=token_factory_model(MODEL_NAME),
    deps_type=Card,
    tools=[generate_keyframe_options_replay, review_image, generate_video],
    instructions=media_instructions,
)


async def q6() -> dict:
    card = Card(max_batches=1)
    callback = NamedCallback(media_agent)
    result = await media_agent.run(BRIEF, deps=card, event_stream_handler=callback)
    print("Q6 output:", result.output)
    return {
        "tool_calls": len(callback.calls),
        "calls": callback.calls,
        "reviews": {name: review.model_dump() for name, review in card.reviews.items()},
        "review_count": len(card.reviews),
        "clips": card.clips,
        "output": str(result.output),
    }


async def main() -> None:
    results = {}
    print("=" * 30, "Q1")
    results["Q1"] = await q1()
    print("=" * 30, "Q2")
    results["Q2"] = await q2()
    print("=" * 30, "Q6")
    results["Q6"] = await q6()
    out = CODE / "out" / "local-answers.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=" * 30)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("calls", "paths", "output", "reviews")} for k, v in results.items()}, indent=2, ensure_ascii=False))
    print("saved", out)


if __name__ == "__main__":
    asyncio.run(main())
