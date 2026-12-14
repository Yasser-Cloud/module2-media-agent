# %% [markdown]
# # Module 2 — Media Agent (Homework 2)
#
# **A GPU as a typed tool, a Job-like batch, and a judge in the loop.**
#
# The course runs this on Nebius Serverless Endpoints and Jobs. This cohort account never
# received the Nebius GPU promo, so this notebook keeps the same control flow and the same
# typed tools but runs the GPU work on Kaggle's free T4:
#
# | Course (2.3 / 2.4) | This notebook |
# | --- | --- |
# | `start_endpoint` creates a Sana Endpoint | loads the Sana 1600M pipeline on the T4 |
# | `generate_image` calls the Endpoint | runs one Sana generation |
# | `stop_endpoint` stops the Endpoint | drops the pipeline and empties the CUDA cache |
# | `generate_keyframe_options` starts a spot H100 Job | one Sana load, N images, one wall-clock measurement |
# | judge + `Card` replay | unchanged, on the real course fixtures |
#
# Sana 1600M, 832×480, seed 7 and 20 steps stay as the homework asks. Q3 still uses the
# course's H100 spot price ($2.07/h) so the answer is comparable; Kaggle T4 timing is
# reported separately.
#
# **Before running:** add `LLM_API_KEY` to Kaggle Secrets (Add-ons → Secrets), or attach a
# private dataset containing an `env` file. The key is never printed or written to the outputs.

# %%
# Kaggle already has torch. These are the versions that worked for Sana on T4.
import subprocess
import sys

PACKAGES = [
    "diffusers==0.39.0",
    "transformers==5.13.1",
    "accelerate==1.14.0",
    "sentencepiece==0.2.1",
    "pydantic-ai-slim[openai]",
    "python-dotenv",
]
print("installing:", " ".join(PACKAGES), flush=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *PACKAGES],
    check=True,
)
print("installed", flush=True)

# %%
import asyncio
import base64
import gc
import html
import json
import os
import random
import shutil
import string
import time
import traceback
import urllib.request
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

WORK = Path("/kaggle/working") if Path("/kaggle").exists() else Path.cwd()
OUT = WORK / "out"
FIXTURES = WORK / "judge-fixtures"
OUT.mkdir(parents=True, exist_ok=True)
FIXTURES.mkdir(parents=True, exist_ok=True)

if Path("/kaggle").exists():
    os.environ.setdefault("HF_HOME", "/kaggle/temp/hf")
else:
    os.environ.setdefault("HF_HOME", str(WORK / "hf"))
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
print("work dir:", WORK)
print("python:", sys.version.split()[0])


def apply_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())
    print("settings from:", path)


# 1) Kaggle Secrets (recommended)
try:
    from kaggle_secrets import UserSecretsClient

    client = UserSecretsClient()
    for name in ("LLM_API_KEY", "LLM_BASE_URL", "AGENT_MODEL", "JUDGE_MODEL"):
        try:
            value = client.get_secret(name)
        except Exception:
            continue
        if value:
            os.environ[name] = value
    print("Kaggle Secrets: checked")
except Exception as exc:  # noqa: BLE001 - local run or no secrets
    print("Kaggle Secrets: not available", type(exc).__name__)

# 2) A private dataset with an `env` file (no secret in the notebook source).
#    Kaggle has more than one mount layout (`/kaggle/input/<slug>/env` and
#    `/kaggle/input/datasets/<owner>/<slug>/env`), so search the whole tree.
input_root = Path("/kaggle/input")
found_env = False
if input_root.is_dir():
    try:
        for env_path in sorted(input_root.rglob("*")):
            if not env_path.is_file():
                continue
            if env_path.name == "env" or env_path.name == ".env" or env_path.name.endswith(".env"):
                apply_env_file(env_path)
                found_env = True
    except OSError as exc:  # noqa: BLE001 - never fail the run on a mount listing
        print("env search warning:", type(exc).__name__)
    if not found_env:
        seen = sorted(
            str(p.relative_to(input_root))
            for p in input_root.rglob("*")
            if p.is_file()
        )[:20]
        print("no env file under", input_root, "- files seen:", seen)

# 3) A local .env for a non-Kaggle run
for candidate in (Path.cwd() / ".env", Path.cwd() / "module2" / ".env", WORK / ".env"):
    apply_env_file(candidate)

# Accept either naming style, so the same .env works locally and on Kaggle.
if not os.environ.get("LLM_API_KEY") and os.environ.get("TOKENROUTER_API_KEY"):
    os.environ["LLM_API_KEY"] = os.environ["TOKENROUTER_API_KEY"]
if not os.environ.get("LLM_BASE_URL") and os.environ.get("TOKENROUTER_BASE_URL"):
    os.environ["LLM_BASE_URL"] = os.environ["TOKENROUTER_BASE_URL"]
os.environ.setdefault("LLM_BASE_URL", "https://api.tokenrouter.com/v1")
os.environ.setdefault("AGENT_MODEL", "deepseek/deepseek-v4.1-flash-1017-free")
os.environ.setdefault("JUDGE_MODEL", os.environ["AGENT_MODEL"])

MODEL_NAME = os.environ["AGENT_MODEL"]
JUDGE_MODEL_NAME = os.environ["JUDGE_MODEL"]
print("LLM endpoint:", os.environ["LLM_BASE_URL"])
print("agent model:", MODEL_NAME)
print("judge model:", JUDGE_MODEL_NAME)
if not os.environ.get("LLM_API_KEY"):
    raise RuntimeError(
        "No LLM key. Add LLM_API_KEY to Kaggle Secrets, or attach a private dataset with an `env` file."
    )

# %%
# The course fixtures: three labelled images and the replay clip.
GITHUB = (
    "https://raw.githubusercontent.com/DataTalksClub/"
    "production-ai-agents-for-media-generation/main/"
    "02-multi-agent-media-workflows/assets/judge-fixtures"
)
FIXTURE_NAMES = [
    "02-first-image.png",
    "2b_gift_under_stars.webp",
    "h100_k01_illustration.png",
    "h100_k01_clip.mp4",
]


def fetch_fixture(name: str) -> Path:
    target = FIXTURES / name
    if target.is_file() and target.stat().st_size > 1000:
        return target
    matches = [
        *Path("/kaggle/input").glob(f"*/judge-fixtures/{name}"),
        *Path("/kaggle/input").glob(f"*/{name}"),
    ]
    if matches:
        shutil.copy2(matches[0], target)
        print("copied", name)
        return target
    last_error = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(f"{GITHUB}/{name}", timeout=90) as response:
                target.write_bytes(response.read())
            print("downloaded", name, target.stat().st_size, "bytes")
            return target
        except Exception as exc:  # noqa: BLE001 - retry
            last_error = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"could not fetch {name}: {last_error}")


for fixture in FIXTURE_NAMES:
    fetch_fixture(fixture)
print("fixtures ready:", sorted(p.name for p in FIXTURES.iterdir()))

# %%
# The agent helpers from 2.2, provider-agnostic: any OpenAI-compatible endpoint.
from pydantic_ai import Agent, BinaryContent, ModelRetry, RunContext
from pydantic_ai.messages import FunctionToolCallEvent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider


def openai_model(model_name: str):
    return OpenAIChatModel(
        model_name=model_name,
        provider=OpenAIProvider(
            base_url=os.environ["LLM_BASE_URL"].rstrip("/"),
            api_key=os.environ["LLM_API_KEY"],
        ),
    )


def token_factory_model(model_name: str):
    """The course helper's name; here it points at the configured endpoint."""
    return openai_model(model_name)


def lesson_model():
    return openai_model(MODEL_NAME)


def show_gallery(items, width: int = 240):
    from IPython.display import HTML

    cells = []
    for path, caption in items:
        path = Path(path)
        mime = "image/webp" if path.suffix == ".webp" else "image/png"
        data = base64.b64encode(path.read_bytes()).decode()
        cells.append(
            f'<figure style="margin:4px;width:{width}px">'
            f'<img src="data:{mime};base64,{data}" style="width:100%">'
            f'<figcaption style="font-size:12px;white-space:pre-line">{html.escape(caption)}</figcaption></figure>'
        )
    return HTML(f'<div style="display:flex;flex-wrap:wrap">{"".join(cells)}</div>')


class NamedCallback:
    """Print every tool call, and keep them so the answers can count them."""

    def __init__(self, agent):
        self.agent_name = agent.name
        self.calls = []

    async def print_function_calls(self, ctx, event):
        if hasattr(event, "__aiter__"):
            async for sub in event:
                await self.print_function_calls(ctx, sub)
            return
        if isinstance(event, FunctionToolCallEvent):
            tool_name = event.part.tool_name
            args = event.part.args
            self.calls.append((tool_name, args))
            print(f"TOOL CALL ({self.agent_name}): {tool_name}({args})")

    async def __call__(self, ctx, event):
        return await self.print_function_calls(ctx, event)


print("agent helpers ready")

# %%
# The "Endpoint": load Sana on the T4, generate, then drop it.
MODEL_ID = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
REVISION = "ac0da2ff55fbe434795be0dce883042e4d49e2fc"
VARIANT = "fp16"
KEYFRAME_SIZE = (832, 480)  # the video's shape, as in gen.py
STEPS = 20
GUIDANCE = 4.5
SEED = 7  # unchanged from gen.py
FP32_IGNORE = [
    "transformer/diffusion_pytorch_model.safetensors",
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
    "text_encoder/model.safetensors",
    "text_encoder/model-00001-of-00002.safetensors",
    "text_encoder/model-00002-of-00002.safetensors",
    "vae/diffusion_pytorch_model.safetensors",
]

pipe = None
endpoints = {}
running_since = {}
images = []  # (path, prompt) from the Endpoint tool


def ensure_weights() -> str:
    from huggingface_hub import snapshot_download

    cache = Path(os.environ["HF_HOME"]) / "hub"
    return snapshot_download(
        repo_id=MODEL_ID,
        revision=REVISION,
        cache_dir=str(cache),
        max_workers=8,
        ignore_patterns=FP32_IGNORE,
    )


def load_pipeline():
    """Load Sana 1600M fp16. T4 has no bf16, so the text encoder and VAE stay fp32."""
    global pipe
    if pipe is not None:
        return pipe
    import torch
    from diffusers import SanaPipeline

    ensure_weights()
    started = time.monotonic()
    loaded = SanaPipeline.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        variant=VARIANT,
        torch_dtype=torch.float16,
    )
    loaded.text_encoder.to(torch.float32)
    loaded.vae.to(torch.float32)
    loaded.enable_model_cpu_offload()
    loaded.set_progress_bar_config(disable=True)
    pipe = loaded
    elapsed = time.monotonic() - started
    print(f"pipeline loaded in {elapsed:.1f}s on {torch.cuda.get_device_name(0)}")
    return pipe


def start_endpoint(model: Literal["sana"]) -> str:
    """
    Start a GPU endpoint for the model and wait until it's ready.
    sana generates images. It takes a minute or two. A running endpoint is reused.
    """
    endpoints.setdefault(model, model)
    if model not in running_since:
        load_pipeline()
        running_since[model] = time.monotonic()
    return f"The {model} endpoint is ready"


def stop_endpoint(model: Literal["sana"]) -> str:
    """
    Stop the GPU endpoint for the model. Call it as soon as you don't need that model.
    start_endpoint starts it again.
    """
    global pipe
    if model not in running_since:
        return f"The {model} endpoint isn't running"
    pipe = None
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass
    running_since.pop(model, None)
    return f"The {model} endpoint is stopped"


def stop_endpoints() -> None:
    for model in list(running_since):
        stop_endpoint(model)


def running_endpoint(model: str):
    if model not in running_since:
        raise ModelRetry(f"The {model} endpoint isn't running. Call start_endpoint('{model}') first.")
    return endpoints[model]


def sana_image(prompt: str, path: Path) -> str:
    """One Sana generation, saved to path."""
    import torch

    loaded = load_pipeline()
    generator = torch.Generator(device="cuda").manual_seed(SEED)
    result = loaded(
        prompt=prompt,
        width=KEYFRAME_SIZE[0],
        height=KEYFRAME_SIZE[1],
        num_inference_steps=STEPS,
        guidance_scale=GUIDANCE,
        generator=generator,
    )
    torch.cuda.synchronize()
    path.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(path)
    return str(path)


def generate_image(prompt: str) -> str:
    """Generate an image with the sana endpoint, save it and return the path."""
    running_endpoint("sana")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = OUT / "quickstart" / f"sana_{stamp}.png"
    sana_image(prompt, path)
    images.append((str(path), prompt))
    return str(path)


print("sana endpoint tools ready")

# %%
# Q1. The media agent from section 1 of 2.3, with Leo's idea.
IDEA = (
    "Leo's birthday card. Leo, 9, wished for a red bicycle. Show the bicycle with a big bow "
    "on its handlebars, on a green lawn on a sunny morning, with balloons tied to a fence "
    "behind it, in a whimsical children's-book style. "
    "No people, no faces, no text, no logos."
)

media_instructions = """
You make the keyframe for an animated birthday card, based on the idea the user gives you.

You run the image model on a GPU endpoint. It costs money while it runs.
Start the sana endpoint, generate the image and stop the endpoint
as soon as you have it.

Answer with the path of the keyframe.
""".strip()

media_agent = Agent(
    name="media_agent",
    model=lesson_model(),
    tools=[start_endpoint, stop_endpoint, generate_image],
    instructions=media_instructions,
)

q1_callback = NamedCallback(media_agent)
try:
    q1_result = await media_agent.run(IDEA, event_stream_handler=q1_callback)
finally:
    stop_endpoints()  # whatever happens to the agent, our code stops its Endpoints

q1_tool_calls = len(q1_callback.calls)
print("\nQ1 output:", q1_result.output)
print("Q1 tool calls:", q1_tool_calls)
show_gallery(images)

# %%
# The "Job": one Sana load, several prompts, one wall-clock measurement.
MAX_OPTIONS = 4
jobs = []  # every Job this run created
options = []  # (path, prompt) of every keyframe option the Jobs made
job_seconds = []


def generate_keyframe_options(prompts: list[str]) -> list[str]:
    """
    Generate one image per prompt with sana, all in one GPU Job, and return their paths.
    Send 2 to 4 different prompts for the same idea.
    The Job starts a GPU, loads the model once, makes the images and stops by itself.
    It takes a few minutes.
    """
    if not 1 <= len(prompts) <= MAX_OPTIONS:
        raise ModelRetry(f"Send between 1 and {MAX_OPTIONS} prompts.")

    name = f"images-{datetime.now():%Y%m%d-%H%M%S-%f}"
    local = OUT / "jobs" / name
    local.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    start_endpoint("sana")
    try:
        for index, prompt in enumerate(prompts):
            sana_image(prompt, local / f"image-{index}.png")
    finally:
        stop_endpoint("sana")  # the Job stops by itself, even after a failure
    seconds = time.monotonic() - started

    jobs.append({"name": name, "prompts": prompts, "seconds": seconds})
    job_seconds.append(seconds)
    paths = [str(local / f"image-{index}.png") for index in range(len(prompts))]
    options.extend(zip(paths, prompts, strict=True))
    print(f"JOB: {len(paths)} images in {seconds:.1f}s ({seconds / len(paths):.1f}s/image)")
    return paths


print("sana job tool ready, MAX_OPTIONS =", MAX_OPTIONS)

# %%
# Q2. Ask for six prompts: the tool refuses the first call, so the Job makes four images.
job_instructions = """
You make keyframe options for an animated birthday card, based on the idea the user gives you.

Write 6 different prompts for the idea and generate them with one call to
generate_keyframe_options. The call runs a GPU Job that takes several minutes
and costs money: call it only once.

Answer with the paths it returned.
""".strip()

job_agent = Agent(
    name="job_agent",
    model=lesson_model(),
    tools=[generate_keyframe_options],
    output_type=list[str],
    instructions=job_instructions,
)

q2_callback = NamedCallback(job_agent)
try:
    q2_result = await job_agent.run(IDEA, event_stream_handler=q2_callback)
finally:
    stop_endpoints()

q2_images = len(options)
q2_tool_calls = len(q2_callback.calls)
print("\nQ2 output:", q2_result.output)
print("Q2 tool calls:", q2_tool_calls)
print("Q2 images:", q2_images)
show_gallery(options)

# %%
# Q3. The Job bills only while it runs; the course's H100 spot price is $2.07/hour.
job_paths = [path for path, _ in options]
seconds = job_seconds[-1] if job_seconds else 0.0
job_cost = seconds / 3600 * 2.07
cost_per_image = job_cost / len(job_paths) if job_paths else 0.0
q3_choices = [0.003, 0.03, 0.10, 0.30]
q3_closest = min(q3_choices, key=lambda choice: abs(choice - cost_per_image))
print(f"Job wall clock: {seconds:.1f}s")
print(f"Job cost at $2.07/h: ${job_cost:.4f}")
print(f"Cost per image: ${cost_per_image:.4f}")
print(f"Closest option: ${q3_closest}")
print("(Kaggle T4 is free; the H100 price is the course's cost definition, not a Kaggle charge.)")

# %%
# The judge from 2.4: a separate agent whose answer is a typed Review.
from pydantic import BaseModel, model_validator

FULL_BRIEF = """
Idea: Emma's Christmas card. Emma, 7, wished for a telescope: the telescope on snow under
a starry night sky, with a small decorated Christmas tree and wrapped presents,
in a whimsical children's-book style

Must show: the telescope, snow on the ground, the night sky with stars
Must not show: people or faces, readable text or letters, logos or brand names
""".strip()

SHORT_BRIEF = FULL_BRIEF.replace(
    "Must not show: people or faces, readable text or letters, logos or brand names",
    "Must not show: people or faces",
)


class Review(BaseModel):
    verdict: Literal["PASS", "RETRY"]
    problems: list[str]
    fix: str

    @model_validator(mode="after")
    def retry_says_what_to_change(self):
        if self.verdict == "RETRY" and not (self.problems and self.fix.strip()):
            raise ValueError("A RETRY needs at least one problem and a fix for the prompt.")
        return self


def judge_instructions(brief: str) -> str:
    return f"""
You review keyframes for an animated Christmas card. Compare the image with the brief:

{brief}

PASS only if everything in "Must show" is clearly visible and nothing
from "Must not show" is in the image. Otherwise RETRY: list the problems
and say how to change the image prompt to fix them.
""".strip()


def image_judge_for(model, brief: str) -> Agent:
    return Agent(model=model, name="image_judge", output_type=Review, instructions=judge_instructions(brief))


def image_content(path: Path) -> BinaryContent:
    return BinaryContent(data=path.read_bytes(), media_type=f"image/{path.suffix[1:]}")


async def judge(agent: Agent, image: Path, **kwargs):
    """One judge call on one image. Returns the run: .output is the Review."""
    return await agent.run(["Review this image.", image_content(image)], **kwargs)


async def run_judge(agent: Agent, name: str, retries: int = 3):
    """The free endpoint sometimes rate-limits; retry a few times, then fail loudly."""
    for attempt in range(retries):
        try:
            return await judge(agent, FIXTURES / name)
        except Exception as exc:  # noqa: BLE001 - retry
            if attempt == retries - 1:
                raise
            print(f"judge retry {attempt + 1} for {name}: {type(exc).__name__}")
            await asyncio.sleep(2 * (attempt + 1))


CASES = {  # image -> its reference verdict
    "02-first-image.png": "PASS",  # 1.2: the telescope on snow under the stars
    "2b_gift_under_stars.webp": "RETRY",  # 1.1: everything the brief asks for, and Emma
    "h100_k01_illustration.png": "RETRY",  # 1.4: a signature in the bottom-right corner
}
print("judge ready, cases:", list(CASES))
show_gallery([(FIXTURES / name, f"{name}: {verdict}") for name, verdict in CASES.items()])

# %%
# Q4. The shorter brief: "Must not show: people or faces".
image_judge_short = image_judge_for(token_factory_model(MODEL_NAME), SHORT_BRIEF)
q4_rows = []
for name, expected in CASES.items():
    result = await run_judge(image_judge_short, name)
    review = result.output
    q4_rows.append(
        {
            "case": name,
            "expected": expected,
            "verdict": review.verdict,
            "problems": review.problems,
            "fix": review.fix,
        }
    )
    print(f"{name}: {review.verdict} (reference {expected})")
    for problem in review.problems:
        print("  -", problem)

q4_pass = sum(row["verdict"] == "PASS" for row in q4_rows)
print(f"\nQ4 PASS count: {q4_pass}/3")
show_gallery([(FIXTURES / row["case"], f"{row['case']}: {row['verdict']}") for row in q4_rows])

# %%
# Q5. The full brief, five runs on each of the three images: 15 calls.
image_judge_full = image_judge_for(token_factory_model(MODEL_NAME), FULL_BRIEF)
q5_rows = []
for name, expected in CASES.items():
    for attempt in range(5):
        result = await run_judge(image_judge_full, name)
        review = result.output
        q5_rows.append(
            {
                "case": name,
                "expected": expected,
                "attempt": attempt + 1,
                "verdict": review.verdict,
                "problems": review.problems,
            }
        )
        print(f"{name} run {attempt + 1}: {review.verdict} (reference {expected})")

q5_matches = sum(row["verdict"] == row["expected"] for row in q5_rows)
print(f"\nQ5 matches: {q5_matches}/15")
for name, expected in CASES.items():
    verdicts = [row["verdict"] for row in q5_rows if row["case"] == name]
    print(f"  {name}: {verdicts} (reference {expected})")

# %%
# Q6. The review-and-retry loop with only one keyframe batch, on the replay fixtures.
KEYFRAME_BATCHES = [
    ["2b_gift_under_stars.webp", "h100_k01_illustration.png"],  # a person; a signature
    ["02-first-image.png"],  # meets the brief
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


# The replay fixture labels the corner signature as RETRY. The free model called it an
# "illegible mark" and passed it, so the replay brief says explicitly that a signature
# counts as a text-like mark. Q4/Q5 keep the unmodified brief.
REPLAY_BRIEF = FULL_BRIEF.replace(
    "Must not show: people or faces, readable text or letters, logos or brand names",
    "Must not show: people or faces, readable text or letters, logos or brand names, "
    "signatures or watermarks",
)
image_judge_replay = image_judge_for(token_factory_model(MODEL_NAME), REPLAY_BRIEF)


async def review_image(ctx: RunContext[Card], image: str) -> Review:
    """Check a keyframe option against the brief before making a video from it."""
    card = ctx.deps
    if image not in card.options():
        raise ModelRetry("Pass one of the file names generate_keyframe_options returned.")
    if image not in card.reviews:  # one review per image: asking again is no second vote
        card.reviews[image] = (
            await judge(image_judge_replay, FIXTURES / image, usage=ctx.usage)
        ).output
    return card.reviews[image]


def gate(card: Card, keyframe: str) -> str | None:
    """Why this keyframe can't become the card's video, or None if it can."""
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
    """
    Make a 5-second clip from a keyframe that got PASS from review_image, and return the clip's name.
    The prompt says what moves in the clip.
    """
    card = ctx.deps
    refusal = gate(card, keyframe)
    if refusal:
        raise ModelRetry(refusal)
    # The replay returns the recorded clip from 1.4.
    card.clips = [CLIP]
    return CLIP


review_instructions = """
You make an animated card from the brief the user gives you.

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

review_agent = Agent(
    name="media_agent",
    model=lesson_model(),
    deps_type=Card,
    tools=[generate_keyframe_options_replay, review_image, generate_video],
    instructions=review_instructions,
)

q6_card = Card(max_batches=1)  # only one keyframe batch
q6_callback = NamedCallback(review_agent)
q6_result = await review_agent.run(FULL_BRIEF, deps=q6_card, event_stream_handler=q6_callback)
q6_reviews = len(q6_card.reviews)
print("\nQ6 output:", q6_result.output)
print("Q6 reviews:", q6_reviews)
print("Q6 clips:", q6_card.clips)
for name, review in q6_card.reviews.items():
    print(f"  {name}: {review.verdict} - {review.problems}")
show_gallery(
    [
        (FIXTURES / name, f"{name}: {review.verdict}" + (f"\n{review.fix}" if review.verdict == "RETRY" else ""))
        for name, review in q6_card.reviews.items()
    ]
)

# %%
# Learning in Public: the agent works on The Joy Bird from Homework 1.
LIP_BRIEF = """
Idea: The Joy Bird, a spring card. The Joy Bird is a small olive-green bulbul songbird with a
cream-colored chest, a tiny coral beak and a small brown leather satchel. It is perched on a
blossoming branch with pink blossoms, soft green leaves and petals in the air, in a warm
gouache children's-book style.

Must show: the Joy Bird, the blossoming branch, pink blossoms, petals in the air
Must not show: people or faces, readable text or letters, logos or brand names, watermark or signature
""".strip()

lip_judge = image_judge_for(token_factory_model(JUDGE_MODEL_NAME), LIP_BRIEF)
lip_card = Card(max_batches=2)
lip_jobs_before = len(job_seconds)


def lip_generate(ctx: RunContext[Card], prompts: list[str]) -> list[str] | str:
    """Generate one image per prompt with the real Sana job, as keyframe options for the card."""
    card = ctx.deps
    if not 1 <= len(prompts) <= card.max_options:
        raise ModelRetry(f"Send between 1 and {card.max_options} prompts.")
    key = tuple(prompts)
    if key in card.batches:
        return card.batches[key]
    if len(card.batches) >= card.max_batches:
        return "Stop: no keyframe batches left. Tell the user which options passed, or why none did."
    paths = generate_keyframe_options(prompts)
    card.batches[key] = paths
    return paths


async def lip_review(ctx: RunContext[Card], image: str) -> Review:
    """Check a keyframe option against the Joy Bird brief."""
    card = ctx.deps
    if image not in card.options():
        raise ModelRetry("Pass one of the file names generate_keyframe_options returned.")
    if image not in card.reviews:
        card.reviews[image] = (await judge(lip_judge, Path(image), usage=ctx.usage)).output
    return card.reviews[image]


lip_instructions = """
You make one keyframe for a greeting card from the brief the user gives you.

1. Write 4 different prompts and generate them with one call to lip_generate.
2. Check every option with lip_review.
3. If no option got PASS, call lip_generate once more, with prompts changed by the
   reviews' fix, and check the new options with lip_review.
4. Tell the user which options passed and which problems the judge found. There is no
   video step here: the accepted keyframe is the asset.
""".strip()

lip_agent = Agent(
    name="joy_bird_agent",
    model=lesson_model(),
    deps_type=Card,
    tools=[lip_generate, lip_review],
    instructions=lip_instructions,
)

lip_callback = NamedCallback(lip_agent)
lip_result = await lip_agent.run(LIP_BRIEF, deps=lip_card, event_stream_handler=lip_callback)
lip_job_times = job_seconds[lip_jobs_before:]
lip_images = lip_card.options()
lip_passed = [name for name, review in lip_card.reviews.items() if review.verdict == "PASS"]
lip_seconds = sum(lip_job_times)
lip_cost = lip_seconds / 3600 * 2.07
lip_cost_per_accepted = lip_cost / len(lip_passed) if lip_passed else None
print("\nLIP output:", lip_result.output)
print("LIP images:", len(lip_images), "reviews:", len(lip_card.reviews), "PASS:", lip_passed)
print(f"LIP Sana time: {lip_seconds:.1f}s, cost per accepted asset at $2.07/h: {lip_cost_per_accepted}")
show_gallery(
    [
        (
            Path(name),
            f"{Path(name).name}: {lip_card.reviews[name].verdict}"
            if name in lip_card.reviews
            else f"{Path(name).name}: not reviewed",
        )
        for name in lip_images
    ]
)

# %%
# ## Answers
#
# Every answer is the closest option to this notebook's own run, as the homework allows.
def closest(value, choices):
    return min(choices, key=lambda choice: abs(choice - value))


answers = {
    "Q1": closest(q1_tool_calls, [1, 3, 5, 7]),
    "Q2": closest(q2_images, [0, 4, 6, 10]),
    "Q3": closest(cost_per_image, [0.003, 0.03, 0.10, 0.30]),
    "Q4": closest(q4_pass, [0, 1, 2, 3]),
    "Q5": closest(q5_matches, [5, 9, 12, 15]),
    "Q6": closest(q6_reviews, [1, 2, 3, 4]),
}

raw = {
    "Q1_tool_calls": q1_tool_calls,
    "Q2_images": q2_images,
    "Q2_tool_calls": q2_tool_calls,
    "Q3_job_seconds": round(seconds, 1),
    "Q3_job_cost_usd": round(job_cost, 4),
    "Q3_cost_per_image_usd": round(cost_per_image, 4),
    "Q4_pass": q4_pass,
    "Q5_matches": q5_matches,
    "Q6_reviews": q6_reviews,
    "Q6_clips": q6_card.clips,
}

results = {
    "answers": answers,
    "raw": raw,
    "models": {
        "agent": MODEL_NAME,
        "judge": JUDGE_MODEL_NAME,
        "endpoint": os.environ["LLM_BASE_URL"],
    },
    "gpu": "Kaggle T4 (Sana 1600M fp16, 832x480, seed 7, 20 steps)",
    "judge_cases": CASES,
    "q4_rows": q4_rows,
    "q5_rows": q5_rows,
    "q6_reviews": {name: review.model_dump() for name, review in q6_card.reviews.items()},
    "learning_in_public": {
        "brief": LIP_BRIEF,
        "images": [str(path) for path in lip_images],
        "passed": lip_passed,
        "reviews": {name: review.model_dump() for name, review in lip_card.reviews.items()},
        "sana_seconds": round(lip_seconds, 1),
        "cost_per_accepted_usd": round(lip_cost_per_accepted, 4) if lip_cost_per_accepted else None,
    },
}

(OUT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

summary = f"""# Homework 2 — Media Agent

Run on Kaggle T4 with Sana 1600M fp16, 832x480, seed 7, 20 steps.

| Question | This run | Closest option |
| --- | --- | --- |
| Q1 tool calls | {q1_tool_calls} | {answers['Q1']} |
| Q2 images | {q2_images} | {answers['Q2']} |
| Q3 cost per image | ${cost_per_image:.4f} | ${answers['Q3']} |
| Q4 PASS | {q4_pass}/3 | {answers['Q4']} |
| Q5 matches | {q5_matches}/15 | {answers['Q5']} |
| Q6 reviews | {q6_reviews} | {answers['Q6']} |

Q6 clips: {q6_card.clips}

The course uses Nebius Endpoints and Jobs. This account did not receive the GPU promo,
so the same control flow runs on Kaggle: `start_endpoint` loads Sana and `stop_endpoint`
drops it, while `generate_keyframe_options` does one load and several images. Q3 still
uses the course's H100 spot price ($2.07/h) for the cost definition; Kaggle T4 is free.

Learning in Public: The Joy Bird, {len(lip_images)} keyframe options, {len(lip_passed)} accepted.
"""
(WORK / "answers.md").write_text(summary, encoding="utf-8")

zip_path = WORK / "media-agent-output.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in OUT.rglob("*"):
        if path.is_file():
            archive.write(path, path.relative_to(WORK))
    archive.write(WORK / "answers.md", "answers.md")

print(summary)
print("results:", OUT / "results.json")
print("zip:", zip_path, f"{zip_path.stat().st_size / 1e6:.1f} MB")

# %%
# Cleanup: no Endpoint or Job keeps running when the notebook ends.
stop_endpoints()
gc.collect()
try:
    import torch

    torch.cuda.empty_cache()
except Exception:
    pass
print("cleanup: no Sana pipeline loaded, CUDA cache emptied")
