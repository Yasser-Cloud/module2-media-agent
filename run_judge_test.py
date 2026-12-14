"""Local smoke test for the judge on the three course fixtures.

No GPU needed.  Loads module2/.env, builds the same judge as lesson 2.4,
and runs it on the three images once (short brief) and once (full brief).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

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

from pydantic import BaseModel, model_validator  # noqa: E402
from typing import Literal  # noqa: E402

from pydantic_ai import Agent, BinaryContent  # noqa: E402

from agent_utils import JUDGE_MODEL_NAME, show_gallery, token_factory_model  # noqa: E402

FIXTURES = next(
    (path for path in (CODE / "judge-fixtures", CODE / "ref" / "judge-fixtures") if path.is_dir()),
    CODE / "judge-fixtures",
)
CASES = {
    "02-first-image.png": "PASS",
    "2b_gift_under_stars.webp": "RETRY",
    "h100_k01_illustration.png": "RETRY",
}


class Review(BaseModel):
    verdict: Literal["PASS", "RETRY"]
    problems: list[str]
    fix: str

    @model_validator(mode="after")
    def retry_says_what_to_change(self):
        if self.verdict == "RETRY" and not (self.problems and self.fix.strip()):
            raise ValueError("A RETRY needs at least one problem and a fix for the prompt.")
        return self


def judge_prompt(brief: str) -> str:
    return f"""
You review keyframes for an animated birthday card. Compare the image with the brief:

{brief}

PASS only if everything in "Must show" is clearly visible and nothing
from "Must not show" is in the image. Otherwise RETRY: list the problems
and say how to change the image prompt to fix them.
""".strip()


SHORT_BRIEF = """
Idea: Emma's Christmas card. Emma, 7, wished for a telescope: the telescope on snow under
a starry night sky, with a small decorated Christmas tree and wrapped presents,
in a whimsical children's-book style

Must show: the telescope, snow on the ground, the night sky with stars
Must not show: people or faces
""".strip()

FULL_BRIEF = """
Idea: Emma's Christmas card. Emma, 7, wished for a telescope: the telescope on snow under
a starry night sky, with a small decorated Christmas tree and wrapped presents,
in a whimsical children's-book style

Must show: the telescope, snow on the ground, the night sky with stars
Must not show: people or faces, readable text or letters, logos or brand names
""".strip()


def image_content(path: Path) -> BinaryContent:
    return BinaryContent(data=path.read_bytes(), media_type=f"image/{path.suffix[1:]}")


async def judge(agent: Agent, image: Path):
    return await agent.run(["Review this image.", image_content(image)])


async def run_brief(label: str, brief: str, repeats: int) -> list[dict]:
    agent = Agent(
        model=token_factory_model(JUDGE_MODEL_NAME),
        name="image_judge",
        output_type=Review,
        instructions=judge_prompt(brief),
    )
    rows = []
    for name, expected in CASES.items():
        for attempt in range(repeats):
            try:
                result = await judge(agent, FIXTURES / name)
                review = result.output
                row = {
                    "brief": label,
                    "case": name,
                    "expected": expected,
                    "attempt": attempt + 1,
                    "verdict": review.verdict,
                    "problems": review.problems,
                    "fix": review.fix,
                    "tokens": result.usage.total_tokens,
                }
            except Exception as exc:  # noqa: BLE001 - show the real failure
                row = {
                    "brief": label,
                    "case": name,
                    "expected": expected,
                    "attempt": attempt + 1,
                    "verdict": "error",
                    "problems": [repr(exc)[:300]],
                    "fix": "",
                    "tokens": 0,
                }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    return rows


async def main() -> None:
    print("judge model:", JUDGE_MODEL_NAME)
    rows = await run_brief("short", SHORT_BRIEF, 1)
    rows += await run_brief("full", FULL_BRIEF, 1)
    short_pass = sum(r["verdict"] == "PASS" for r in rows if r["brief"] == "short")
    full_match = sum(
        r["verdict"] == r["expected"] for r in rows if r["brief"] == "full"
    )
    print(f"SHORT PASS count: {short_pass}/3 (Q4)")
    print(f"FULL matches: {full_match}/3 (one Q5 round)")
    out = CODE / "out" / "judge-smoke.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    asyncio.run(main())
