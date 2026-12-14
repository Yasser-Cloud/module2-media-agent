"""Provider-agnostic agent helpers for Module 2.

The course uses Nebius Token Factory.  This version talks to any OpenAI-compatible
endpoint (TokenRouter by default) selected from the environment, so the same code
runs locally and on Kaggle:

    LLM_BASE_URL=https://api.tokenrouter.com/v1
    LLM_API_KEY=...
    AGENT_MODEL=deepseek/deepseek-v4.1-flash-1017-free
    JUDGE_MODEL=deepseek/deepseek-v4.1-flash-1017-free

Never commit the key.  On Kaggle it comes from a Kaggle Secret (LLM_API_KEY) or
from a private dataset, never from the notebook source.
"""

from __future__ import annotations

import base64
import html
import os
from pathlib import Path

from pydantic_ai.messages import FunctionToolCallEvent

MODEL_NAME = os.environ.get("AGENT_MODEL", "deepseek/deepseek-v4.1-flash-1017-free")
JUDGE_MODEL_NAME = os.environ.get("JUDGE_MODEL", MODEL_NAME)


def llm_settings() -> tuple[str, str]:
    """The OpenAI-compatible base URL and key, from whichever name the host uses."""
    base_url = (
        os.environ.get("LLM_BASE_URL")
        or os.environ.get("TOKENROUTER_BASE_URL")
        or "https://api.tokenrouter.com/v1"
    )
    api_key = os.environ.get("LLM_API_KEY") or os.environ.get("TOKENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "No LLM key found. Set LLM_API_KEY (Kaggle Secret) or TOKENROUTER_API_KEY in .env."
        )
    return base_url.rstrip("/"), api_key


def openai_model(model_name: str | None = None):
    """One model on the configured OpenAI-compatible endpoint, with no fallback."""
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    base_url, api_key = llm_settings()
    return OpenAIChatModel(
        model_name=model_name or MODEL_NAME,
        provider=OpenAIProvider(base_url=base_url, api_key=api_key),
    )


def token_factory_model(model_name: str):
    """The course helper's name, kept so the lesson code reads the same.

    It now points at the configured OpenAI-compatible endpoint (TokenRouter),
    not Nebius Token Factory.
    """
    return openai_model(model_name)


def lesson_model():
    """The model from 2.2: here it is the free DeepSeek model on TokenRouter."""
    return openai_model(MODEL_NAME)


def show_gallery(items: list[tuple[str | Path, str]], width: int = 240):
    """Show images side by side, each with a caption under it: [(path, caption), ...]."""
    try:
        from IPython.display import HTML
    except ImportError:  # plain script: print the captions instead
        for path, caption in items:
            print(f"{path}: {caption}")
        return None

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
    """Print every tool call an agent makes, and keep them for the answers."""

    def __init__(self, agent):
        self.agent_name = agent.name
        self.calls: list[tuple[str, str]] = []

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
