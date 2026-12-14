"""Probe an OpenAI-compatible model for text, vision, and tool calls.

Usage:
    python probe_llm.py                       # uses AGENT_MODEL from .env
    python probe_llm.py z-ai/glm-5.3-flash-free
    python probe_llm.py --list                # list models the key can see

It reads module2/.env or .env, never prints the key, and uses the real course
fixture for the vision check.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_env() -> None:
    for candidate in (HERE / ".env", Path.cwd() / ".env", Path.cwd() / "module2" / ".env"):
        if not candidate.is_file():
            continue
        for raw in candidate.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())
        return


def settings() -> tuple[str, str]:
    base = (
        os.environ.get("LLM_BASE_URL")
        or os.environ.get("TOKENROUTER_BASE_URL")
        or "https://api.tokenrouter.com/v1"
    ).rstrip("/")
    key = os.environ.get("LLM_API_KEY") or os.environ.get("TOKENROUTER_API_KEY")
    if not key:
        raise SystemExit("No key. Set LLM_API_KEY or TOKENROUTER_API_KEY in .env.")
    return base, key


def request(base: str, key: str, path: str, payload: dict | None = None, timeout: int = 120):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        base + path,
        data=data,
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json",
            "User-Agent": "python-requests/2.32",
        },
        method="POST" if data else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            body = response.read().decode("utf-8", "replace")
            return response.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = body[:400]
        return error.code, parsed
    except Exception as error:  # noqa: BLE001
        return -1, repr(error)[:400]


def preview(data) -> str:
    if not isinstance(data, dict):
        return str(data)[:300]
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError):
        return str(data)[:300]
    return (message.get("content") or json.dumps(message.get("tool_calls")) or "")[:300]


def fixture() -> Path:
    for candidate in (
        HERE / "judge-fixtures" / "2b_gift_under_stars.webp",
        HERE / "ref" / "judge-fixtures" / "2b_gift_under_stars.webp",
    ):
        if candidate.is_file():
            return candidate
    raise SystemExit("Fixture not found. Run from module2/ or keep judge-fixtures/.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", default=None)
    parser.add_argument("--list", action="store_true", help="list model ids and exit")
    args = parser.parse_args()
    load_env()
    base, key = settings()

    status, data = request(base, key, "/models")
    if status != 200:
        raise SystemExit(f"models request failed: {status} {str(data)[:300]}")
    models = data.get("data", data if isinstance(data, list) else [])
    ids = sorted(item.get("id", "") for item in models if isinstance(item, dict))
    print("models:", ", ".join(ids) or "(none)")
    if args.list:
        return
    model = args.model or os.environ.get("AGENT_MODEL")
    if not model:
        raise SystemExit("No model. Pass one or set AGENT_MODEL.")
    print("model:", model)

    status, data = request(base, key, "/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": "Say OK in one word."}],
        "max_tokens": 20,
    })
    print("text:", status, preview(data))

    image = base64.b64encode(fixture().read_bytes()).decode()
    status, data = request(base, key, "/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Is there a person in this image? Answer yes or no."},
            {"type": "image_url", "image_url": {"url": "data:image/webp;base64," + image}},
        ]}],
        "max_tokens": 300,
    })
    print("vision:", status, preview(data))

    status, data = request(base, key, "/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": "Get the weather in Cairo. Use the tool."}],
        "max_tokens": 200,
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }],
    })
    print("tool:", status, preview(data))


if __name__ == "__main__":
    main()
