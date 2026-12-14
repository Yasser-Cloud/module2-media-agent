# GLM probe — what happened with the free route

The course's model from 2.2 is a GLM model on Nebius Token Factory. This account
did not have Nebius credits, so the notebook used TokenRouter's OpenAI-compatible
endpoint. TokenRouter lists two free models, one of them GLM. We tested GLM
directly, twice, with two different account tokens.

## TL;DR

**GLM free did not work on this account.** Every request returned HTTP 403
`insufficient_user_quota`, even though the model is labelled `free`. DeepSeek's
free route worked for text, vision, and tool calls, so the agent and judge ran on
DeepSeek.

---

## What was tested

`GET /v1/models` returned exactly two models:

```text
deepseek/deepseek-v4.1-flash-1017-free
z-ai/glm-5.3-flash-free
```

For `z-ai/glm-5.3-flash-free`:

| Probe | Result |
| --- | --- |
| Text: "Say OK in one word." | **403** `insufficient_user_quota` |
| Vision: "Is there a person in this image?" + base64 WebP | **403** `insufficient_user_quota` |
| Tool call: weather function with a `city` argument | **403** `insufficient_user_quota` |

The error body:

```json
{
  "error": {
    "message": "Forbidden. ...",
    "type": "api_error",
    "code": "insufficient_user_quota"
  },
  "message": "Your account quota is running low ($0.00), Please recharge to continue using the service.",
  "suffer": "money"
}
```

The same token returned HTTP 200 for
`deepseek/deepseek-v4.1-flash-1017-free`:

```text
TEXT deepseek/deepseek-v4.1-flash-1017-free -> 200
  OK
```

The second token (a fresh one) produced the same 403 for GLM. So it is not a
typo, a bad key, or a stale key: the GLM route is gated on account balance for
this account.

---

## Why this probably happens

The model name says `free`, but the gateway still checks the account's balance
before routing. A $0.00 balance is enough for DeepSeek's free route but not for
GLM's. Possible reasons:

- GLM's free allocation is a separate promotion that this account is not in.
- The route requires a minimum balance even when the per-token price is $0.
- The free quota is regional or account-age based.

We did not recharge, so we cannot confirm which one it is. What we can say is:
**at $0.00, GLM returns 403 and DeepSeek returns 200.**

---

## What we used instead

`deepseek/deepseek-v4.1-flash-1017-free` for both the agent and the judge:

```text
TOKENROUTER_BASE_URL=https://api.tokenrouter.com/v1
AGENT_MODEL=deepseek/deepseek-v4.1-flash-1017-free
JUDGE_MODEL=deepseek/deepseek-v4.1-flash-1017-free
```

It supports:

- text generation,
- vision (`image_url` with a `data:image/...;base64,...` URL),
- OpenAI-style `tools` / `tool_calls`,
- structured output through PydanticAI's `output_type`.

That was enough for every question. The answers matched the expected control flow:
Q1 = 3, Q2 = 4, Q3 = $0.0302 reference ($0.0190 measured on the T4 Job),
Q4 = 2, Q5 = 11/15 (closest 12), Q6 = 2.

---

## If you want to retry GLM

1. **Check the balance.** The error says `$0.00`; even a small credit may unlock
   the route.
2. **Check the model page.** Free routes change. A model can be listed but have
   no active free quota for your account.
3. **Try the exact ID.** `z-ai/glm-5.3-flash-free` is the one in `/models`.
   `z-ai/glm-5.3-free` returned a generic 403, so it is not a better fallback.
4. **Re-run the probe.** The script below is the one used here; it never prints the
   key.

```python
import json, os, urllib.request

base = os.environ["TOKENROUTER_BASE_URL"].rstrip("/")
key = os.environ["TOKENROUTER_API_KEY"]

req = urllib.request.Request(
    base + "/chat/completions",
    data=json.dumps({
        "model": "z-ai/glm-5.3-flash-free",
        "messages": [{"role": "user", "content": "Say OK in one word."}],
        "max_tokens": 20,
    }).encode(),
    headers={
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json",
    },
)
with urllib.request.urlopen(req) as response:
    print(response.status, response.read().decode()[:300])
```

5. **If it works, swap two environment variables** and rerun the judge tests
   before the GPU run:

   ```text
   AGENT_MODEL=z-ai/glm-5.3-flash-free
   JUDGE_MODEL=z-ai/glm-5.3-flash-free
   ```

   The code does not change. `lesson_model()` and `token_factory_model()` read the
   env.

---

## What this teaches

- A model labelled `free` is not necessarily free for your account.
- Test the three capabilities separately: text, vision, tools. A route can support
  one and fail another.
- Keep the LLM layer behind a factory (`openai_model()`), so swapping providers is
  an env change, not a rewrite.
- The control flow and the gate do not depend on the model. That is why the
  homework could be completed on a substitute.

---

## Probe script

The runnable version is [`probe_llm.py`](../probe_llm.py). It reads `.env`, never
prints the key, and checks text, vision, and tools in one run:

```bash
python probe_llm.py --list
python probe_llm.py z-ai/glm-5.3-flash-free
python probe_llm.py deepseek/deepseek-v4.1-flash-1017-free
```

The logic is:

```text
1. GET /models, filter ids containing "glm" or "free".
2. POST /chat/completions with a one-word text prompt.
3. POST with a base64 fixture image.
4. POST with an OpenAI tool schema and check message.tool_calls.
```

Results are recorded above. If the account balance changes, rerun step 2 first;
there is no point testing vision if text already returns 403.
