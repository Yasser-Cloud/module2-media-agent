# Kaggle runbook — Sana on a free T4

The course uses Nebius Serverless Endpoints and Jobs. This account never received
the GPU promo, so the notebook keeps the same tool signatures and runs Sana on
Kaggle's free T4. This is the practical guide to reproducing it.

---

## 1. What you need

- A Kaggle account with **phone verification** (GPU is not available without it).
- A free T4 GPU session: **Accelerator → GPU T4 x1**, **Internet → On**.
- An OpenAI-compatible LLM key. The notebook was tested with TokenRouter's
  `deepseek/deepseek-v4.1-flash-1017-free`.
- The notebook `media_agent_kaggle.ipynb` (or the percent-format source
  `media_agent_kaggle.py`).
- The three course fixtures. The notebook downloads them from GitHub if they are
  not already in `/kaggle/input`, so Internet must stay on for the first run.

---

## 2. Get the key into Kaggle safely

Pick one. Do **not** paste the key into a cell.

### Option A — Kaggle Secrets (recommended)

1. Open the notebook → **Add-ons → Secrets**.
2. Add:

   | Name | Value |
   | --- | --- |
   | `LLM_API_KEY` | your key |
   | `LLM_BASE_URL` | `https://api.tokenrouter.com/v1` |
   | `AGENT_MODEL` | `deepseek/deepseek-v4.1-flash-1017-free` |
   | `JUDGE_MODEL` | same as `AGENT_MODEL` |

3. Attach the secrets to the notebook.

The notebook reads them through `UserSecretsClient` and never prints the value.

### Option B — private dataset with an `env` file

1. Create a private Kaggle dataset containing a file named `env`.
2. Put the same `KEY=value` lines in it.
3. Attach the dataset to the notebook.

The notebook searches the whole `/kaggle/input` tree for a file named `env`
(or `.env`) and applies it with `os.environ.setdefault`, so a Kaggle Secret wins
if both exist. The recursive search covers every mount layout Kaggle has used.
As of December 2026 the real path is:

```text
/kaggle/input/datasets/mahmoudyasser/media-agent-private/env
```

not `/kaggle/input/media-agent-private/env`, which is what the first version of
the notebook assumed.

### Option C — local `.env` (non-Kaggle only)

For a local run, `module2/.env` works. It is gitignored. Never commit it.

The notebook accepts both naming styles:

```text
LLM_API_KEY=...            or  TOKENROUTER_API_KEY=...
LLM_BASE_URL=...           or  TOKENROUTER_BASE_URL=...
```

and aliases `TOKENROUTER_*` to `LLM_*` when needed.

---

## 3. Notebook metadata

`kernel-metadata.json`:

```json
{
  "id": "mahmoudyasser/media-agent-module-2",
  "title": "Media Agent - Module 2",
  "code_file": "media_agent_kaggle.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": ["mahmoudyasser/media-agent-private"]
}
```

Keep the kernel private. The dataset is private too. The public artifact is the
GitHub repository, not the Kaggle kernel.

---

## 4. What the notebook installs

Kaggle already has torch. The notebook installs only the missing pieces:

```text
diffusers==0.39.0
transformers==5.13.1
accelerate==1.14.0
sentencepiece==0.2.1
pydantic-ai-slim[openai]
python-dotenv
```

Pinning matters: Sana's pipeline and the diffusers/transformers APIs move fast. If
you change these versions, test one image before running the whole notebook.

---

## 5. The model and the T4 constraints

```python
MODEL_ID = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
REVISION = "ac0da2ff55fbe434795be0dce883042e4d49e2fc"
VARIANT = "fp16"
KEYFRAME_SIZE = (832, 480)
STEPS = 20
GUIDANCE = 4.5
SEED = 7
```

The T4 has 16 GB and no reliable bf16, so:

- the transformer runs in `float16`;
- the text encoder and VAE stay in `float32` (they are numerically sensitive);
- `enable_model_cpu_offload()` moves layers as needed;
- the fp32 weight files are skipped with `ignore_patterns` to save download time
  and disk.

Do **not** change 832×480, Sana, or seed 7. The homework asks to keep them.

---

## 6. Run order

The notebook is one linear script, so "Run All" is the intended path:

1. Install packages.
2. Load the key (Secrets → dataset → `.env`).
3. Download/copy the fixtures.
4. Define the model factory, `NamedCallback`, gallery.
5. Load Sana lazily when `start_endpoint` is first called.
6. Q1: one image via the Endpoint tools.
7. Q2: the Job tool, six prompts refused, four images made.
8. Q3: cost arithmetic.
9. Q4: three judge calls with the short brief.
10. Q5: fifteen judge calls with the full brief.
11. Q6: the replay loop with `Card(max_batches=1)`.
12. Learning in Public: The Joy Bird, up to two batches.
13. Write `out/results.json`, `answers.md`, `media-agent-output.zip`.
14. Stop everything and empty the cache.

A full run makes:

- 1 image in Q1,
- 4 images in Q2,
- 4 images in the first Joy Bird batch,
- optionally 4 more if no Joy Bird keyframe passes.

That is 9–13 Sana generations, plus 3 + 15 + 2–6 judge calls. On a T4, the model
load dominates the first generation; later images are faster because the pipeline
is warm within a batch.

---

## 7. Outputs

| Path | What |
| --- | --- |
| `out/results.json` | answers, raw numbers, models, Q4/Q5 rows, Q6 reviews, Joy Bird |
| `answers.md` | a short human-readable summary |
| `media-agent-output.zip` | all images, results and answers |
| `out/quickstart/*.png` | Q1 |
| `out/jobs/*/*.png` | Q2 |
| `out/joybird/*` | Learning in Public images (if run) |

Download the zip from the notebook's **Output** tab. The repository's `results/`
folder holds the local JSON, not the Kaggle zip.

A completed run (kernel version 3, 15 December 2026) took **12.5 minutes** of
execution after a ~6 minute queue. Its artifacts are committed in
[`results/kaggle-v3/`](../results/kaggle-v3/): Q2 Job **132.3 s**, Q3
**$0.0190** measured ($0.0302 with the course's 210 s reference), Q4 **2/3**,
Q5 **11/15**, Q6 **2** reviews and no video, Joy Bird **4/4 PASS**.

---

## 8. Troubleshooting

### The kernel stays `QUEUED`

Kaggle's free GPU pool is shared. A queued kernel is waiting for a slot; it has not
failed. Check with:

```bash
kaggle kernels status mahmoudyasser/media-agent-module-2
```

While it is queued, **do not re-push** unless you must: a new version goes to the
back of the queue. If you only changed Markdown, edit GitHub, not the kernel.

If it stays queued for hours:

- Confirm the account is phone-verified.
- Check **Settings → Accelerator** is T4 x1, not "None".
- Check the weekly GPU quota (Kaggle shows it on the account page).
- Try a different time; the queue is usually worse in the evening UTC.

### `No LLM key` although the dataset is attached

Seen on kernel version 2: the metadata had `dataset_sources`, the private dataset
contained `env`, but the old scan (`/kaggle/input/*/env`) found nothing and the
run stopped at cell 3, before Sana was installed. Checks, in order:

- Look for `no env file under /kaggle/input - files seen: [...]` in the log. The
  notebook now searches the whole tree recursively and lists what it saw.
- A tiny CPU kernel attached to the same dataset prints the layout in seconds;
  in December 2026 it showed `/kaggle/input/datasets/<owner>/<slug>/env`, so any
  hard-coded `*/env` scan is wrong.
- Re-attach the dataset in the web UI (**Add-ons → Datasets**) and save once.
  A push done only through the API can keep `dataset_sources` in the metadata
  while the runtime mount is stale.
- Or add `LLM_API_KEY` in **Add-ons → Secrets**. Kaggle has no API for creating
  secrets, so this step is always manual.
- Do not paste the key into a cell to "fix" it. The kernel is private, but
  outputs and version history are easy to share by accident.

A healthy log looks like:

```text
settings from: /kaggle/input/datasets/mahmoudyasser/media-agent-private/env
LLM endpoint: https://api.tokenrouter.com/v1
agent model: deepseek/deepseek-v4.1-flash-1017-free
```

### `CUDA out of memory`

The notebook already uses fp16 + CPU offload. If it still OOMs:

- Make sure no other notebook is using the same GPU session.
- Restart the session and run again; a previous crashed load can leave memory
  allocated.
- Do not increase the resolution or the batch size.

### Model download fails or is very slow

`ensure_weights()` pins a revision and downloads to `/kaggle/temp/hf`. A retry
reuses the cache. If the download is interrupted, rerun the cell; `snapshot_download`
resumes. Internet must be on.

### The judge returns an error

`run_judge()` retries three times with a short backoff. If the free route is rate
limited or out of quota, the notebook raises loudly rather than silently skipping
a question. See `06-GLM-NOTES.md` for the route probe.

### A `RETRY` has no fix

The `Review` validator rejects it. That is intentional: a review without a fix is
not actionable. If you see a validation error, the model ignored the schema; rerun
the call.

### The notebook made no video

That can be correct. With `Card(max_batches=1)`, if the first batch has no `PASS`,
there is no second batch and `gate` refuses the video. Check `card.reviews` and
`card.clips` in the output.

---

## 9. Cleanup

The last cell calls `stop_endpoints()` even if the run failed, then `gc.collect()`
and `torch.cuda.empty_cache()`. On Kaggle the session itself is temporary, but the
habit matters: on Nebius a forgotten Endpoint bills while it is `RUNNING`.

If you port this to Nebius, keep the same structure:

```python
try:
    result = await agent.run(...)
finally:
    stop_endpoints()
```

and check the cloud console after the run.

---

## 10. Local dry run (no GPU)

Before spending a GPU session, run the control flow locally:

```bash
python run_agent_test.py   # Q1, Q2, Q6 with placeholder images
python run_judge_test.py   # Q4 + one Q5 round
python run_q5.py           # full Q5
```

This catches prompt/schema/tool-call bugs in seconds. The GPU run then only has to
prove the Sana layer, not the whole agent.

---

## 11. Cost note

Kaggle T4 is free. Q3 still uses the course's H100 spot price ($2.07/h) because the
question defines cost that way:

```text
cost_per_image = seconds / 3600 * 2.07 / number_of_images
```

With the course's 210 s reference Job and four images: **$0.0302**, closest to
**$0.03**. In the completed v3 run the T4 Job measured **132.3 s**, so the
measured number is `132.3 / 3600 * 2.07 / 4 = $0.0190`; the closest option is
still **$0.03**. Report the T4 wall clock separately if you want to be
transparent about the substitute.
