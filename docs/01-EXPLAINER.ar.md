# شرح الموديول الثاني — Media Agent (بالعربي)

> **الخلاصة في سطر:** إحنا بندّي الـ agent GPU كأداة (tool) مكتوبة، وبنخلي **الكود** — مش الـ prompt — هو اللي يقرر إذا كانت الصورة تستاهل تتحول فيديو ولا لأ.

---

## 1. إيه المشكلة اللي الموديول بيحلها؟

توليد صورة على GPU غالي، وتوليد فيديو أغلى بكتير. لو سبت الـ agent يقرر لوحده:

- ممكن ينسى يقفل الـ endpoint، والفلوس تفضل بتتحرق.
- ممكن يقبل صورة وحشة لأن الـ prompt قال "اعمل صورة حلوة" ومفيش معيار واضح.
- ممكن يعدّي صورة فيها شخص أو توقيع، ويطلع منها فيديو مكلف.

الموديول بيحل ده بثلاث أفكار:

1. **الأدوات مكتوبة (typed tools):** الـ agent مش بيكتب Python؛ هو بينادي دوال ليها signatures واضحة، والكود هو اللي بينفذ.
2. **الـ judge منفصل:** موديل تاني بيشوف الصورة ويطلع `Review` مكتوب (`PASS` / `RETRY` + المشاكل + الإصلاح).
3. **الـ gate في الكود:** دالة `gate` بتمنع الفيديو إلا لو الصورة عندها `PASS` متخزن. الكلام في الـ prompt مالوش سلطة هنا.

---

## 2. المكونات الخمسة

| المكوّن | إيه هو | فين في الكود |
| --- | --- | --- |
| **الـ agent** | PydanticAI agent بياخد الفكرة ويكتب prompts وينادي الأدوات | `media_agent`, `job_agent`, `review_agent` |
| **أدوات الـ Endpoint** | `start_endpoint` / `generate_image` / `stop_endpoint` | `media_agent_kaggle.py` سطور 311–381 |
| **أداة الـ Job** | `generate_keyframe_options(prompts)` — تحميل واحد، عدة صور، قياس وقت | سطور 431–462 |
| **الـ judge** | agent منفصل، output من نوع `Review`، بيشوف الصورة | سطور 530–585 |
| **الـ Card + gate** | dataclass بيحفظ الدفعات والمراجعات، و`gate` بتقرر الفيديو | سطور 645–719 |

الـ LLM نفسه OpenAI-compatible، فالكود بيشتغل مع TokenRouter أو Nebius Token Factory أو أي endpoint مشابه. الفرق في الـ GPU layer بس.

---

## 3. Endpoint vs Job — الفرق المهم

| | Endpoint | Job |
| --- | --- | --- |
| **إمتى يشتغل؟** | لما تطلبه، ويفضل شغال لحد ما تقفله | يبدأ، يخلص، ويقف لوحده |
| **الفلوس** | بتدفع طول ما هو `RUNNING` | بتدفع وقت التشغيل بس |
| **الاستخدام هنا** | Q1: صورة واحدة | Q2: عدة صور في تحميل واحد |
| **الخطر** | تنسى تقفله → فاتورة | مفيش خطر نسيان |
| **في الكود** | `start_endpoint` / `stop_endpoint` | `generate_keyframe_options` |

في نسخة Nebius الحقيقية، `start_endpoint` بتنشئ Endpoint فعلي، و`stop_endpoint` بتوقفه. في نسخة Kaggle، `start_endpoint` بتحمّل pipeline Sana في الذاكرة، و`stop_endpoint` بتحذفه وتفضي الـ CUDA cache. **نفس التدفق المنطقي، والفرق في التنفيذ.**

---

## 4. Q1 — Tool calls مع الـ Endpoint

### المطلوب
تشغّل الـ media agent من القسم الأول في نوتبوك 2.3 مع فكرة ليو، وتعدّ الـ `TOOL CALL` lines.

### اللي حصل
الوكيل عمل بالترتيب:

```text
TOOL CALL (media_agent): start_endpoint({"model": "sana"})
TOOL CALL (media_agent): generate_image({"prompt": "..."})
TOOL CALL (media_agent): stop_endpoint({"model": "sana"})
```

### الإجابة: **3**

### ليه؟
لأن الـ instructions بتقول له: شغّل الـ endpoint، ولّد الصورة، واقفله. تلات خطوات = تلات tool calls. مفيش retry ولا أداة زيادة.

### نقطة مهمة
الـ `prompt` اللي ظهر في `generate_image` هو **صياغة الوكيل**. الـ input اللي الوكيل استلمه هو الـ `IDEA` الحرفي:

```python
IDEA = (
    "Leo's birthday card. Leo, 9, wished for a red bicycle. Show the bicycle with a big bow "
    "on its handlebars, on a green lawn on a sunny morning, with balloons tied to a fence "
    "behind it, in a whimsical children's-book style. "
    "No people, no faces, no text, no logos."
)
```

الوكيل بياخد الفكرة ويكتب منها prompt للـ image model. ده هو المطلوب في 2.3.

---

## 5. Q2 — صور من الـ Job

### المطلوب
تغيّر أول سطر في `job_instructions` لـ "اكتب 6 prompts"، وتشغّل الـ Job agent. الأداة بترفض أول نداء بـ `ModelRetry`، وبعدين بتولّد 4 صور.

### اللي حصل
1. الوكيل نادى `generate_keyframe_options` بـ **6 prompts**.
2. الأداة رمت `ModelRetry("Send between 1 and 4 prompts.")` — لأن `MAX_OPTIONS = 4`.
3. الوكيل صلّح نفسه ونادى تاني بـ **4 prompts**.
4. الـ Job ولّد **4 صور** في تحميل واحد.

### الإجابة: **4**

### ليه مش 6؟
لأن الأداة بتقبل 4 كحد أقصى. الـ retry مش بيولّد صور؛ هو بيوقف النداء الأول قبل ما يبدأ أي Job. فالصور اللي اتولدت = 4 بس.

### ليه مش 0؟
لأن الوكيل ذكي كفاية إنه يصلح النداء. لو كان استسلم، كانت الإجابة 0.

### الكود المختصر

```python
MAX_OPTIONS = 4

def generate_keyframe_options(prompts: list[str]) -> list[str]:
    if not 1 <= len(prompts) <= MAX_OPTIONS:
        raise ModelRetry(f"Send between 1 and {MAX_OPTIONS} prompts.")
    start_endpoint("sana")
    try:
        for index, prompt in enumerate(prompts):
            sana_image(prompt, local / f"image-{index}.png")
    finally:
        stop_endpoint("sana")
```

`finally` مهمة: حتى لو التوليد فشل، الـ endpoint بيتقفل.

---

## 6. Q3 — تكلفة الصورة

### المطلوب
تحسب تكلفة الصورة الواحدة من وقت الـ Job، بسعر H100 spot من الدرس 1.5 = **$2.07/ساعة**.

### الحساب
الوقت المرجعي في الدرس: **210 ثانية**. الـ Job الحقيقي على Kaggle T4 أخد
**132.3 ثانية** لنفس عدد الصور (4).

```text
# الحساب المرجعي (210 ثانية)
job_cost = 210 / 3600 × 2.07 = $0.12075
cost_per_image = 0.12075 / 4 = $0.0301875

# القياس الفعلي على T4 (132.3 ثانية)
job_cost = 132.3 / 3600 × 2.07 = $0.0761
cost_per_image = 0.0761 / 4 = $0.0190
```

### الإجابة: **$0.03**

### ليه $0.03 مش $0.003؟
لأن 0.0302 (والقياس 0.0190) أقرب لـ 0.03، بينما 0.003 بعيدة جدًا. الاختيارات كانت:
0.003 / 0.03 / 0.10 / 0.30. الإجابة المعتمدة في الهومورك هي الحساب المرجعي،
والقياس الفعلي بيأكد نفس الاختيار.

### ملاحظة عن Kaggle
Kaggle T4 **مجاني**، فالتكلفة الحقيقية صفر. بس السؤال بيستخدم سعر H100 من الكورس عشان الإجابة تبقى قابلة للمقارنة. النوتبوك بيعرض وقت T4 الحقيقي جنب الحساب.

---

## 7. الـ Judge — إزاي بيشتغل؟

الـ judge agent منفصل تمامًا عن agent التوليد:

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

- لو `RETRY`، لازم يقول المشاكل **و** طريقة الإصلاح. مفيش رفض بدون سبب.
- الـ judge بياخد الصورة كـ `BinaryContent` + نص "Review this image." + الـ brief.
- الـ brief فيه `Must show` و `Must not show`. الـ judge بيقارن.

### الـ fixtures الثلاثة

| الصورة | المرجع | ليه |
| --- | --- | --- |
| `02-first-image.png` | `PASS` | التلسكوب على التلج تحت النجوم، مفيش مخالفات |
| `2b_gift_under_stars.webp` | `RETRY` | فيها بنت بوجه واضح |
| `h100_k01_illustration.png` | `RETRY` | فيها توقيع صغير في الركن |

---

## 8. Q4 — brief قصير

### المطلوب
نشيل "readable text or letters" و"logos or brand names" من `Must not show`، ونسيب:

```text
Must not show: people or faces
```

وبعدين نشغّل الـ judge على 3 صور.

### النتيجة: **2 PASS**

- `02-first-image.png` → `PASS`
- `h100_k01_illustration.png` → `PASS` (لأن التوقيع مش مذكور في الـ brief القصير)
- `2b_gift_under_stars.webp` → `RETRY` (البنت موجودة)

### الدرس
الـ judge **مش بيشوف** إلا اللي الـ brief بيسميه. لما شيلنا منع النص واللوجوهات، التوقيع بقى مسموح. ده مش غباء من الموديل؛ ده حرفية في تنفيذ التعليمات.

---

## 9. Q5 — اتساق الـ judge

### التجربة
نرجّع الـ brief الكامل، ونشغّل الـ judge **5 مرات على كل صورة** = 15 نداء.

### النتيجة: **11/15**

| الصورة | النتائج (5 محاولات) | المتوقع | المطابقات |
| --- | --- | --- | --- |
| `02-first-image.png` | PASS ×5 | PASS | 5 |
| `2b_gift_under_stars.webp` | RETRY ×5 | RETRY | 5 |
| `h100_k01_illustration.png` | RETRY ×1، PASS ×4 | RETRY | 1 |

المجموع = **11**.

### ليه الإجابة 12؟
الاختيارات: 5 / 9 / 12 / 15. أقرب رقم لـ 11 هو **12** (فرق 1)، بينما 9 أبعد (فرق 2).

### التحليل
- الحالتين الواضحتين (صورة سليمة / صورة فيها بنت) → ثابتين 5/5.
- الحالة الرمادية (توقيع صغير غير مقروء) → الموديل بيسيبها تعدي 4 مرات من 5، ويقول "illegible mark".
- ده معناه: الـ judge حساس لدرجة وضوح المخالفة. التوقيع الصغير مش "نص مقروء" بالنسبة له.

### الدرس
لو المخالفة مهمة، **سمّيها بالاسم** في الـ brief. "No readable text" مش كفاية لمنع التوقيع. لازم "no signatures or watermarks" كمان.

---

## 10. Q6 — batch واحد

### المطلوب
نشغّل حلقة المراجعة وإعادة المحاولة، بس بـ `Card(max_batches=1)`.

### الـ replay
بدل GPU حقيقي، الـ tool بترجّع الصور الجاهزة بالترتيب:

```python
KEYFRAME_BATCHES = [
    ["2b_gift_under_stars.webp", "h100_k01_illustration.png"],  # شخص + توقيع
    ["02-first-image.png"],                                     # سليمة
]
```

### اللي حصل
1. الدفعة الأولى رجّعت صورتين: البنت والتوقيع.
2. الـ judge راجع الاتنين: `RETRY` و `RETRY`.
3. الوكيل حاول يطلب دفعة تانية → الأداة رفضت: `"no keyframe batches left"`.
4. الوكيل حاول يعمل فيديو → `gate` رفضت لأن مفيش `PASS`.
5. النتيجة: **2 reviews**، و`clips = None`.

### الإجابة: **2**

### ليه مش 1 أو 3؟
- مش 1: الاتنين ات راجعوا (`review_image` لكل صورة).
- مش 3: مفيش دفعة تانية، فمفيش صورة تالتة تتراجع.
- `review_image` بتحفظ المراجعة في `card.reviews` ولو اتنادت تاني بترجع نفس النتيجة — مفيش تصويت مكرر.

### الـ gate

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

`gate` دالة عادية، مفيش LLM. لو رجّعت نص، معناها ممنوع. ده **الضمان الوحيد** اللي مش ممكن الـ prompt يتلاعب فيه.

---

## 11. Learning in Public — The Joy Bird

فكرة Homework 1: طائر بلبل صغير أخضر زيتوني، صدر كريمي، منقار مرجاني، وشنطة جلد بني صغيرة، على فرع متفتح في ستايل gouache دافئ.

الـ judge راجع صورة الربيع **3/3 PASS**، لكنه **فات الشنطة البنية**. ليه؟

لأن الـ `Must show` كان:

```text
Must show: the Joy Bird, the blossoming branch, pink blossoms, petals in the air
```

الشنطة كانت في وصف الشخصية، بس مش في `Must show`. الـ judge بيشيك على اللي مكتوب في الـ brief بس. فالنتيجة: `PASS` رغم إن عنصر أساسي ناقص.

### الدرس
- الـ brief هو **العقد**. أي حاجة مش مذكورة فيه، الـ judge مش مسؤول عنها.
- `PASS` مش معناه "الصورة مثالية"؛ معناه "الصورة مطابقة للـ brief".
- لو عنصر مهم، حطه في `Must show` حرفيًا.

---

## 12. الدروس المستفادة (الجزء اللي يستاهل تاخده معاك)

1. **الـ GPU أداة، مش سحر.** لما بتكتب `start/stop` كأدوات، الـ agent بيقدر يستخدمها، والكود بيضمن إنها بتتقفل.
2. **`finally` أهم من أي prompt.** أي endpoint لازم يتقفل حتى لو حصل exception.
3. **الـ Job أرخص للدفعات.** تحميل موديل واحد + N صور = تكلفة تحميل واحدة.
4. **الـ judge لازم يكون منفصل.** لو نفس الـ agent بيراجع نفسه، هيدافع عن شغله.
5. **الـ brief هو العقد.** سمّي كل عنصر مهم في `Must show`، وكل ممنوع في `Must not show`.
6. **المخالفات الرمادية محتاجة تسمية صريحة.** "No text" مش كفاية لمنع التوقيع.
7. **الـ gate في الكود، مش في الـ prompt.** الكود مش بيتفلسف ومش بيتكلم.
8. **الـ replay أداة تعليمية قوية.** بيخليك تختبر المنطق من غير GPU ومن غير فلوس.
9. **الموديل المجاني ممكن يكون كفاية.** DeepSeek free طلع vision + tool calls شغالين.
10. **سجّل كل حاجة.** `results/*.json` فيه كل نداء وكل verdict، وده اللي بيخلي الإجابات قابلة للتحقق.

---

## 13. إزاي تشغّل المشروع

### محليًا (من غير GPU)

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
```

اعمل `.env`:

```text
TOKENROUTER_API_KEY=...
TOKENROUTER_BASE_URL=https://api.tokenrouter.com/v1
AGENT_MODEL=deepseek/deepseek-v4.1-flash-1017-free
JUDGE_MODEL=deepseek/deepseek-v4.1-flash-1017-free
```

بعدين:

```bash
python run_agent_test.py   # Q1, Q2, Q6 بـ fake GPU
python run_judge_test.py   # Q4 + جولة Q5
python run_q5.py           # Q5 كامل: 15 نداء
```

الـ GPU tools في `run_agent_test.py` بترجّع صور placeholder. الـ judge والـ `Review` والـ `Card` والـ `gate` كود حقيقي.

### على Kaggle (GPU حقيقي)

1. ارفع `media_agent_kaggle.ipynb` على Kaggle مع **T4 GPU** و Internet.
2. ضيف `LLM_API_KEY` في Kaggle Secrets، أو ارفع private dataset فيه ملف `env`.
3. شغّل كل الخلايا. النوتبوك بيكتب `out/results.json` و`answers.md` وzip بالصور.

التفاصيل الكاملة في [`05-KAGGLE-RUNBOOK.md`](05-KAGGLE-RUNBOOK.md).

---

## 14. المشاكل اللي واجهتنا (بصراحة)

| المشكلة | إيه اللي حصل | الحل |
| --- | --- | --- |
| **Nebius promo** | الكود الترويجي للـ GPU مجاش | استخدمنا Kaggle T4 |
| **GLM free** | `403 insufficient_user_quota` رغم إنه free | استخدمنا DeepSeek free |
| **Kaggle queue** | الـ kernel فضل `QUEUED` لفترة طويلة | الـ control flow اتنفذ محليًا، والـ judge حقيقي |
| **توقيع الصورة** | الـ judge عدّاه 4/5 | ضفنا "signatures or watermarks" للـ brief في Q6 |
| **الشنطة** | الـ judge فاتها 3/3 | اكتشفنا إن الـ brief مش بيذكرها — وده الدرس |

---

## 15. FAQ

**ليه الإجابات مش أرقام غريبة؟**
لأن الـ homework بيقول "اختار الأقرب". Q5 طلع 11، فأقرب اختيار 12.

**ليه Q3 بيستخدم سعر H100 وإحنا على T4؟**
لأن السؤال نفسه بيقول "H100 spot price from 1.5 = $2.07/h". الهدف مقارنة التكلفة بنفس المعيار، مش حساب فاتورة Kaggle.

**هل الـ judge بيعرف يشوف الصور؟**
أيوه. DeepSeek free على TokenRouter بيقبل `image_url` مع `data:` base64. اتأكدنا من ده قبل ما نبني عليه.

**هل الـ agent بيقدر يغش ويتخطى الـ gate؟**
لأ. `generate_video` بتستدعي `gate` الأول، و`gate` بتقرأ من `card.reviews`. لو مفيش `PASS` متخزن، بترجع رفض. الـ agent ممكن يحاول، بس الكود مش هينفذ.

**إيه الفرق بين `run_judge_test.py` و`run_q5.py`؟**
الأول: جولة واحدة short + full. التاني: 15 نداء كاملة لـ Q5.

**ليه النوتبوك فيه Emma في Q4–Q6؟**
لأن الـ homework بيقول "Go back to the 2.4 notebook" ويعدل brief Emma. الـ Leo IDEA مخصص لـ 2.3 / Q1–Q2 بس.

---

## 16. قاموس سريع

| المصطلح | المعنى |
| --- | --- |
| **Endpoint** | خدمة GPU شغالة بتدفع عليها طول ما هي `RUNNING` |
| **Job** | تشغيل مؤقت بيبدأ ويخلص وبيقف لوحده |
| **Tool call** | نداء من الـ agent لدالة مكتوبة |
| **Brief** | وصف العمل: `Must show` + `Must not show` |
| **Judge** | agent منفصل بيراجع الصورة ويطلع `Review` |
| **PASS / RETRY** | مقبول / محتاج إعادة |
| **Gate** | دالة كود بتمنع الفيديو إلا بـ `PASS` |
| **Batch** | دفعة صور بتتولد في نداء واحد |
| **Replay** | استخدام صور جاهزة بدل GPU حقيقي لاختبار المنطق |
| **Seed** | رقم ثابت لتكرار نفس النتيجة (هنا 7) |
| **MAX_OPTIONS** | أقصى عدد prompts في الـ Job (هنا 4) |

---

## 17. خريطة الملفات

| الملف | إيه فيه |
| --- | --- |
| `media_agent_kaggle.py` | النوتبوك كامل بصيغة percent (المصدر) |
| `media_agent_kaggle.ipynb` | نفس النوتبوك لـ Kaggle |
| `agent_utils.py` | model factory + `NamedCallback` + gallery |
| `run_agent_test.py` | Q1/Q2/Q6 محليًا بـ fake GPU |
| `run_judge_test.py` | Q4 + جولة Q5 |
| `run_q5.py` | 15 نداء Q5 |
| `judge-fixtures/` | الصور الثلاثة + كليب الـ replay |
| `results/` | JSON بكل النتائج والـ verdicts |
| `docs/` | الشرح اللي بتقراه دلوقتي |

---

*آخر تحديث: 15 ديسمبر 2026.*
