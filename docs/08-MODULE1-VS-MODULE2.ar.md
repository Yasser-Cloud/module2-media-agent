# Module 1 → Module 2: إيه اللي اتعلمناه، وإيه الجديد؟

> **في جملة:** Module 1 علّمني إزاي أعمل الأصل وأقيسه؛ Module 2 علّمني إزاي
> أخلي agent يقرر يعمله، وإزاي أمنعه يعمل واحد وحش.

---

## 1. الموديولين في سطرين

| | Module 1 | Module 2 |
| --- | --- | --- |
| **السؤال** | إزاي تشغّل موديل ميديا على GPU وتقيس التكلفة؟ | إزاي تدّي الـ agent الـ GPU كأداة، وتضمن الجودة؟ |
| **المنتج** | GPU media worker: container → Job/Endpoint → asset | Media agent: idea → tools → judge → gate → video |
| **التحكم** | script/pipeline ثابت | agent بيقرر الخطوات، والكود بيضمن الحدود |
| **القياس** | startup, load, generation, cost | tool calls, images, cost/image, PASS/RETRY, consistency |
| **الفشل الشهير** | OOM / بطء / تكلفة | judge يعدّي صورة وحشة → gate تمنع الفيديو |

---

## 2. Module 1 — اللي بنيناه

- **The Joy Bird:** طائر بلبل أخضر، صدر كريمي، منقار مرجاني، وشنطة جلد بني.
- **10 كروت** ثنائية اللغة (عربي/إنجليزي) في Homework 1.
- **Sana 1600M** على **Kaggle T4**، مقاس **768×768**، 20 خطوة، guidance 4.5،
  seeds 4201–4210.
- **Job** واحد: تحميل مرة، 10 صور، رندر النص بـ Pillow + `arabic-reshaper` +
  `python-bidi` + خط Noto Naskh Arabic.
- **القياس:** median generation **28.61 ثانية**، إجمالي batch **7.1 دقيقة**،
  ذروة VRAM **10.74 GB**.
- **التكلفة:** T4 مجاني؛ وحساب N=1000 بـ L40S/T4 projection.
- **الدروس:** consistency = seed + character prompt + نفس الموديل/الإصدار؛
  النص العربي يتعمل خارج الموديل؛ الإصدارات تتثبت؛ الأوزان في Volume/cache.

### اللي فهمناه في Module 1

1. **الـ Job مش Endpoint.** الـ batch بيتحمل الموديل مرة ويخلص، فالـ idle
   تكلفة مالهاش لازمة.
2. **افصل التكاليف.** startup ≠ load ≠ generation. لو خلطتهم، مش هتعرف
   تحسّن إيه.
3. **الـ seed شرط مش ضمان.** لازم وصف شخصية ثابت + نفس الإعدادات.
4. **النص العربي خارج الموديل.** diffusion مش موثوق في الحروف المتصلة.
5. **قِس قبل ما تحسّن.** `torch.cuda.synchronize()` قبل إيقاف المؤقت.
6. **ثبّت الإصدارات.** diffusers/transformers بيتغيروا بسرعة.

---

## 3. Module 2 — اللي زاد

### 3.1 من pipeline ثابت لـ agent

في Module 1 إحنا اللي بنقرر: هات الصورة الأولى، بعدين التانية. في Module 2
الـ agent هو اللي بيقرر: يشغّل الـ endpoint، يكتب prompt، ينادي الأداة،
يقفل الـ endpoint. إحنا بنحدد **الأدوات** و**الحدود** بس.

### 3.2 من "اعمل صورة" لـ "اعمل قرار"

الـ agent مش بس بيولّد؛ هو بيدير **ميزانية GPU**: امتى يشغّل، امتى يقفل،
امتى يعمل Job بدفعة، وامتى يوقف.

### 3.3 من "الصورة حلوة" لـ `Review` مكتوب

الـ judge بيرجع schema:

```python
class Review(BaseModel):
    verdict: Literal["PASS", "RETRY"]
    problems: list[str]
    fix: str
```

مفيش "looks good"؛ فيه قرار + أسباب + إصلاح. والـ validator بيرفض RETRY
بدون سبب وإصلاح.

### 3.4 من "الـ prompt هو كل حاجة" لـ "الـ brief عقد"

الـ brief فيه `Must show` و`Must not show`. الـ judge بيقارن بيهم. اللي مش
مكتوب، مش مضمون. ده اللي خلّى التوقيع يعدّي، والشنطة تغيب.

### 3.5 من "الأمل" لـ gate

```python
if review.verdict != "PASS":
    return f"{keyframe} got RETRY: ..."
```

الفيديو مستحيل من غير `PASS` متخزن. ده أهم فرق بين الموديولين: **الضمان
انتقل من الـ prompt للكود.**

### 3.6 من "asset واحد" لـ "loop"

`Card` بتحفظ الدفعات والمراجعات، والـ loop: ولّد → راجع → أصلح → أعد.
`max_batches` بتحدد الميزانية. Q6 أثبتت إن الدفعة الواحدة ممكن تكون كفاية
عشان تمنع فيديو وحش.

### 3.7 من "GPU حقيقي" لـ replay

الـ replay fixtures بتخليك تختبر المنطق من غير GPU: صورتين وحشة في الدفعة
الأولى، والـ card بتمنع الدفعة التانية والفيديو. ده اختبار سريع ورخيص
ومتكرر.

---

## 4. اللي فضل زي ما هو

- **Sana 1600M** هو الموديل.
- **T4** هو الكارت (لأن Nebius promo مجاش).
- **20 خطوة، guidance 4.5، fp16 transformer + fp32 text encoder/VAE + CPU
  offload.**
- **فكرة القياس:** وقت، تكلفة، ذروة VRAM، JSON sidecar.
- **فكرة الشخصية الثابتة:** Joy Bird من Homework 1 استخدمناها تاني في
  Learning in Public.
- **درس الإصدارات:** diffusers/transformers مثبتين.
- **درس النص:** النص العربي بيتعمل خارج الموديل.

### اللي اتغير في الإعدادات

| | Module 1 | Module 2 |
| --- | --- | --- |
| المقاس | 768×768 | **832×480** (شكل الفيديو) |
| الـ seed | 4201–4210 | **7** (ثابت للـ homework) |
| عدد الصور | 10 كروت | 1 + 4 (+ 4–8 Joy Bird) |
| الـ batch | Job واحد لـ 10 | Job لـ 4 (MAX_OPTIONS) |
| النص | Pillow + Arabic shaping | مفيش نص (الـ brief بيمنعه) |
| الـ LLM | مفيش | DeepSeek free (agent + judge) |
| التحكم | script | agent + code gate |

---

## 5. الأرقام جنب بعض

| القياس | Module 1 | Module 2 |
| --- | --- | --- |
| الموديل | Sana 1600M | Sana 1600M |
| الكارت | T4 16GB | T4 16GB |
| المقاس | 768×768 | 832×480 |
| زمن الصورة | median 28.61s | Job 210s / 4 = 52.5s (مرجعي) |
| تكلفة الصورة | projection | **$0.0302** → $0.03 |
| عدد الـ tool calls | — | **3** (Q1) |
| عدد الصور | 10 | **4** (Q2) |
| PASS | — | **2/3** (Q4) |
| اتساق الـ judge | — | **11/15** (Q5) |
| مراجعات Q6 | — | **2**، مفيش فيديو |

> ملاحظة: زمن 210 ثانية في Module 2 هو الوقت المرجعي المستخدم في Q3، مش
> قياس T4 حقيقي. الـ notebook بيعرض وقته الفعلي لما يشتغل على GPU.

---

## 6. أهم 8 حاجات اتعلمتها

1. **الـ GPU أداة، مش سحر.** لما بتغلفها في أدوات، الـ agent يقدر يستخدمها
   والكود يقدر يقفلها.
2. **`finally` أهم من أي prompt.** أي endpoint لازم يتقفل حتى لو حصل خطأ.
3. **الـ Job أرخص للدفعات.** تحميل واحد + N صور.
4. **الـ judge لازم يكون منفصل.** عشان مايدافعش عن شغل الـ generator.
5. **الـ brief هو العقد.** أي عنصر مش مذكور، مش مضمون.
6. **"Free" مش معناها free.** GLM رجع 403 على حساب $0.00، وDeepSeek شغال.
7. **الـ gate هي الضمان الوحيد.** الـ prompt بيطلب، والكود بيضمن.
8. **صمم للـ portability.** نفس الأدوات على Nebius أو Kaggle أو أي endpoint
   OpenAI-compatible.

---

## 7. إيه اللي كنت هعمله تاني؟

- **أبدأ الـ GPU run بدري.** الـ queue في Kaggle مش مضمون؛ لو كان فيه وقت
  أكثر، كان النوتبوك اتنفذ على T4 وطلع outputs حقيقية.
- **أستخدم judge مختلف عن المولد** من الأول، عشان أقلل self-preference.
- **أعمل calibration set أكبر** من 3 صور.
- **أضيف cost budget** للـ agent: لو تعدى سقف، يوقف.
- **أضيف tracing** (OpenTelemetry/Langfuse) لكل tool call وverdict.
- **أختبر الـ keys والـ routes** (GLM/DeepSeek) قبل يوم التسليم.

---

## 8. إزاي المشروعين مرتبطين

```
Homework 1: The Joy Bird
  └── 10 كروت، Sana/T4، seed ثابت، نص عربي منفصل
        │
        │  نفس الشخصية + نفس الموديل
        ▼
Homework 2: Learning in Public
  └── brief للطير، 4 keyframes، judge، finding: الشنطة الناقصة
```

الـ finding بتاع الشنطة هو الجسر بين الموديولين: في Module 1 كنا بنحاول
نعمل صورة مطابقة للشخصية؛ في Module 2 اكتشفنا إن **الـ brief** هو اللي بيحدد
هل الـ judge هيشوف الشنطة ولا لأ.

---

## 9. جملة تشرح الفرق في 30 ثانية

> "Module 1 كان: إزاي تبني المصنع وتقيس تكلفته. Module 2 كان: إزاي تسيب
> agent يدير المصنع، وإزاي تحط بوابة في آخر الخط ما تسمحش لمنتج وحش يعدي.
> الأول عن **القدرة**، والتاني عن **الثقة**."

---

## 10. لو حد سألك "إيه الجديد؟"

الإجابة المختصرة:

1. **Agentic orchestration** بدل pipeline ثابت.
2. **Typed tools** بدل استدعاءات مفتوحة.
3. **Judge منفصل** بـ `Review` schema.
4. **Brief كعقد** بدل prompt حر.
5. **Gate في الكود** بدل الثقة في الـ prompt.
6. **Review/retry loop** بميزانية (`max_batches`).
7. **Replay fixtures** لاختبار المنطق بدون GPU.
8. **Model routing** (DeepSeek/GLM) خلف factory.
