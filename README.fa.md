<div dir="rtl" align="right">

<div align="center">

<!-- WATCHTOWER_2026_LOGO -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/negareh-logo-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./assets/negareh-logo-light.svg" />
  <img alt="Negareh (نگاره) — 2026 Semantic Architectural Logotype" src="./assets/negareh-logo-dark.svg" width="540" />
</picture>
<br />


<img src="./assets/negareh-hero-banner.png" width="100%" alt="نگاره — نخستین مدل بومی ایرانی تبدیل صوت به متن فارسی به سفارش شورای عالی آموزش و پرورش ایران (۱۳۹۹)" />

<br />

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/LANG-ENGLISH-00FFCC?style=for-the-badge&labelColor=161B22" alt="English Documentation" /></a>
  <a href="README.fa.md"><img src="https://img.shields.io/badge/مستندات_فارسی-PERSIAN_DOCS-FFB84D?style=for-the-badge&labelColor=161B22" alt="مستندات فارسی نگاره" /></a>
  <a href="assets/video/negareh-intro.mp4"><img src="https://img.shields.io/badge/ویدیو_معرفی-FULL_HD_MP4-38BDF8?style=for-the-badge&labelColor=161B22" alt="تماشای ویدیوی معرفی Full HD" /></a>
</p>

<p>
  <img src="assets/diagrams/negareh-heritage-banner.svg" width="100%" alt="نقطه عطف ملی هوش مصنوعی — نگاره ۱۳۹۹" />
</p>

<a href="assets/video/negareh-intro.mp4" title="برای تماشای ویدیوی کامل 1280×720 با صدا کلیک کنید">
  <img src="assets/video/negareh-preview.webp" width="100%" alt="پیش‌نمایش متحرک ویدیوی معرفی نگاره" />
</a>

<p>
  <sub>▲ <strong>پیش‌نمایش زنده</strong> — <a href="assets/video/negareh-intro.mp4"><strong>تماشا / دانلود ویدیوی کامل Full HD (با صدا) ↗</strong></a> &nbsp;·&nbsp; <a href="README.md"><strong>English Documentation ↗</strong></a></sub>
</p>

</div>

---

> ### نقطه عطف ملی هوش مصنوعی ایران — نخستین مدل بومی تبدیل صوت به متن فارسی (سال ۱۳۹۹)
>
> **نگاره (Negareh)** در **سال ۱۳۹۹ خورشیدی** به سفارش **شورای عالی آموزش و پرورش ایران** به‌عنوان **نخستین مدل بومی ایرانی تبدیل صوت به متن فارسی به‌صورت کاملاً محلی (آفلاین / Local)** طراحی و ساخته شد.
>
> هدف اصلی نگاره، پیاده‌سازی دقیق، امن و بدون وابستگی به سرویس‌های ابری خارجی برای صورتجلسات حساس دولتی، آموزشی و تخصصی (از جمله جلسات بودجه آموزش و پرورش، کارگروه‌های فنی‌وحرفه‌ای و کاردانش و مدارس خارج از کشور) بر بستر سخت‌افزار محلی بوده است. اکنون در نسخه **۲.۰**، نگاره با **CLI جامع استفاده و آموزش (Fine-Tuning)** و **استودیوی وب Next.js 16** ارائه می‌شود.

---

## معماری فنی و خط لوله پردازش صوت

<div align="center">
  <img src="assets/diagrams/negareh-architecture.svg" width="100%" alt="معماری فنی مدل نگاره Wav2Vec2-XLSR-53 CTC" />
</div>

### جزئیات دقیق معماری مدل (`config/config.json` و `config/vocab.json`)

| بخش | مشخصات فنی دقیق | نقش مهندسی |
| :--- | :--- | :--- |
| **بخش استخراج ویژگی صوتی** | شبکه CNN هفت‌لایه یک‌بعدی (`512` کانال، کرنل `[10,3,3,3,3,2,2]`، استراید `[5,2,2,2,2,2,2]`) | کاهش نرخ نمونه‌برداری صوت ۱۶ کیلوهرتز مونو به میزان **۳۲۰ برابر** (۵۰ فریم صوتی در هر ثانیه). |
| **رمزگذار زمینه‌ای (Backbone)** | ترنسفورمر **۲۴ لایه** `Wav2Vec2-XLSR-53` (`hidden_size=1024`، `16` هد توجه، `FFN=4096`، حدود **۳۱۵ میلیون پارامتر**) | درک بافت آوایی و زبانی جملات فارسی در طول جلسات طولانی با `SpecAugment` و `LayerDrop=0.1`. |
| **الفبای اختصاصی CTC فارسی** | **۴۰ توکن اختصاصی فارسی** شامل ۳۴ حرف فارسی (`آ` تا `ی`)، **نیم‌فاصله (`ZWNJ`)** و جداکننده کلمه `\|` | حفظ کامل رسم‌الخط فارسی و حذف تداخل حروف عربی (`ك`، `ي`، `ة`) و اعراب زائد. |
| **برش هوشمند مبتنی بر سکوت** | الگوریتم RMS Energy (`8–20` ثانیه، آستانه `-38 dBFS`) | تقسیم خودکار فایل‌های صوتی و ویدیویی چندساعته در مکث‌های طبیعی گفتار بدون بریده شدن کلمات. |
| **خط لوله آموزش و بازآموزی CLI** | `AMP FP16`، فریز لایه CNN، انباشت گرادیان، زمان‌بند کسینوسی `Cosine LR` و ذخیره بهترین `WER` | امکان آموزش از ابتدا یا ادامه بازآموزی از چک‌پوینت‌های `.pth` (مانند `model_epoch_135.pth`). |
| **خروجی Edge و CPU محلی** | خروجی **ONNX** با محور زمانی پویا و کوانتیزاسیون **INT8** | اجرای پرسرعت و کاملاً آفلاین حتی روی سیستم‌های اداری بدون کارت گرافیک. |

---

## تصویر زنده استودیوی Next.js 16 نگاره

<div align="center">
  <img src="assets/negareh-studio-ui.png" width="100%" alt="تصویر زنده استودیوی Next.js 16 نگاره" />
</div>

فایل صوتی یا ویدیو را انتخاب کنید یا با میکروفون ضبط کنید. پس از شنیدن صدا، «تبدیل به متن» را بزنید. زمان هر بخش شما را به همان نقطه در فایل می‌برد. متن را ویرایش و با قالب TXT، SRT، VTT یا JSON ذخیره کنید. فایل ضبط‌شده و ویرایش‌ها فقط در حافظهٔ مرورگر می‌مانند. پیش از بستن صفحه آن‌ها را دانلود کنید. تصویر بالا مربوط به محیط آزمایشی است.

- برای بررسی فایل‌های مدل و وابستگی‌ها از دستورهای زیر استفاده کنید. در صورت نبود فایل‌های پایه یا بسته‌های گفتار، کد خروج ۱ است. این بررسی مدل را بارگذاری نمی‌کند.
- برای تبدیل گفتار، پوشهٔ مدل کامل را در مسیر NEGAREH_MODEL_DIR قرار دهید. نگاره وزن‌های مفقود را دانلود نمی‌کند. برای آموزش محلی نیز گزینهٔ --base-model ./Model را بدهید.
- برای ضبط مرورگر و فایل‌های فشرده، FFmpeg را نصب کنید. برای فایل‌های ۲۴ مگابایتی و بزرگ‌تر، پخش بدون ترسیم موج انجام می‌شود. لغو درخواست در مرورگر لزوماً پردازش سرور را متوقف نمی‌کند.
- برای فعال‌کردن Silero بستهٔ vad و برای KenLM بستهٔ lm را نصب و مسیر فایل مدل زبانی را در NEGAREH_LM_PATH مشخص کنید. سرور را دوباره اجرا کنید و دکمهٔ بررسی اتصال را بزنید.
- سرور پیش‌فرض روی 127.0.0.1:8090 است. اگر NEXT_PUBLIC_NEGAREH_API را به سرور دیگری تغییر دهید فایل برای پردازش به آنجا ارسال می‌شود. فهرست مبدأهای مجاز مرورگر در NEGAREH_ORIGINS قرار دارد.

~~~bash
negareh doctor --json
echo "سلام، نگاره" | negareh normalize --plain
negareh transcribe voice.wav --format srt --out captions.srt
~~~

---

## راهنمای جامع CLI — استفاده (استنتاج) و آموزش (Fine-Tuning)

<div dir="ltr" align="left">

```bash
git clone https://github.com/arshiaseyedjalili/Negareh.git
cd Negareh
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[asr,web,parquet,dev]"

# ۱. مشاهده شناسنامه تاریخی، مشخصات معماری ۳۱۵M و جدول کامل ۴۰ توکن فارسی
negareh info --show-vocab

# ۲. تبدیل فایل صوتی یا ویدیویی جلسه به متن یا زیرنویس (TXT / SRT / VTT / JSON) کاملاً آفلاین
negareh transcribe session_budget.mp4 \
  --model-dir ./Model \
  --checkpoint "./Fine Tuning File/model_epoch_135.pth" \
  --format srt --out session_budget.srt

# ۳. تایپ صوتی زنده و آفلاین با میکروفون
negareh live --model-dir ./Model --window 6.0 --log-file live_minutes.txt

# ۴. آماده‌سازی دیتاست آموزشی: استخراج و برش هوشمند بر اساس سکوت از ویدیوهای جلسات
negareh prepare --media-dir ./raw_videos --out ./dataset/wav_chunks

# ۵. نرمال‌سازی فارسی، ممیزی پوشش ۴۰ توکن و تقسیم Train / Val / Test
negareh prepare --manifest ./dataset/manifest.csv --out ./dataset/splits

# ۶. آموزش و بازآموزی مدل نگاره با AMP FP16 و ذخیره خودکار بهترین WER
negareh train \
  --train-manifest ./dataset/splits/train.csv \
  --val-manifest ./dataset/splits/val.csv \
  --resume "./Fine Tuning File/model_epoch_135.pth" \
  --epochs 30 --batch-size 4 --grad-accum 4 --lr 1e-4 \
  --out ./checkpoints/negareh-v2

# ۷. ارزیابی دقیق WER / CER / RTF و خروجی ONNX و INT8 برای اجرا روی CPU
negareh eval --manifest ./dataset/splits/test.csv --model-dir ./Model --checkpoint ./checkpoints/negareh-v2/best_model.pth
negareh export --model-dir ./Model --checkpoint ./checkpoints/negareh-v2/best_model.pth --format onnx --out ./exports/negareh.onnx

# ۸. اجرای سرور FastAPI و استودیوی وب Next.js 16
negareh serve --port 8090
cd web && npm install && npm run dev
```

</div>

---

## شناسنامه و طراح

- **سفارش‌دهنده:** شورای عالی آموزش و پرورش ایران · **سال ۱۳۹۹ خورشیدی**
- **طراح و مهندس هوش مصنوعی:** **[عرشیا سیدجلیلی (`ArshiaAi`)](https://github.com/arshiaseyedjalili)** — *پسر هوش مصنوعی ایران*
- **مجوز انتشار:** [MIT License](LICENSE)

</div>
