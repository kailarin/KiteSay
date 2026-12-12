<div dir="rtl" lang="fa">

# پروژهٔ KiteSay

[English](README.md) · **فارسی**

**KiteSay** نام انتخاب‌شده برای مدل تبدیل متن به گفتارِ کایلارین (Kailarin) است. این مدل در دست توسعه است.

این مخزن شامل معیارسنجی مدل‌های سبک فارسی و انگلیسی، مسیر پژوهشی خوانش فارسی و چندزبانه، و ابزارهای آماده‌سازی داده و ارزیابی گفتار است.

## اجرای راوی عمومی روی لینوکس

راوی فارسی و خوانش فارسی‌ـ‌انگلیسی با وزن‌های KiteSay اجرا می‌شوند. برای بخش‌های گفتار به زبان‌های دیگر، نسخهٔ عمومی از ای‌اسپیک (eSpeak NG) استفاده می‌کند. [دریافت وزن‌ها، نصب و نمونهٔ اجرا](docs/PUBLIC-NARRATOR.fa.md)

## معیارسنجی روی لینوکس

برای معیارسنجی از پایتون ۳٫۱۴ استفاده کنید. مدل‌ها در نسخهٔ Git نگهداری نمی‌شوند. فرمان دریافت، نسخه‌های بسته‌بندی‌شدهٔ شرپا را در `models/` قرار می‌دهد و بسته‌های کامل موجود را دوباره دریافت نمی‌کند. گزینهٔ `--commercial-only` مجموعه را به بسته‌های کوکورو و کیتن با مجوز اعلام‌شدهٔ آسان‌گیر محدود می‌کند.

</div>

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.txt
.venv/bin/python -I bench/run_bench.py --fetch-models --commercial-only
.venv/bin/python -I bench/run_bench.py --commercial-only --out results/audio
```

<div dir="rtl" lang="fa">

برای مقایسهٔ پژوهشی همهٔ مدل‌ها روی پردازندهٔ مرکزی، بسته‌ها را با `--fetch-models` دریافت کنید و سپس `scripts/run_all.sh cpu` را اجرا کنید. چکیدهٔ فایل‌های مورد استفاده با نسخهٔ ثبت‌شده تطبیق داده می‌شود. پس از دریافت جایگزین معتبر، نسخهٔ محلی ناقص در پوشه‌ای جدا نگهداری می‌شود. معیارسنجی هر مدل در فرایند جدا انجام می‌شود. پس از موفقیت همهٔ مدل‌های انتخاب‌شده، صداها و گزارش‌ها یکجا در `results/benchmark` منتشر می‌شوند. برای خواندن چند فایل از یک اجرا، مسیر واقعی این پوشه را یک‌بار تعیین کنید و از `audio/` و `summary/` همان نسخه بخوانید.

آزمون پردازندهٔ گرافیکی به لینوکس ۶۴ بیتی روی معماری ایکس۸۶ و درایور سازگار با کودا ۱۳ نیاز دارد. بستهٔ باینری شرپا از فهرست رسمی دریافت می‌شود و پیش از نصب با چکیدهٔ ثبت‌شده در مخزن تطبیق داده می‌شود. [فهرست بسته‌های شرپا](https://k2-fsa.github.io/sherpa/onnx/cuda.html)

</div>

```bash
read -r checksum wheel < third_party/wheels/SHA256SUMS
wheel_name=${wheel##*/}
wheel_url="https://huggingface.co/csukuangfj2/sherpa-onnx-wheels/resolve/main/cuda/1.13.8/${wheel_name//+/%2B}"
curl --fail --location --retry 3 "$wheel_url" --output "$wheel.part" &&
  printf '%s  %s\n' "$checksum" "$wheel.part" | sha256sum -c - &&
  mv -- "$wheel.part" "$wheel"
sha256sum -c third_party/wheels/SHA256SUMS &&
  python3.14 -m venv .venv-gpu &&
  .venv-gpu/bin/python -m pip install -r requirements-gpu.txt
scripts/run_all.sh cuda
```

<div dir="rtl" lang="fa">

## اجرای داکر

پس از دریافت مدل کیتن از فرمان راه‌اندازی، سرویس زیر آن را روی پردازندهٔ مرکزی معیارسنجی می‌کند. فایل‌های مدل هنگام اجرا از مسیر محلی و به شکل فقط‌خواندنی متصل می‌شوند. می‌توان مسیر جداگانه‌ای را با متغیر `TTS_MODELS_DIR` معرفی کرد. فایل‌های صوتی و گزارش در حجم `results` نوشته می‌شوند. [پیکربندی داکر](compose.yaml)

</div>

```bash
docker compose up --build -d
docker compose logs benchmark
```

<div dir="rtl" lang="fa">

برای سنجش پژوهشی مدل فارسی در داکر، ابتدا بستهٔ همان مدل را دریافت کنید و مدل را در فرمان اجرا صریح مشخص کنید.

</div>

```bash
.venv/bin/python -I bench/run_bench.py --fetch-models --only piper-fa-amir
docker compose run --rm benchmark --threads 2 --repeats 1 --only piper-fa-amir
```

<div dir="rtl" lang="fa">

## خوانش و آزمون فارسی

وابستگی‌های این مسیر در محیط جداگانه با پایتون ۳٫۱۰ نصب می‌شوند. برای پخش نمونه‌های مرحلهٔ معیارسنجی می‌توان مستقل از محیط مدل، `python3 scripts/serve-listening.py` را اجرا کرد. ساختار دارایی‌ها، فرمان تولید گفتار و روش ارزیابی در راهنمای فارسی آمده است. [راهنمای خوانش و ارزیابی فارسی](docs/PERSIAN-EVALUATION.md)

## آماده‌سازی داده

دادهٔ مانا در مسیر محلی ذخیره می‌شود. دریافت مجموعهٔ کامل به فضای کافی برای دادهٔ خام و خروجی آماده‌سازی نیاز دارد. اسکریپت دریافت از نسخهٔ ثابت مجموعه استفاده می‌کند و فایل‌های گم‌شده یا خراب را با وضعیت خطا گزارش می‌کند.

</div>

```bash
python3.14 -m venv .venv-tools
.venv-tools/bin/python -m pip install -r requirements-data.txt
scripts/download_manatts.sh
.venv-tools/bin/python prep/prepare_manatts.py --quality high
```

<div dir="rtl" lang="fa">

آماده‌ساز مانا صدا را دسته‌به‌دسته می‌خواند و `metadata.csv` و `wavs/` هر اجرا را یکجا منتشر می‌کند. برای خواندن چند فایل از یک نسخه، مسیر `--out` را یک‌بار به مسیر واقعی آن تبدیل کنید و همهٔ فایل‌ها را از همان پوشه بخوانید. اجرای تازه نسخه‌های قبلی را در پوشه‌های پنهان کنار `--out` نگه می‌دارد. مهاجرت پوشهٔ خروجی قدیمی به پشتیبانی سامانهٔ فایل لینوکس از تعویض اتمی مسیر نیاز دارد.

## اجرای همهٔ آزمون‌ها

فرمان `bash scripts/check_all.sh` آزمون‌های معیارسنجی، آماده‌سازی داده، ابزارها و بررسی نوشتاری، آوایی و صوتی فارسی را اجرا می‌کند. محیط‌های پیش‌فرض `.venv`، `.venv-tools` و `.venv-persian` هستند و وابستگی‌های آن‌ها به‌ترتیب در `requirements-cpu.txt`، `requirements-data.txt` و `requirements-persian.txt` ثبت شده‌اند. در صورت نیاز، مسیر مفسرها را با `TTS_BENCH_PYTHON`، `TTS_DATA_PYTHON` و `TTS_PERSIAN_PYTHON` تعیین کنید. مسیر دارایی‌های راوی از `PERSIAN_TTS_ASSETS` خوانده می‌شود. آرگومان اختیاری فرمان، پوشهٔ گزارش فارسی را تعیین می‌کند. [راهنمای محیط فارسی](docs/PERSIAN-EVALUATION.md)

### آزمون پیوسته

گردش‌کار گیت‌هاب هنگام فرستادن شاخه و درخواست ادغام، آزمون‌های مستقل از داراییِ معیارسنجی، ابزارها، آماده‌سازی داده و تولید فارسی را اجرا می‌کند. [تعریف گردش‌کار](.github/workflows/checks.yml)

برای آزمون کاملِ وابسته به دارایی، گردش‌کار را روی شاخهٔ `main` با گزینهٔ `narrator` دستی اجرا کنید. میزبان لینوکسی اختصاصی با برچسب `tts-assets` باید سه محیط پایتون را داشته باشد و مسیر مطلق مفسرها در متغیرهای مخزن `TTS_BENCH_PYTHON`، `TTS_DATA_PYTHON` و `TTS_PERSIAN_PYTHON` ثبت شود. متغیر `TTS_CI_BUNDLE` مسیر بستهٔ دارایی روی همان میزبان و `TTS_CI_BUNDLE_SHA256` چکیدهٔ فهرست اعلام‌شده هنگام صدور آن است. گردش‌کار بسته را راستی‌آزمایی و سپس `scripts/check_all.sh` را اجرا می‌کند. [روش صدور بستهٔ راوی](docs/PERSIAN-EVALUATION.md)

## [مشارکت‌کنندگان](https://github.com/kailarin/KiteSay/graphs/contributors)

- [علی متقی](https://github.com/alimotaghi)

## مجوز کد پروژه

کد متعلق به کایلارین تحت [مجوز آپاچی ۲٫۰](LICENSE) عرضه می‌شود. وزن‌های مدل، بسته‌های صوتی و داده‌های اشخاص ثالث تحت شرایط مجوز ناشران خود عرضه می‌شوند.

## دامنهٔ استفادهٔ تجاری

صدای کردی برفین‌ـ‌رناس و وزن‌های اُمنی‌ویس مجوز غیرتجاری دارند. دادهٔ آموزش لِسَک طبق قرارداد ناشر برای استفادهٔ پژوهشی عرضه شده است. کارت‌های صدای امیر، گنجی، گنجی ادبی و رضا ابراهیم زنجیرهٔ تنظیم از لِسَک را نشان می‌دهند. این صداها در مجموعهٔ پژوهشی معیارسنجی قرار دارند و احراز مجوز استفاده از وزن‌های مشتق برای انتشار تجاری جداگانه لازم است. [کارت صدای کردی](https://huggingface.co/rhasspy/piper-voices/blob/main/ku/ku_TR/berfin_renas/medium/MODEL_CARD) · [مجوز اُمنی‌ویس](https://huggingface.co/k2-fsa/OmniVoice#license) · [قرارداد دادهٔ لِسَک](https://www.cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/license.html)

</div>
