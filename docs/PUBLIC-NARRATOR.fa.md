<div dir="rtl" lang="fa">

# راوی عمومی KiteSay

[English](PUBLIC-NARRATOR.md) · **فارسی**

این نسخه روی پردازندهٔ مرکزی لینوکس اجرا می‌شود و پس از نصب به اینترنت نیاز ندارد. وزن‌ها و شکل خوانش فارسی مانند نمایهٔ انتخاب‌شدهٔ پژوهشی هستند. نمایهٔ عمومی برای زبان‌های دیگر از موتور آزاد ای‌اسپیک (eSpeak NG) استفاده می‌کند. این صداها مصنوعی‌ترند و در بعضی زبان‌ها یک گویش عمومی جای گویش منطقه‌ای را می‌گیرد. خوانش انگلیسی در جملهٔ فارسی می‌تواند با همان صدای راوی انجام شود.

نسخهٔ ۰٫۲٫۰ از همان وزن‌های نسخهٔ ۰٫۱٫۰ استفاده می‌کند. نمایهٔ عمومی تازه‌ترین تنظیمات راوی فارسی را برای کاهش خش تناوبی، تعدیل شروع‌های نفس‌آلود، کاهش نویز بخش‌های کم‌صدا و نرم کردن لبهٔ مکث‌ها فعال می‌کند.

## دریافت و راه‌اندازی

به پایتون ۳٫۱۰ و ای‌اسپیک ۱٫۵۲ یا جدیدتر نیاز دارید. ای‌اسپیک را با بستهٔ سیستم‌عامل نصب کنید. فرمان‌های زیر برای اوبونتو از ریشهٔ مخزن اجرا می‌شوند.

</div>

```bash
sudo apt install espeak-ng
python3.10 -m venv .venv-kitesay
.venv-kitesay/bin/python -m pip install torch==2.10.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cpu
.venv-kitesay/bin/python -m pip install -r requirements-persian.txt

curl -fLO https://github.com/kailarin/KiteSay/releases/download/v0.2.0/KiteSay-0.2.0-weights.tar.gz
curl -fLO https://github.com/kailarin/KiteSay/releases/download/v0.2.0/KiteSay-0.2.0-weights.tar.gz.sha256
sha256sum -c KiteSay-0.2.0-weights.tar.gz.sha256 &&
  tar -xzf KiteSay-0.2.0-weights.tar.gz &&
  sha256sum -c models/kitesay-open/SHA256SUMS
```

<div dir="rtl" lang="fa">

## تولید گفتار

برای بخش‌های چندزبانه، زبان را می‌توان با برچسبی مانند `[[fr-FR:Bonjour]]` صریح تعیین کرد. [فهرست زبان‌ها](../bench/public-voices.json)

</div>

```bash
.venv-kitesay/bin/python results/persian-phase2/synthesize.py \
  --profile bench/public-narrator.json \
  --assets models/kitesay-open \
  --foreign-python .venv-kitesay/bin/python \
  --text 'سلام، به کایت‌سِی خوش آمدید. [[fr-FR:Bonjour]]' \
  --out kitesay.wav
```

<div dir="rtl" lang="fa">

## منشأ و مجوز بسته

وزن‌های تنظیم‌شدهٔ KiteSay، جدول صدای راوی و مدل‌های ریتم و فراز و فرودِ پروژه تحت [مجوز آپاچی ۲٫۰](../LICENSE) منتشر می‌شوند. بسته شامل وزن‌های مبنای آوا و واژه‌آوانویس نیز هست و اعلان‌های ناشران را در `models/kitesay-open/licenses/` حفظ می‌کند. ای‌اسپیک وابستگی سیستمی با مجوز جی‌پی‌ال ۳ یا جدیدتر است. [آوا ۸۲ میلیون پارامتری](https://huggingface.co/xmanii/Ava-82M/tree/24160e40cf970dc1b3dc245184e45d48e0fe89a9) · [واژه‌آوانویس فارسی](https://huggingface.co/MahtaFetrat/Homo-GE2PE-Persian/tree/9587f1e7966e41eaa0c514453cff7fb89db3473e) · [ای‌اسپیک](https://github.com/espeak-ng/espeak-ng)

دادهٔ آموزش تنظیم فارسی از مجموعهٔ مانا آمده است. نسخهٔ ثابت داده در اسکریپت دریافت مشخص است و آماده‌ساز، نمونه‌ها را بر اساس کیفیت و مدت فیلتر و به ۲۴ کیلوهرتز تبدیل می‌کند. دستورهای آماده‌سازی در راهنمای اصلی آمده‌اند. تنظیم صوتی با مقدارهای ثبت‌شده در گزارش آزمایش انجام شد. وزن نهایی حاصل درون‌یابی رمزگشای مدل پایه با یکی از مراحل تنظیم است. مدل‌های ریتم و فراز و فرود نیز اسکریپت‌های آموزش جداگانه دارند. [دادهٔ مانا](https://huggingface.co/datasets/MahtaFetrat/Mana-TTS/tree/698f7f7bfe7a8fc665e9c4c0ca9eea7e0d49f64f) · [آماده‌ساز داده](../prep/prepare_manatts.py) · [گزارش تنظیم صوتی](../results/persian-phase2/mana-acoustic-comparison.json) · [آموزش ریتم](../results/persian-phase2/learned_timing.py) · [آموزش فراز و فرود](../results/persian-phase2/learned_delivery.py)

کد و تنظیمات موجود مربوط به آماده‌سازی و تنظیم KiteSay در این مخزن‌اند. آموزش از صفر وزن‌های پایه به مستندات و دارایی‌های پروژه‌های بالادستی وابسته است. [راهنمای پژوهشی](PERSIAN-EVALUATION.md)

[چکیده‌های فایل‌های ورودی بسته](../bench/public-narrator-assets.json) و [بسته‌ساز](../scripts/build_public_narrator.py) امکان بررسی یا ساخت دوبارهٔ بسته از همین وزن‌ها را فراهم می‌کنند.

</div>
