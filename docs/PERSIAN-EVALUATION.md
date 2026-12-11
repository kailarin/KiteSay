<div dir="rtl" lang="fa">

# ارزیابی خوانش تخصصی فارسی

## راه‌اندازی

وابستگی‌های مدل و وابستگی‌های معیارسنجی در دو محیط پایتون جدا نصب می‌شوند. برای اجرای مسیر فارسی روی پردازندهٔ مرکزی از فرمان‌های زیر استفاده کنید. مقدار `PERSIAN_TTS_ASSETS` را روی مسیر مجموعهٔ دارایی‌های محلی پروژه تنظیم کنید. مجموعه شامل `base/` (پیکربندی، مدل کوکورو و جدول صدای آن)، `ava/package/` (بستهٔ تلفظ آوا)، `ava/cache/` (مدل تبدیل نوشتار به آوا)، `ava/pronunciations.json`، `align/` (هم‌ترازساز) و `asr/` (بازشناس فارسی) است. آزمون‌های وابسته به مدل به `base/` و `ava/` نیاز دارند.

</div>

```bash
python3.10 -m venv .venv-persian
.venv-persian/bin/python -m pip install torch==2.10.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cpu
.venv-persian/bin/python -m pip install -r requirements-persian.txt
export PERSIAN_TTS_ASSETS=/absolute/path/to/persian-assets
bash scripts/check_persian.sh
```

<div dir="rtl" lang="fa">

ارتباط صداهای خارجی از طریق `.venv/bin/python` انجام می‌شود مگر آن‌که `--foreign-python` تعیین شود. دارایی‌های راوی پیش‌فرض خارج از Git نگهداری می‌شوند. از یک ایستگاه دارای راوی، بستهٔ دارایی و چکیدهٔ چاپ‌شده را بگیرید. این بسته شامل دارایی‌های فارسی، وزن‌ها و جدول صدای راوی، صداهای خارجی و مدل مرجع است. نصب، چکیدهٔ همهٔ فایل‌ها و تطابق نسخهٔ پروفایل را بررسی می‌کند. برای استفاده از شناساگرهای زبان باینری، نسخهٔ پایتون و معماری دو ایستگاه باید سازگار باشند. [پروفایل راوی](../results/persian-phase2/evaluation-selected-voice-confirmation/voice-one.json)

</div>

```bash
# On the workstation with the installed narrator
python3.14 scripts/persian_assets.py export \
  --assets "$PERSIAN_TTS_ASSETS" --bundle /path/to/persian-narrator-bundle

# In the new checkout, after transferring the bundle and its printed SHA-256
python3.14 scripts/persian_assets.py install \
  --assets "$PERSIAN_TTS_ASSETS" --bundle /path/to/persian-narrator-bundle \
  --manifest-sha256 "$TTS_BUNDLE_SHA256"
```

<div dir="rtl" lang="fa">

## بررسی خوانش تخصصی

بررسی معمول فارسی سه ورودی کوتاه فارسی، فارسی‌ـ‌انگلیسی و فارسی‌ـ‌فرانسوی را با راوی پیش‌فرض روی پردازندهٔ مرکزی تولید می‌کند. این بخش به دارایی‌های کامل راوی و صدای فرانسوی نیاز دارد. فایل‌ها و نتیجهٔ اعتبارسنجی سیگنال در `audio-smoke/` ذخیره می‌شوند. چکیدهٔ هر فایل با خط پایه مقایسه و برابری آن در گزارش ثبت می‌شود. بررسی سخت‌گیرانهٔ چکیده با `bench/check_synthesis_baseline.py --audio-only` اجرا می‌شود.

مجموعه از مدخل‌های [واژه‌نامهٔ تخصصی](SPECIALTY-LEXICON.md) و سناریوهای ثابت برای خواندن عدد، مبلغ، واحد، کد، فرمول، ساعت و شناسه ساخته می‌شود. برای هر حوزه هزار ورودی یکتا تولید می‌شود. نمونه‌های ترکیبی و مجموعهٔ مستقل مالی به آن اضافه می‌شوند. شماره‌های حساب و شبا در سناریوها نمونهٔ ساختگی‌اند.

بررسی متن، صورت‌های گفتاریِ مورد انتظار را به‌ترتیب در خروجیِ مسیر اصلی پیدا می‌کند. بررسی آوا علاوه بر این، تلفظ‌هایی را که آوانویسیِ قطعی دارند در دنبالهٔ آوایی می‌سنجد. آزمون صوتی، تولید سیگنال، سالم بودن دادهٔ صوتی، سکوت و برشِ خروجی را بررسی می‌کند. مرحلهٔ بازشناسی گفتار نیز برای پیدا کردن نمونه‌های نیازمند شنیدن کاربرد دارد.

</div>

```bash
python results/persian-phase2/assess_domain_scale.py corpus \
  --assets "$tts_asset_dir" --out "$tts_evaluation_dir"

python results/persian-phase2/assess_domain_scale.py phones \
  --assets "$tts_asset_dir" --out "$tts_evaluation_dir" --device cuda

python results/persian-phase2/assess_domain_scale.py audio \
  --assets "$tts_asset_dir" --out "$tts_evaluation_dir" --device cuda \
  --checkpoint "$tts_checkpoint" --accent-model "$tts_accent_model"

python results/persian-phase2/assess_domain_scale.py asr \
  --assets "$tts_asset_dir" --out "$tts_evaluation_dir" --device cuda
```

<div dir="rtl" lang="fa">

پیش‌فرض مرحلهٔ صوت، رندرِ همهٔ ورودی‌هایی است که خوانشِ نوشتاری قابل‌قبول و دنبالهٔ آواییِ معتبر دارند. برای نمونه‌گیری متوازن، حجم هر حوزه و سهم جداگانهٔ مالی را می‌توان با گزینه‌های زیر تعیین کرد.

</div>

```text
--audio-per-domain 144 --finance-audio 288
```

<div dir="rtl" lang="fa">

آزمون‌های مالیِ مرجع پیش از نمونه‌های دیگر رندر می‌شوند. فایل صوتیِ بخشی از نمونه‌ها ذخیره می‌شود و سنجهٔ سلامت برای همهٔ نمونه‌های رندرشده ثبت می‌شود. ادامهٔ اجرای صوتی، نتیجه‌های موفقِ همان مدل و همان دنباله‌های آوایی را دوباره استفاده می‌کند. ورودی‌های تازه یا مدلِ متفاوت را در پوشهٔ جدا اجرا کنید تا گزارش اجراها قابل‌مقایسه بماند.

## مجموعهٔ جمله‌های دارای اصطلاح

گزینهٔ `--term-context-total` تعداد کل جمله‌ها را میان حوزه‌ها تقسیم می‌کند. در هر جمله شکل نوشتاری دست‌کم یک مدخل از همان حوزه آمده است. خروجی برای هر جمله مدخل‌ها، حوزه، زیرشاخه و خوانش مورد انتظار را ذخیره می‌کند. بذر ثابت و ورودی یکسان امکان مقایسهٔ دو نسخهٔ برنامه را فراهم می‌کنند.

</div>

```bash
python results/persian-phase2/assess_domain_scale.py corpus \
  --assets "$tts_asset_dir" --out "$tts_evaluation_dir" \
  --term-context-total 100000 --seed 32951

python results/persian-phase2/assess_domain_scale.py written \
  --assets "$tts_asset_dir" --out "$tts_evaluation_dir"
```

<div dir="rtl" lang="fa">

مرحلهٔ آوایی با همان مجموعه اجرا می‌شود. در نمونه‌گیری صوتی، جمله‌های حاوی مدخل‌هایی که هنوز نمونهٔ صوتی ندارند در اولویت قرار می‌گیرند تا سقف هر حوزه پوشش اصطلاحات را محدود نکند. شمار نتیجه‌های آواییِ قابل تطبیق، شمار نمونه‌های رندرشده و نتیجهٔ بازشناسی گفتار در گزارش‌های جداگانه می‌آیند.

مرحله‌های نوشتاری، آوایی و رندر صوت در صورت رد شدن نمونه کد خروج خطا می‌دهند. اگر برای یک نمونه مرجع مستقل آوایی وجود داشته باشد، تصمیم پذیرش از همان مرجع استفاده می‌کند. برای گزارش‌گیری اکتشافی با کد خروج موفق از `--report-only` استفاده کنید.

## آزمون نثر تخصصی و محاوره‌ای

مجموعهٔ `bench/persian_release.json` نمونه‌های دست‌نویس و هدف‌های آواییِ ثبت‌شده در خود پرونده را دارد. بخش `reviewed-development` برای بازتولید خطا و بخش `reviewed-holdout` برای سنجش صورت‌های تازه است. سنجهٔ `independent_phone_matches` هدف‌های آواییِ ثبت‌شده را با خروجی مقایسه می‌کند. سنجهٔ `phone_matches` از خوانش‌های موجود در واژه‌نامهٔ برنامه استفاده می‌کند.

سنجهٔ `unexpected_repetitions` جمله‌هایی را می‌شمارد که در آوای آن‌ها عبارت پشت‌سرهم تکرار شده است و متن جمله تکرار پشت‌سرهم ندارد. برای سنجش افتادگی واژه‌ها و درستی آوای کل جمله، خروجی باید با مرجع آوایی یا شنیداری همان جمله مقایسه شود.

در آزمون پس‌رفت گفتار، `wer` و `cer` نمره‌های قبلی را حفظ می‌کنند. `normalized_wer` و `normalized_cer` صورت ارقام، نگارش عددهای ساده و بزرگی حروف لاتین را یکسان می‌کنند. `spacing_wer` علاوه بر آن، اختلاف فاصله و نیم‌فاصله را در تطابق نویسه‌به‌نویسهٔ حداکثر سه واژه در هر طرف نادیده می‌گیرد. تغییر حرف، حذف واژه یا عوض شدن علامت عدد همچنان جریمه دارد. سنجهٔ فاصله را می‌توان با `--max-spacing-wer` محدود کرد.

`--text-only` فقط خوانش و آوا را می‌سنجد. حالت `--strict` به‌صورت پیش‌فرض هر اختلاف با مرجع کامل آوایی را خطا حساب می‌کند. برای پذیرش اختلافی تعیین‌شده، سقف `--max-phone-error-rate` را تنظیم کنید. آزمون سخت‌گیرانهٔ صوت به گزارش مبنا با بازشناس و نسخهٔ سنجش یکسان یا دو سقف `--max-wer` و `--max-cer` نیاز دارد. در متن فارسی‌ـ‌انگلیسی، زبان بازشناس از پیش فارسی تعیین نمی‌شود.

ارزیابی ناقص، رد شدن بررسی‌ها یا عبور از سقف امتیاز، همراه با گزارش، کد خروج غیرصفر دارد. برای اجرای اکتشافی، `--report-only` را انتخاب کنید تا خطای نمونه‌ها در گزارش ثبت شود و اجرای کامل فرمان کد خروج موفق بدهد.

گزینهٔ `--spoken-references` امتیاز بازشناسی را بر پایهٔ مرجع گفتاری تأییدشده محاسبه می‌کند. فایل مرجع یک شیء جیسون با `status` برابر `approved` و فهرست `references` است. هر سطر شناسهٔ نمونه در `id`، متن ثابت ورودی در `text` و متن گفتاری تأییدشده در `spoken_reference` دارد. [فهرست جمله‌ها و پیشنهادهای تأییدنشده](../bench/spoken-reference-candidates.json)

از نسخهٔ ۶ سنجه، وقتی شکل آوانشان یک حرف لاتین مانند «اِکس» در مرجع آمده باشد، صورت مستقل آن حرف در هر دو متن به همان شکل گفتاری تبدیل می‌شود. ویرگول و دیگر نشانه‌های مجاور مانع تشخیص شکل آوانشان نمی‌شوند. سنجهٔ خام همچنان بر اساس شکل نوشتاری محاسبه می‌شود.

شناسهٔ بازشناس، چکیدهٔ وزن‌ها و پیکربندی‌ها، نسخهٔ بسته‌های وابسته به رمزگشایی، نرخ‌های صدا، روش قطعه‌بندی و تنظیمات موتور را ثبت می‌کند. برای ویسپر محلی، چکیدهٔ برنامه و کتابخانه‌هایی که ابزار `ldd` پیدا می‌کند نیز ثبت می‌شود. برای مقایسهٔ سخت‌گیرانه، خط پایه را با نسخهٔ تازهٔ ارزیاب تهیه کنید. می‌توانید همان فایل‌های صوتی را با `--reuse-audio` دوباره بسنجید.

برای جدا کردن تأثیر بازشناس از تولید صدا، `--reuse-audio` را با گزارش اجرای قبلی و پوشهٔ خروجی تازه اجرا کنید. بازشناس پیش‌فرض از سه مسیر رمزگشایی استفاده می‌کند. برای اجرای قابل‌مقایسه با رمزگشایی قدیمی `--asr-beams 1` را تعیین کنید. می‌توان برنامهٔ محلی ویسپر و فایل وزن آن را نیز معرفی کرد. افت خطا روی همان فایل‌ها به تغییر بازشناس یا سنجش مربوط است. برای بررسی تولید صدا، ضبط طبیعیِ هم‌متن و صدای تولیدی را با تنظیمات یکسان بازشناس مقایسه کنید.

</div>

```bash
python results/persian-phase2/assess_domain_scale.py phones \
  --assets "$tts_asset_dir" --out "$tts_evaluation_dir" --device cuda \
  --corpus bench/persian_release.json

python results/persian-phase2/assess_spoken_regression.py \
  --assets "$tts_asset_dir" --profile "$tts_voice_profile" \
  --out "$tts_evaluation_dir" --device cpu --text-only --strict

python results/persian-phase2/assess_spoken_regression.py \
  --assets "$tts_asset_dir" --profile "$tts_voice_profile" --device cpu \
  --reuse-audio "$tts_audio_evaluation_dir/report.json" --out "$tts_rescored_dir" \
  --asr-cli "$whisper_cli" --asr-model "$whisper_weights"
```

<div dir="rtl" lang="fa">

## خواندن سند

گزینهٔ `--text-file` یک فایل متنی با کدگذاری یو‌تی‌اف‌۸ می‌خواند. جمله‌های بلند در فاصلهٔ میان واژه‌ها و بیرون از محدودهٔ فرمول، کد، شناسه یا مبلغ شکسته می‌شوند. عنوان شناسه و قرینهٔ مورد استفاده برای خواندن زمان، سرواژه، ارز یا واحد پایه در همان قطعه می‌مانند. قطعه‌ای که پس از تبدیل به آوا هنوز بلند باشد، در صورت وجود مرز امن دوباره تقسیم می‌شود. سطرهای مستقلِ صفحه‌آرایی، سه‌نقطه و شکلک از برنامهٔ خوانش کنار گذاشته می‌شوند. مسیر فایل صوتی باید با مسیر فایل‌های ورودی فرق داشته باشد و نوشتن آن پس از تکمیل خوانش انجام می‌شود.

</div>

```bash
python results/persian-phase2/synthesize.py \
  --assets "$tts_asset_dir" --checkpoint "$tts_checkpoint" \
  --source reference --voice-mix 1 1 --speed .73 \
  --delivery dialogue --style auto --register colloquial --intensity .8 \
  --accent-model "$tts_accent_model" --accent-strength .6 --preserve-pauses \
  --text-file "$tts_document" --out "$tts_output" --device cuda
```

<div dir="rtl" lang="fa">

اگر یک شناسه یا فرمول بسیار بلند مرز امنی برای تقسیم نداشته باشد، برنامه خطای ورودی می‌دهد. قطعهٔ مشکل‌دار را می‌توان در متن به چند جزء معنادار تقسیم کرد.

برای خوانش محاوره‌ای با مرز مشخص‌تر میان واژه‌های متصل با کسرهٔ اضافه، `--register colloquial-clear` را انتخاب کنید. کسره و دیگر آواها حفظ می‌شوند و مدل صوتی برای مرز واژه نشانهٔ جداگانه دریافت می‌کند. این حالت برای بخش پایانی واژه‌هایی مانند «زمینهٔ» به واکه و آوای «ی» زمان بیشتری می‌دهد، اگر زمان پیش‌بینی‌شده برای آن‌ها کوتاه باشد.

## خواندن متن چندزبانه

برای خواندن فارسی و انگلیسی با یک گوینده، گزینهٔ `--shared-speaker` را همراه با `--foreign-voices` به فرمان تولید صوت اضافه کنید. تلفظ انگلیسی آمریکایی و بریتانیایی از روی متن محاسبه می‌شود. آواهای فارسی و انگلیسی جمله تا سقف ۵۱۰ نشانه در یک نوبت با همان گوینده خوانده می‌شوند. اگر مسیر تشخیص زبان، زبان دیگری را برگرداند، این حالت نام زبان پشتیبانی‌نشده را گزارش می‌کند. با `--voice-file` و `--voice-mix 1 1` می‌توان صدای هر دو زبان را با هم تغییر داد.

پروفایل پیش‌فرض برای جملهٔ دارای زبانی خارج از فارسی و انگلیسی، از صداهای محلی همان جمله استفاده می‌کند. جمله‌های دیگر همچنان می‌توانند با صدای مشترک خوانده شوند. `--no-shared-speaker` صداهای محلی را برای کل ورودی فعال می‌کند.

گزینهٔ `--foreign-voices` فهرست صداهای محلی را به مسیر خواندن جمله، فایل و گفت‌وگو اضافه می‌کند. صداهای خارجی در پوشه‌های جدا بر پایهٔ شناسهٔ زبان و منطقه قرار دارند. پروندهٔ منبع هر پوشه مشخصات بسته را ثبت می‌کند. مسیر پردازش فارسی از همان صدای انتخاب‌شدهٔ کاربر استفاده می‌کند و پردازش صداهای خارجی در فرایند محلی شرپا انجام می‌شود. در متن ترکیبی، بلندی قطعه‌های خارجی با درنظرگرفتن شدت گفتار فارسی و سقف دامنه تنظیم می‌شود.

نوشته‌های دارای خط متمایز، واژه‌های آشنا و عبارت‌های لاتین با قرینهٔ کافی می‌توانند مستقیماً در متن فارسی بیایند. برای نام خاص، متن کوتاهِ مبهم، زبان‌های هم‌خط و انتخاب گونهٔ منطقه‌ای از برچسبی مانند `[[fr-FR:Jean]]` یا `[[en-GB:Z]]` استفاده کنید. در واژه‌های لاتینِ مبهم، پیش‌فرض انگلیسی آمریکایی است و با `--foreign-default` می‌توان آن را تغییر داد. متن فارسیِ دارای برچسب `fa` یا `fa-IR` از مسیر صدای فارسی می‌گذرد. تشخیص آماری عبارت‌های لاتین در صورت نصب شناساگرهای محلی در پوشهٔ `deps` کنار فهرست صداها فعال است.

فرمول‌های نشانه‌گذاری‌شده، کد، نشانی وب و خوانش ساختاریِ مبلغ و واحد در مسیر فارسی خوانده می‌شوند. برای نمونه، تفاوت تلفظ رقم واحد پول و انتخاب نوع خواندن یک سرواژه همچنان از قرینهٔ فارسی استفاده می‌کند.

</div>

```bash
python results/persian-phase2/synthesize.py \
  --assets "$tts_asset_dir" --checkpoint "$tts_checkpoint" \
  --source reference --voice-mix 1 1 --speed .73 \
  --delivery dialogue --style auto --register colloquial --intensity .8 \
  --accent-model "$tts_accent_model" --accent-strength .6 --preserve-pauses \
  --foreign-voices models/multilingual/voices.json \
  --text 'او گفت bonjour و بعد حرف [[en-GB:Z]] را خواند.' \
  --out "$tts_output" --device cuda

python results/persian-phase2/assess_multilingual.py \
  --cases bench/multilingual_reading.tsv \
  --voices models/multilingual/voices.json \
  --count 100000 --out "$tts_evaluation_dir"
```

<div dir="rtl" lang="fa">

ارزیابیِ صد هزار ورودی، دنبالهٔ زبان و محدودهٔ ترکیب‌های خارجی را با مرجع همان ورودی مقایسه می‌کند. بخشی از ورودی‌ها برچسب صریح دارند و بخشی تشخیص خودکار را می‌آزمایند. گزارش صوتیِ نمونه‌ها برای بررسی مدت، دادهٔ صوتی و برش دامنه به کار می‌رود. برای بررسی دقیق تلفظ و طبیعی بودنِ تغییر زبان، خود فایل‌های صوتیِ نمونه را مرور کنید.

## آزمایش یک گوینده برای زبان‌های بیشتر

فرمان آزمایشی اُمنی‌ویس متن ترکیبی را با یک نمونهٔ صوتی و رونوشت دقیق آن می‌خواند. می‌توان یک واژه، جمله یا فایل متنی به آن داد. برای ورودیِ تک‌زبانه یا برای زبان بخش‌های بدون برچسب، از `--language` استفاده کنید. در متن ترکیبیِ بدون برچسب، مدل زبان را از متن استنباط می‌کند. برای واژهٔ مبهم یا جمله‌ای که زبانش مشخص است، برچسب `[[de:Gift]]` زبان همان بخش را تعیین می‌کند. بخش‌های برچسب‌دار با همان نمونهٔ مرجع جداگانه خوانده می‌شوند و در یک فایل صوتی به هم می‌پیوندند. اگر مدل گونهٔ منطقه‌ایِ برچسب را نداشته باشد، شناسهٔ زبان پایه را به کار می‌برد.

پوشش اعلام‌شدهٔ مدل ۶۴۶ زبان است و تلفظ در تغییر زبانِ داخل جمله باید با نمونه‌های شنیداری ارزیابی شود. مجوز وزن‌ها استفادهٔ غیرتجاری را مجاز می‌داند. [فهرست زبان‌ها](https://arxiv.org/html/2604.00688v1#A4) و [مجوز وزن‌ها](https://huggingface.co/k2-fsa/OmniVoice#license).

برای اجرای محلی از محیط جداگانهٔ پایتون ۳٫۱۲ استفاده کنید. دستور نصب زیر برای کارت گرافیک انویدیا با پشتیبانی از کودا ۱۲٫۸ است. در این ایستگاه، محیط محلی `.venv-omnivoice-shared` با پای‌تورچ ۲٫۱۰ نیز آزموده شده است. نمونهٔ صوتی در مثال، صدای منتخب «پ» است. با `--text-file` می‌توانید متن را از پروندهٔ یونیکد بخوانید.

</div>

```bash
python3.12 -m venv .venv-omnivoice
.venv-omnivoice/bin/python -m pip install 'torch==2.8.0+cu128' 'torchaudio==2.8.0+cu128' \
  --extra-index-url https://download.pytorch.org/whl/cu128
.venv-omnivoice/bin/python -m pip install 'omnivoice==0.2.1'
.venv-omnivoice/bin/hf download k2-fsa/OmniVoice \
  --revision 3fc979d1cd72492cd679c5ac2611e0d7ac047ba1 --local-dir models/omnivoice

phase=results/persian-phase2
.venv-omnivoice/bin/python "$phase/synthesize_multilingual.py" --device cuda \
  --reference-audio "$phase/evaluation-pe-acoustic/listening/talk-base.wav" \
  --reference-text 'هنوز بیداری؟ فکر کردم خوابیدی. بیا اینجا، گوش کن. صدای بارون رو می‌شنوی؟' \
  --text 'سارا گفت روی Save بزن. بعد به آلمانی گفت Auf Wiedersehen و رفت.' \
  --out "$phase/evaluation-omnivoice/mixed.wav"
```

<div dir="rtl" lang="fa">

## پروفایل اختصاصی گویندهٔ مانا

در نسخهٔ آزمایشی، فقط بردار صوتی گوینده با ضبط‌های مانا تنظیم می‌شود. وزن‌های مدل تولید گفتار ثابت‌اند. از ۶۴ ضبط برای آموزش، ۱۲ ضبط از مقاله‌های دیگر برای انتخاب مرحله و ۱۲ ضبط از مجموعهٔ آزمون برای ارزیابی استفاده می‌شود. مرحلهٔ ۱۶۰ روی مجموعهٔ آزمون به میانگین شباهت کسینوسی ۰٫۶۰۸ رسید. پروفایل مرجع پیش از تنظیم ۰٫۵۶۰ و صدای ۱ برابر ۰٫۳۸۷ بود. این اندازه‌گیری شباهت صوتی را با مدل بازشناسی گوینده می‌سنجد. طبیعی بودن بیان و کیفیت تغییر زبان را با نمونه‌های شنیداری ارزیابی کنید. [روش استخراج بردار گوینده در وی‌اسپیکر](https://github.com/wenet-e2e/wespeaker/blob/master/wespeaker/bin/infer_onnx.py)

آموزش پروفایل به بستهٔ پایتونی `onnx` و مدل محلی وی‌اسپیکر نیاز دارد. فایل `voice.pt` حاصل را با `--voice-file` و `--voice-mix 1 1` به فرمان تولید صوت بدهید. برای جملهٔ فارسی‌ـ‌انگلیسی، `--shared-speaker` را همراه فهرست صداها فعال کنید.

</div>

```bash
python results/persian-phase2/fit_speaker.py \
  --assets "$tts_asset_dir" --checkpoint "$tts_checkpoint" \
  --speaker-model models/speaker-evaluation/wespeaker_en_voxceleb_resnet34_LM.onnx \
  --out "$tts_voice_dir" --device cuda
```

<div dir="rtl" lang="fa">

## ریتم واژه در صدای «پ»

صدای «پ» همان پروفایل انتخاب‌شده در آزمون شنیداری است. مدل زمان‌بندی با ۳۴۱۱ ضبط مانا آموزش دیده است. در آزمون ۴۸ قطعهٔ جدا، خطای میانگین مدت نسبی ۲۹۰ واژه از ۱۰۹ به ۷۶ میلی‌ثانیه رسید. خطای نویسه‌ای بازشناسی گفتار در همان مقایسه از ۶٫۵۴ به ۷٫۲۳ درصد افزایش یافت. برای ارزیابی شنیداری، صفحهٔ محلی روایت، پرسش و پاسخ، متن فارسی‌ـ‌انگلیسی و جفت‌های دارای ضبط انسانی را با بلندی همسان ارائه می‌کند.

</div>

```bash
phase=results/persian-phase2
python "$phase/synthesize.py" --assets "$tts_asset_dir" \
  --source reference --checkpoint "$phase/training-acoustic-phones-reference/step-480.pth" \
  --voice-file "$phase/evaluation-mana-narrator/timbre-trial/medium.pt" --voice-mix 1 1 \
  --speed .78 --style auto --delivery dialogue --register colloquial --intensity .68 \
  --preserve-pauses --accent-model "$phase/training-natural-accent/accent.pth" --accent-strength .6 \
  --timing-model "$phase/training-pe-word-rhythm/timing.pth" --timing-strength .45 \
  --foreign-voices models/multilingual/voices.json --shared-speaker \
  --text "$tts_text" --out "$tts_output"

python3 scripts/serve-listening.py --port 8842 \
  --page "$phase/evaluation-pe-natural/listening/index.html"
```

<div dir="rtl" lang="fa">

## بیان روایی صدای «پ»

حالت `narration` برای روایت و گفتار پیوسته، فراز و فرود الگوی جملهٔ خبری را ملایم‌تر می‌کند و فاصلهٔ میان جمله‌ها را کوتاه‌تر می‌سازد. در سه دور تنظیم، حالت روایی با سرعت ۰٫۷۳ و شدت بیان ۰٫۸ بهترین نتیجهٔ بازشناسی را در آزمون نهایی داشت. خطای نویسه‌ای آن روی ۵۲ قطعهٔ مانا ۶٫۰۳٪ بود. این خطا برای صدای «پ» اولیه ۶٫۰۶٪ و برای نسخهٔ پیشین با تنظیم ریتم واژه ۷٫۴۷٪ بود. در آزمون تکمیلی ۲۷ قطعه‌ای، مقادیر به‌ترتیب ۴٫۶۸٪، ۵٫۰۲٪ و ۵٫۹۴٪ بود.

نسخهٔ آزمایشی مدل فراز و فرود نیز از ۳۰۰۰ ضبط مانا آموزش دیده است و موقعیت آوا در بند و نزدیکی به پایان پرسش را در نظر می‌گیرد. در تنظیم برگزیده، مدل فراز و فرود قبلی به‌کار می‌رود. نمونه‌های انسانی و مصنوعی با بلندی همسان برای ارزیابی شنیداری در صفحهٔ محلی در دسترس‌اند.

</div>

```bash
phase=results/persian-phase2
python "$phase/synthesize.py" --assets "$tts_asset_dir" \
  --source reference --checkpoint "$phase/training-acoustic-phones-reference/step-480.pth" \
  --voice-file "$phase/evaluation-mana-narrator/timbre-trial/medium.pt" --voice-mix 1 1 \
  --speed .73 --style auto --delivery narration --register colloquial --intensity .8 \
  --preserve-pauses --accent-model "$phase/training-natural-accent/accent.pth" --accent-strength .6 \
  --foreign-voices models/multilingual/voices.json --shared-speaker \
  --text "$tts_text" --out "$tts_output"

python3 scripts/serve-listening.py --port 8843 \
  --page "$phase/evaluation-pe-refined/listening/index.html"
```

<div dir="rtl" lang="fa">

## پخش نمونه‌های محلی

پخش‌کنندهٔ محلی فایل صوتی را با امکان جابه‌جایی در خط زمان به مرورگر می‌دهد. دکمهٔ «پخش از خروجی سیستم» همان نمونه را روی دستگاه صوتی پیش‌فرض لینوکس پخش می‌کند و به `pw-play` نیاز دارد. صفحه پس از اجرای فرمان زیر روی درگاه محلی ۸۸۳۸ در دسترس است.

</div>

```bash
python3 scripts/serve-listening.py
```

<div dir="rtl" lang="fa">

اگر صفحهٔ نمونهٔ چندزبانه موجود نباشد، پخش‌کننده فایل‌های صوتی معیارسنجی را از `results/audio` نمایش می‌دهد. می‌توان پوشهٔ دیگری را با `--audio-dir` یا یک صفحهٔ موجود را با `--page` معرفی کرد. برای اجرای سرویس نمونهٔ لینوکس، فایل تنظیمات `~/.config/tts/listening.env` باید مقدار مسیر مطلق اسکریپت و صفحهٔ شنیداری را داشته باشد.

</div>

```ini
TTS_LISTEN_SCRIPT=/absolute/path/to/TTS/scripts/serve-listening.py
TTS_LISTEN_PAGE=/absolute/path/to/listening/index.html
```

<div dir="rtl" lang="fa">

## قالب ثابت آزمون شنیداری کور

آزمون‌های شنیداری فارسی در همان صفحهٔ وب محلیِ [آزمون شنیداری](http://127.0.0.1:17684/) اجرا می‌شوند. متن گفتاریِ آمادهٔ تولید کنار هر جفت نمایان است و صداها با «الف» و «ب» نمایش داده می‌شوند. ترتیب حالت‌ها در هر آزمون تصادفی و در کل جفت‌ها متوازن است. کلید هر آزمون کنار نتایج آن نگهداری می‌شود و تا ثبت پاسخ‌ها در صفحه نمایش داده نمی‌شود.

دکمه‌های پخش از خروجی قابل‌انتخاب سیستم و سرویس صدای پایپ‌وایر استفاده می‌کنند. انتخاب نسخهٔ دارای ایراد و یادداشت واژه در فرم ثبت می‌شود و پاسخ‌ها را می‌توان کپی یا در فایل متنی ذخیره کرد. برای آزمون تازه، ترتیب آزمون‌های قبلی و پاسخ‌های آن‌ها را با شناسهٔ همان آزمون نگه دارید. ترجیح شنیداری و گزارش ایراد مشخص تلفظ، دو نتیجهٔ مستقل‌اند.

صفحهٔ فعلی را می‌توان با فرمان زیر روی همان نشانی راه‌اندازی کرد. این فرمان به بستهٔ صوتی محلی آزمون، پایتون سیستم و `pw-play` نیاز دارد.

</div>

```bash
python3 results/persian-phase2/evaluation-blind-pronunciation-8/listening-web.py
```
