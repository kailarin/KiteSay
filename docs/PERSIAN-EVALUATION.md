<div dir="rtl" lang="fa">

# ارزیابی خوانش تخصصی فارسی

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

## آزمون نثر تخصصی و محاوره‌ای

مجموعهٔ `bench/persian_release.json` نمونه‌های دست‌نویس و هدف‌های آواییِ ثبت‌شده در خود پرونده را دارد. بخش `reviewed-development` برای بازتولید خطا و بخش `reviewed-holdout` برای سنجش صورت‌های تازه است. سنجهٔ `independent_phone_matches` هدف‌های آواییِ ثبت‌شده را با خروجی مقایسه می‌کند. سنجهٔ `phone_matches` از خوانش‌های موجود در واژه‌نامهٔ برنامه استفاده می‌کند.

سنجهٔ `unexpected_repetitions` جمله‌هایی را می‌شمارد که در آوای آن‌ها عبارت پشت‌سرهم تکرار شده است و متن جمله تکرار پشت‌سرهم ندارد. برای سنجش افتادگی واژه‌ها و درستی آوای کل جمله، خروجی باید با مرجع آوایی یا شنیداری همان جمله مقایسه شود.

</div>

```bash
python results/persian-phase2/assess_domain_scale.py phones \
  --assets "$tts_asset_dir" --out "$tts_evaluation_dir" --device cuda \
  --corpus bench/persian_release.json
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

## خواندن متن چندزبانه

برای خواندن فارسی و انگلیسی با یک گوینده، گزینهٔ `--shared-speaker` را همراه با `--foreign-voices` به فرمان تولید صوت اضافه کنید. تلفظ انگلیسی آمریکایی و بریتانیایی از روی متن محاسبه می‌شود. آواهای فارسی و انگلیسی جمله تا سقف ۵۱۰ نشانه در یک نوبت با همان گوینده خوانده می‌شوند. اگر مسیر تشخیص زبان، زبان دیگری را برگرداند، این حالت نام زبان پشتیبانی‌نشده را گزارش می‌کند. با `--voice-file` و `--voice-mix 1 1` می‌توان صدای هر دو زبان را با هم تغییر داد.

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
