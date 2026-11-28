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

</div>
