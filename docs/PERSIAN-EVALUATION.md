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

</div>
