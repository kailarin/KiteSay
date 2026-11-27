"""Deterministic Persian synthesis cases for every specialty domain."""

from collections import defaultdict
from random import Random

from specialty_lexicon import VOWELS, phrase_key, terms

FRAMES = (
    "{subject} در گزارش به این صورت آمده است. {payload}",
    "این بخش از جزوهٔ {subject} را بخوان. {payload}",
    "در یادداشتِ {subject} می‌خوانیم «{payload}»",
    "به بخش {subject} رسیدیم. {payload}",
    "گویندهٔ برنامهٔ {subject} گفت «{payload}»",
    "{payload} این نمونه برای کلاسِ {subject} بود.",
    "مدرسِ {subject} گفت «{payload}» سپس مکث کرد.",
    "برای مرورِ {subject}، این خط را بخوان. {payload}",
)
PERSIAN = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
ARABIC = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
FINANCE = "07-economics-management-finance"


def digits(value, cardinal):
    return " ".join(cardinal(int(d)) for d in str(value))


def fixed_finance_cases():
    return (
        ("ماندهٔ حساب 0.05 USD است.", ("صفر ممیز صفر پنج دلار آمریکا",)),
        ("مبلغ ۱٫۲۵ € تأیید شد.", ("یک ممیز دو پنج یورو",)),
        ("مبلغ €1.250,05 در دفتر ثبت شد.", ("هزار و دویست و پنجاه ممیز صفر پنج یورو",)),
        ("در فاکتور، £1 250.50 ثبت شد.", ("هزار و دویست و پنجاه ممیز پنج صفر پوند",)),
        ("بازپرداخت −$2.50 انجام شد.", ("منفی دو ممیز پنج صفر دلار",)),
        ("در صورت‌حساب $12 و $7 را جدا ثبت کن.", ("دوازده دلار", "هفت دلار")),
        ("مبلغ ۴۵﷼ ثبت شد.", ("چهل و پنج ریال",)),
        ("هزینه از ۵ تا ۷ دلار بود.", ("پنج تا هفت دلار",)),
        ("کارمزد ۲٫۵–۳٫۷٪ است.", ("دو ممیز پنج تا سه ممیز هفت درصد",)),
        ("بازده اوراق ۳٫۵ bps تغییر کرد.", ("سه ممیز پنج واحد پایه",)),
        ("نرخ سود −۲۵٫۰ pp تغییر کرد.", ("منفی بیست و پنج ممیز صفر واحد درصد",)),
        ("تغییر 25 bps در بازده اوراق دیده شد.", ("بیست و پنج واحد پایه",)),
        ("پهنای باند 25 bps است.", ("بیست و پنج بیت بر ثانیه",)),
        ("بهرهٔ تسهیلات ‎−.50٪‎ ثبت شد.", ("منفی صفر ممیز پنج صفر درصد",)),
        ("مبلغ مندرج در فهرست حقوق 12.05USD است.", ("دوازده ممیز صفر پنج دلار آمریکا",)),
        ("اختلاف نرخ ۲٫۵‰ بود.", ("دو ممیز پنج در هزار",)),
        ("برابریِ EUR/USD ثبت شد.", ("یورو به دلار آمریکا",)),
        ("شمارهٔ حساب 1020304 ثبت شد.", ("یک صفر دو صفر سه صفر چهار",)),
        ("شناسهٔ واریز 1234-5678 را ثبت کن.", ("یک دو سه چهار پنج شش هفت هشت",)),
        ("چهار رقم پایانیِ شماره کارت ****1234 است.", ("چهار ستاره یک دو سه چهار",)),
        ("در فهرست شبا IR12 0000 0000 0000 0000 0012 34 را بنویس.", (
            "آی آر یک دو صفر صفر صفر صفر صفر صفر صفر صفر صفر صفر صفر صفر صفر صفر صفر صفر صفر صفر یک دو سه چهار",
        )),
        ("در گزارش تاریخ ۱۴۰۵/۱۱/۰۷ و بدهی ۱۲۵٫۰۵ EUR ثبت شد.", (
            "ماه یازدهم، روز هفتم", "صد و بیست و پنج ممیز صفر پنج یورو",
        )),
        (r"فرمول $2+3$ و نرخ $15 را جداگانه بخوان.", ("دو به علاوه سه", "پانزده دلار")),
        ("سهم نرخ .05% بود.", ("صفر ممیز صفر پنج درصد",)),
        ("بازده 0,25٪ اعلام شد.", ("صفر ممیز دو پنج درصد",)),
        ("ارزش مبادله USD1.2M بود.", ("یک ممیز دو میلیون دلار آمریکا",)),
        ("مبلغ `$12 CAD` در کد است.", ("دلار دوازده سی اِی دی",)),
        ("مبلغ $12 CAD در دفتر ثبت شد.", ("دوازده دلار کانادا",)),
        ("دو برچسب €12 USD را جداگانه خواند.", ("یورو دوازده دلار آمریکا",)),
        ("در گزارش £2.5e3 آمده است.", ("دو ممیز پنج ضرب در ده به توان سه پوند",)),
        ("کد `USD/IRR` را برای تبدیل ارز ثبت کن.", ("یو اِس دی تقسیم بر آی آر آر",)),
        ("هزینهٔ کل = 12USD ثبت شد.", ("مساوی دوازده دلار آمریکا",)),
        ("حاصل $12 - $7 را بخوان.", ("دوازده دلار منهای هفت دلار",)),
        ("جمع $12 + $7 را بخوان.", ("دوازده دلار به علاوه هفت دلار",)),
        ("تبدیل £12 → €15 ثبت شد.", ("دوازده پوند به سمت پانزده یورو",)),
        ("در آزمایشگاه INR 2.5 ثبت شد.", ("آی اِن آر دو ممیز پنج",)),
        ("مبلغ INR 12.05 در صورت‌حساب است.", ("دوازده ممیز صفر پنج روپیه هند",)),
        ("نرخِ ثبتِ INR ۴۶٫۰۵٪ است.", ("آی اِن آر چهل و شش ممیز صفر پنج درصد",)),
    )


def financial_cases(cardinal, seed):
    rng = Random(seed)
    currencies = (
        ("USD", "دلار آمریکا"), ("EUR", "یورو"), ("GBP", "پوند بریتانیا"),
        ("IRR", "ریال ایران"), ("AED", "درهم امارات"), ("تومان", "تومان"),
        ("CHF", "فرانک سوئیس"), ("JPY", "ین ژاپن"), ("CAD", "دلار کانادا"),
    )
    for i in range(120):
        whole = 1000 + rng.randrange(1800)
        cents = i % 100
        written = f"{whole:,}.{cents:02d}"
        mag = f"{cardinal(whole)} ممیز {digits(f'{cents:02d}', cardinal)}"
        code, read = currencies[i % len(currencies)]
        account = f"{41230000 + i * 137:08d}"
        iban = f"{(i+13)%100:02d}{(i+1711)*137:022d}"
        iban_groups = iban[:2] + " " + " ".join(iban[j:j + 4] for j in range(2, 24, 4))
        low, high = i + 12, i + 29
        a, b = cardinal(low), cardinal(high)
        sign, sign_word = ("−", "منفی") if i % 2 else ("+", "مثبت")
        for family, text, expected in (
            ("currency-before", f"ماندهٔ حساب در شعبهٔ {cardinal(i%29+1)} {sign}${written} ثبت شد.", (f"{sign_word} {mag} دلار",)),
            ("currency-after", f"پرداخت {written.translate(PERSIAN)} {code} در صورت‌حساب ثبت شد.", (f"{mag} {read}",)),
            ("european-amount", f"ارزش این فاکتور {written.translate(str.maketrans(',.','.,'))} EUR بود.", (f"{mag} یورو",)),
            ("thin-space-group", f"هزینهٔ ثبت {written.replace(',', chr(8239)).translate(ARABIC)} {code} بود.", (f"{mag} {read}",)),
            ("currency-range", f"بودجه را {low}–{high} {code} برآورد کردند.", (f"{a} تا {b} {read}",)),
            ("scaled-amount", f"ارزش دارایی ${low}.{cents % 10}M برآورد شد.",
             (f"{a} ممیز {cardinal(cents%10)} میلیون دلار",)),
            ("scientific-amount", f"ارزش برآوردی {low}.2e{cents % 7 + 1} {code} درج شد.",
             (f"{a} ممیز دو ضرب در ده به توان {cardinal(cents%7+1)} {read}",)),
            ("percent-range", f"تغییر نرخ از {low}.05–{high}.50٪ برآورد شد.", (f"{a} ممیز صفر پنج تا {b} ممیز پنج صفر درصد",)),
            ("basis-points", f"بازدهِ اوراق {sign}{low}.05 bps تغییر کرد.", (f"{sign_word} {a} ممیز صفر پنج واحد پایه",)),
            ("per-mille", f"نرخِ کارمزد {low}.05‰ بود.", (f"{a} ممیز صفر پنج در هزار",)),
            ("account", f"شمارهٔ حساب {account.translate(PERSIAN)} را در گزارشِ کنترل ثبت کن.", (digits(account, cardinal),)),
            ("iban", f"شمارهٔ شبا IR{iban_groups.translate(PERSIAN)} برای این آزمایش ثبت شد.", (f"آی آر {digits(iban, cardinal)}",)),
            ("identifier", f"شناسهٔ واریز {account[:4]}-{account[4:]} برای صورت‌حساب است.", (digits(account, cardinal),)),
            ("masked-account", f"شمارهٔ کارت ****{account[4:]} در فهرست آمد.", (f"چهار ستاره {digits(account[4:], cardinal)}",)),
        ):
            yield family, text, expected
    for text, expected in fixed_finance_cases():
        yield "finance-golden", text, expected


def case_templates(term, other, value, index, cardinal, ordinal):
    spoken = term.spoken
    a, b = value, value + 2
    pa, pb = cardinal(a), cardinal(b)
    number_form = (str(value), str(value).translate(PERSIAN), str(value).translate(ARABIC))[index % 3]
    name = term.written if term.acronym or term.cues or index % 3 else term.written.lower()
    sample = index % 18
    if sample == 0:
        return "term-and-date", f"در تاریخ ۱۴۰۵/۰۷/{value % 29 + 1:02d} دربارهٔ {name} گفتند.", ("ماه هفتم", spoken)
    if sample == 1:
        return "term-and-unit", f"{name} را بخوان. اندازه {number_form} m/s² است.", (spoken, f"{pa} متر بر مجذور ثانیه")
    if sample == 2:
        return "term-and-op", f"{name} و محاسبهٔ {a}−{b} را بخوان.", (spoken, f"{pa} منهای {pb}")
    if sample == 3:
        return "term-and-amount", f"تعداد {number_form} مورد مرتبط با {name} ثبت شد.", (f"{pa} مورد", spoken)
    if sample == 4 and not term.cues:
        alias = VOWELS.sub("", spoken)
        if term.written.isascii() and len(phrase_key(alias)) > 1 and alias != spoken:
            return "persian-alias", f"برای نوبتِ {ordinal(value%29+1)}، عبارت {alias} را در گزارش آوردند.", (spoken,)
    if sample == 5:
        return "mixed-terms", f"{name} را کنار {other.written} خواندند. نوبتِ {ordinal(value%29+1)} بود.", (spoken, other.spoken)
    if sample == 6:
        return "term-and-identifier", f"{name} با شناسهٔ {50000000 + value} ثبت شد.", (spoken, digits(50000000 + value, cardinal))
    if sample == 7:
        minute = value % 57 + 1
        return "term-and-clock", f"ساعت ۱۶:{minute:02d} دربارهٔ {name} گفتند.", (f"ساعت شانزده و {cardinal(minute)} دقیقه", spoken)
    if sample == 8:
        return "term-and-preserved-code", f"{name} را توضیح بده. شرط `x != {a}` را بخوان.", (spoken, f"اِکس مساوی نیست با {pa}")
    if sample == 9:
        return "term-and-root", fr"{name} و عبارت $\sqrt{{{a}}}$ را بخوان.", (spoken, f"جذر آکولاد باز {pa} آکولاد بسته")
    if sample == 10:
        return "term-and-typed-rate", f"نرخِ ثبتِ {name} {number_form}٫۰۵٪ است.", (spoken, f"{pa} ممیز صفر پنج درصد")
    if sample == 11:
        numerator, denominator = a%20+2, b%33+10
        return "term-and-ratio", f"{name} با نسبت {numerator}:{denominator:02d} ثبت شد.", (spoken, f"{cardinal(numerator)} به {cardinal(denominator)}")
    if sample == 12:
        return "term-and-compound-unit", f"مقدار {a} kg·m/s² را برای {name} ثبت کردند.", (f"{pa} کیلو گرم ضرب در متر بر مجذور ثانیه", spoken)
    if sample == 13:
        variant = name.replace(" ", "-", 1) if name.isascii() and not term.acronym and not term.cues else name
        return "writing-variant", f"نمونهٔ {number_form} شامل {variant} بود.", (spoken,)
    if sample == 14:
        return "term-with-quotes", f"استاد گفت «{name} را بخوان!» و به نمونهٔ {number_form} اشاره کرد.", (spoken,)
    if sample == 15:
        return "term-and-version", f"{name} در نسخهٔ v2.{a}.1 ذکر شد.", (spoken, f"دو نقطه {pa} نقطه یک")
    if sample == 16:
        return "term-and-signed-decimal", f"در جدول {name} مقدار −{number_form}٫۱۲ گزارش شد.", (spoken, f"منفی {pa} ممیز یک دو")
    return "term-in-prose", f"خوانشِ «{name}» برای مثال {number_form} ضبط شد.", (spoken,)


def cases(cardinal, ordinal, *, per_domain=1000, seed=32951):
    groups = defaultdict(list)
    for term in terms():
        groups[term.domain].append(term)
    seen = set()
    rng = Random(seed)
    for domain, entries in sorted(groups.items()):
        ordered = list(entries)
        rng.shuffle(ordered)
        noncontextual = [term for term in entries if not term.cues]
        count, attempts = 0, 0
        while count < per_domain:
            term = ordered[attempts % len(ordered)]
            index = attempts
            attempts += 1
            value = rng.randrange(4, 99)
            other = rng.choice(noncontextual)
            family, payload, expect = case_templates(term, other, value, index, cardinal, ordinal)
            subject = term.specialty.replace(" / ", " و ")
            if term.cues:
                text = payload.replace(term.written, f"{term.written} در {term.cues[0]}", 1)
            else:
                text = FRAMES[index % len(FRAMES)].format(subject=subject, payload=payload.rstrip("."))
                if not text.endswith((".", "؟", "»")):
                    text += "."
            if text in seen:
                continue
            seen.add(text)
            count += 1
            yield dict(id=f"{domain}-{count:05d}", domain=domain, family=family, specialty=term.specialty,
                       text=text, expected=expect)
    for i, (family, text, expected) in enumerate(financial_cases(cardinal, seed + 1), 1):
        if text not in seen:
            seen.add(text)
            yield dict(id=f"finance-{i:05d}", domain=FINANCE, family=family, specialty="خوانش دقیق مبلغ و شناسه",
                       text=text, expected=expected)
    for domain, entries in sorted(groups.items()):
        subject = entries[0].specialty.replace(" / ", " و ")
        for i, (text, expected) in enumerate((
            ("زمانِ گزارش UTC+03:30 بود.", "یو تی سی مثبت سه ساعت و سی دقیقه"),
            ("استاندارد EN 1992-1-1 در یادداشت درج شد.", "ای اِن هزار و نهصد و نود و دو خط تیره یک خط تیره یک"),
            ("در یادداشت مقدار ۵۰mg/100mL ثبت شد.", "پنجاه میلی گرم بر صد میلی لیتر"),
            ("اندازهٔ ثبت‌شده −.075kg بود.", "منفی صفر ممیز صفر هفت پنج کیلو گرم"),
        ), 1):
            yield dict(id=f"{domain}-mixed-{i:02d}", domain=domain, family="mixed-notation",
                       specialty=entries[0].specialty, text=f"در بخش {subject}، {text}", expected=(expected,))
        for i in range(6):
            number = 15 + i * 5
            yield dict(id=f"{domain}-quantity-{i:02d}", domain=domain, family="quantity-equation",
                       specialty=entries[0].specialty, text=f"در {subject}، رابطهٔ x = {number}mg/100mL ثبت شد.",
                       expected=(f"اِکس مساوی {cardinal(number)} میلی گرم بر صد میلی لیتر",))
    for i in range(75):
        amount, other = 12 + i, 7 + i * 3
        a, b = cardinal(amount), cardinal(other)
        rows = (
            (f"جمعِ مبلغ ${amount} + ${other} را بررسی کن.", f"{a} دلار به علاوه {b} دلار"),
            (f"در حساب روزانه، اختلاف ${amount}−${other} را وارد کن.", f"{a} دلار منهای {b} دلار"),
            (f"تبدیل £{amount} → €{other} در گزارش ثبت شد.", f"{a} پوند به سمت {b} یورو"),
            (f"درآمدِ ثبت‌شده 3 × ${amount} بود.", f"سه ضرب در {a} دلار"),
        )
        for j, (text, expected) in enumerate(rows):
            if text not in seen:
                seen.add(text)
                yield dict(id=f"finance-equation-{i:03d}-{j}", domain=FINANCE, family="currency-equation",
                           specialty="عملگرهای صورت‌حساب", text=text, expected=(expected,))
