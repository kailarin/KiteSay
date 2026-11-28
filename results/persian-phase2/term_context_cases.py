"""Sentence-level coverage of the written forms in every specialty lexicon."""

from collections import defaultdict
from random import Random
import re

from domain_benchmark_cases import ARABIC, FINANCE, PERSIAN, fixed_finance_cases
from specialty_lexicon import phrase_key, terms

DOMAIN_FRAMES = (
    "طراح دربارهٔ {term} در جلسهٔ بازبینی نقشه توضیح داد",
    "مستند فنی تیم دربارهٔ {term} نمونه‌ای قابل اجرا داشت",
    "نتیجهٔ آزمایش مربوط به {term} در دفتر پژوهشگاه ثبت شد",
    "در جلسهٔ مرور پرونده، متخصص دربارهٔ {term} توضیح داد",
    "پژوهشگر در حاشیهٔ نسخهٔ خطی به {term} اشاره کرد",
    "مصاحبه‌گر پارامترهای مرتبط با {term} را در پرسش‌نامه ثبت کرد",
    "حسابرس ردیفی را که با عنوان {term} ثبت شده بود بازبینی کرد",
    "کارشناس در حاشیهٔ پرونده تعریف {term} را از متن سند جدا کرد",
    "هنرمند در یادداشت کنار اثر از {term} نام برد",
    "کارشناسِ بازدید میدانی نام {term} را در فرم ارزیابی دید",
    "در نشست فنیِ باشگاه، مربی دربارهٔ {term} توضیح داد",
    "تهیه‌کننده از گوینده خواست {term} را شمرده بخواند",
    "استادکار در توضیح دستور کار از {term} نام برد",
    "کارشناس در پروندهٔ خدمت، یادداشت مرتبط با {term} را باز کرد",
)


def label(term):
    return dict(specialty=term.specialty, written=term.written, spoken=term.spoken)


def single_term_cases(term, other, domain_frame, cycle, value, cardinal):
    name = term.written
    spoken = term.spoken
    cue = term.cues[cycle % len(term.cues)] if term.cues else ""
    left = f"در زمینهٔ {cue}، " if cue else ""
    right = f"، در زمینهٔ {cue}،" if cue else ""
    digit_form = (str(value), str(value).translate(PERSIAN), str(value).translate(ARABIC))[cycle % 3]
    amount = cardinal(value)
    date_day = value % 28 + 1
    minute = value % 58 + 1
    second = cardinal(value + 11)
    variant = name.translate(str.maketrans("یک", "يك"))
    if name.isascii() and not term.acronym:
        variant = variant.upper()
    typography = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", "‑", name)
    if typography == name:
        typography = name.replace(" ", "\u00a0", 1)
    variant_cases = (
        ("script-variant", f"{left}در نمایه، «{variant}» با حروف درشت مشخص شده بود.", (spoken,), variant),
        ("spacing-variant", f"{left}ویراستار صورتِ تایپیِ «{typography}» را بررسی کرد.", (spoken,), typography),
    )
    return (
        ("domain-prose", left + domain_frame.format(term=f"«{name}»") + ".", (spoken,), name),
        ("right-context", f"آیا عبارتِ «{name}»{right} تعریف دیگری هم دارد؟", (spoken,), name),
        ("quoted-label", f"{left}روی برچسب نوشته بودند: «{name}».", (spoken,), name),
        ("parenthetical", f"{left}عنوانِ قدیمی ({name}) در ویرایش جدید کوتاه شد.", (spoken,), name),
        ("paired-labels", f"{left}در نمایه، «{name}» و «{other.written}» کنار هم آمده‌اند.",
         (spoken, other.spoken), name),
        ("persian-number", f"{left}از میان {digit_form} مورد، مثالِ «{name}» برای مرور انتخاب شد.",
         (f"{amount} مورد", spoken), name),
        ("spoken-rate", f"{left}سهم ردیف «{name}» در جدول {digit_form}٫۰۵٪ بود.",
         (spoken, f"{amount} ممیز صفر پنج درصد"), name),
        ("signed-decimal", f"{left}ردیفِ «{name}» مقدار −{digit_form}٫۱۲ را نشان می‌داد.",
         (spoken, f"منفی {amount} ممیز یک دو"), name),
        ("date", f"{left}در ۱۴۰۵/۰۷/{date_day:02d} توضیحِ «{name}» به گزارش افزوده شد.",
         ("ماه هفتم", spoken), name),
        ("clock", f"{left}ساعت ۱۶:{minute:02d}، اصطلاح «{name}» روی صفحه ظاهر شد.",
         (f"ساعت شانزده و {cardinal(minute)} دقیقه", spoken), name),
        ("formula", fr"{left}در مثالِ «{name}» رابطهٔ $x = \sqrt{{{value}}}$ آمده است.",
         (spoken, f"جذر آکولاد باز {amount} آکولاد بسته"), name),
        ("operation", f"{left}ویراستار کنار «{name}» حاصلِ {value}−{value + 11} را نوشت.",
         (spoken, f"{amount} منهای {second}"), name),
        ("code", f"{left}کنار برچسب «{name}» شرط `x != {value}` را هم بخوان.",
         (spoken, f"اِکس مساوی نیست با {amount}"), name),
        ("compound-unit", f"{left}مقدار {value} kg·m/s² در مثالِ «{name}» دیده می‌شود.",
         (f"{amount} کیلو گرم ضرب در متر بر مجذور ثانیه", spoken), name),
        ("measurement-ratio", f"{left}در ردیف «{name}»، مقدار {value}mg/100mL ثبت شد.",
         (spoken, f"{amount} میلی گرم بر صد میلی لیتر"), name),
        ("identifier", f"{left}کنارِ «{name}» شناسهٔ {51000000 + value} را وارد کردند.",
         (spoken, " ".join(cardinal(int(digit)) for digit in str(51000000 + value))), name),
        ("version", f"{left}توضیح «{name}» در نسخهٔ v2.{value}.1 تکمیل شد.",
         (spoken, f"دو نقطه {amount} نقطه یک"), name),
        ("unquoted", f"{left}گوینده عبارت {name} را با مکث کوتاهی خواند.", (spoken,), name),
        ("dash-boundary", f"{left}این نام — {name} — در حاشیهٔ یادداشت بازبینی شد.", (spoken,), name),
        ("comparison", f"{left}تفاوتِ «{name}» با «{other.written}» در جدول روشن‌تر است.",
         (spoken, other.spoken), name),
        ("phone-sequence", f"{left}پیش از خواندن «{name}»، شمارهٔ ۰۲۱-۴۴۵۵-{value:04d} را اعلام کردند.",
         (spoken, " ".join(cardinal(int(digit)) for digit in f"0214455{value:04d}")), name),
        ("late-figure", f"{left}گوینده «{name}» را در آخرین بخش، هنگام مرورِ {digit_form} مثال، به کار برد.",
         (spoken, amount), name),
        *variant_cases,
    )


def term_context_cases(cardinal, *, total, seed):
    groups = defaultdict(list)
    for term in terms():
        groups[term.domain].append(term)
    per_domain, remainder = divmod(total, len(groups))
    seen = set()
    random = Random(seed)
    finance = fixed_finance_cases()
    for domain_index, (domain, entries) in enumerate(sorted(groups.items())):
        limit = per_domain + (domain_index < remainder)
        random.shuffle(entries)
        unambiguous = [term for term in entries if not term.cues]
        offsets = list(range(len(single_term_cases(entries[0], unambiguous[0], DOMAIN_FRAMES[domain_index],
                                                   0, 49, cardinal))))
        random.shuffle(offsets)
        count = attempt = 0
        while count < limit:
            cycle, position = divmod(attempt, len(entries))
            term = entries[position]
            value = random.randrange(12, 96)
            other = random.choice(unambiguous)
            while phrase_key(other.written) == phrase_key(term.written):
                other = random.choice(unambiguous)
            candidates = single_term_cases(term, other, DOMAIN_FRAMES[domain_index], cycle, value, cardinal)
            family, sentence, expected, written = candidates[offsets[(cycle + position) % len(offsets)]]
            tested = [label(term)]
            if family in {"paired-labels", "comparison"}:
                tested.append(label(other))
            if domain == FINANCE and (count + 1) % 37 == 0:
                # Keep the annotated money or identifier reading in the same sentence as the domain term.
                payload, extra = finance[(count // 37) % len(finance)]
                cue = f" در زمینهٔ {term.cues[0]}،" if term.cues else ""
                sentence = f"در ردیفِ «{term.written}»،{cue} {payload.rstrip('.').rstrip('؟')}."
                family, expected, written, tested = "finance-golden", (term.spoken, *extra), term.written, [label(term)]
            attempt += 1
            if sentence in seen:
                continue
            if written not in sentence or phrase_key(written) != phrase_key(term.written):
                raise ValueError(f"missing domain term {term.written!r}: {sentence}")
            seen.add(sentence)
            count += 1
            yield dict(id=f"{domain}-{count:05d}", domain=domain, family=family, specialty=term.specialty,
                       text=sentence, expected=expected, terms=tested)
