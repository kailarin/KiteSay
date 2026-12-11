"""Spoken amounts, financial rates, and payment identifiers."""

import re

CURRENCY_CODES = {
    "USD": "دلار آمریکا", "EUR": "یورو", "GBP": "پوند بریتانیا",
    "IRR": "ریال ایران", "IRT": "تومان", "AED": "درهم امارات",
    "CHF": "فرانک سوئیس", "CAD": "دلار کانادا", "AUD": "دلار استرالیا",
    "JPY": "ین ژاپن", "CNY": "یوان چین", "TRY": "لیر ترکیه",
    "SAR": "ریال عربستان", "QAR": "ریال قطر", "KWD": "دینار کویت",
    "INR": "روپیه هند", "KRW": "وون کره", "RUB": "روبل روسیه",
    "BTC": "بیت‌کوین", "ETH": "اتر",
}
CURRENCIES = {
    **CURRENCY_CODES, "$": "دلار", "€": "یورو", "£": "پوند", "﷼": "ریال",
    "¥": "ین", "₹": "روپیه هند", "₩": "وون کره", "₽": "روبل روسیه",
    "تومان": "تومان", "ریال": "ریال", "دلار": "دلار", "یورو": "یورو",
    "پوند": "پوند", "درهم": "درهم", "لیر": "لیر", "دینار": "دینار",
}
SIGN = r"[+−–-]"
SPACE = r"[ \t\u00a0\u202f]"
INTEGER = r"(?:[0-9]{1,3}(?:[,٬ '\u2019\u00a0\u202f][0-9]{3})+|[0-9]+)"
NUMBER = (rf"(?:[0-9]{{1,3}}(?:\.[0-9]{{3}})+,[0-9]+"
          rf"|{INTEGER}(?:[.٫][0-9]+|,[0-9]{{1,2}})?|[.٫][0-9]+)(?:[eE][+−-]?[0-9]+)?")
LEFT = r"(?<![\w.٫٬$])"
RIGHT = r"(?![\w/]|[.,٫٬][0-9])"
CURRENCY_UNIT = "|".join(map(re.escape, sorted(CURRENCIES, key=len, reverse=True)))
RATE_NAMES = {"%": "درصد", "٪": "درصد", "‰": "در هزار", "‱": "در ده هزار",
              "bp": "واحد پایه", "bps": "واحد پایه", "pp": "واحد درصد"}
RATE_UNIT = r"[%٪‰‱]|bp[s]?|pp"
CONTEXTUAL_RATES = frozenset({"bp", "bps", "pp"})
SCALES = {"k": "هزار", "K": "هزار", "M": "میلیون", "B": "میلیارد", "T": "تریلیون"}
SCALE = r"[kKMBT]"
PREFIXED = rf"(?:{SIGN}?{SPACE}*(?:{CURRENCY_UNIT}){SPACE}*)?{SIGN}?{NUMBER}{SCALE}?"
QUANTITY = rf"{PREFIXED}(?:{SPACE}*(?:{CURRENCY_UNIT}|{RATE_UNIT})(?![\w/]))?"
RANGE = re.compile(
    rf"{LEFT}(?P<first>{QUANTITY})(?P<connector>{SPACE}*[–—-]{SPACE}*|{SPACE}+تا{SPACE}+)"
    rf"(?P<second>{QUANTITY}){RIGHT}"
)
AMOUNT = re.compile(
    rf"{LEFT}(?:(?P<sign>{SIGN}){SPACE}*)?(?P<prefix>(?:{CURRENCY_UNIT}){SPACE}*)?"
    rf"(?P<inner_sign>{SIGN})?(?P<value>{NUMBER})(?P<scale>{SCALE})?"
    rf"(?:{SPACE}*(?P<suffix>{CURRENCY_UNIT}|{RATE_UNIT}))?{RIGHT}"
)
FX_CODES = "|".join(CURRENCY_CODES)
FX_PAIR = re.compile(rf"(?<![\w/])({FX_CODES}){SPACE}*/{SPACE}*({FX_CODES})(?![\w/])")
RATE_CONTEXT = re.compile(r"نرخ|بهره|بازده|اوراق|کارمزد|حاشیه.{0,3}سود|بانک.{0,3}مرکزی|واحد.{0,3}پایه")
NONFINANCIAL_RATE = re.compile(r"پهنای.{0,3}باند|سرعت(?:[ِٔ ]+)?(?:شبکه|انتقال|اینترنت)|اتصال|گذرگاه")
AMOUNT_CONTEXT = re.compile(r"مبلغ|پرداخت|قیمت|هزینه|ارز|ارزش|بودجه|بانک|فاکتور|صورت.{0,3}حساب|مالی")
YUAN_CONTEXT = re.compile(r"چین|یوان")
CLAUSE = re.compile(r"[.!?؟؛;\n]+")
SYMBOL_CURRENCIES = {"$": {"USD", "CAD", "AUD"}, "£": {"GBP"}, "€": {"EUR"},
                     "﷼": {"IRR", "SAR", "QAR"}, "¥": {"JPY", "CNY"}}
IDENTIFIER_LABEL = re.compile(
    rf"(?<![\w\u200c])(?:(?:شماره|شناسه|کد|رمز)(?:[ِٔی]|‌ی)?"
    rf"(?:{SPACE}+(?:کارت|حساب|شبا|واریز|پرداخت|قبض|تراکنش|ورود|تأیید|تایید|"
    rf"یک[‌ ]بار[‌ ]?مصرف|تماس|تلفن|ملی|پیگیری|رهگیری|پرونده|نمونه|آزمایشی|سریال|سفارش|عضویت|فاکتور|سند)"
    rf"(?:[ِٔ]|‌ی)?){{0,3}}|شبا)"
    rf"{SPACE}*[:：]?{SPACE}*(?P<identifier>(?:IR{SPACE}*)?(?:\*+{SPACE}*)?[0-9]+"
    rf"(?:(?:{SPACE}+|{SPACE}*[-‐‑–−]{SPACE}*)[0-9]+)*)(?![\w/]|[-‐‑–−.,٫٬][0-9])"
)
IR_IBAN = re.compile(rf"(?<![\w/])IR{SPACE}*(?:[0-9]{{24}}|[0-9]{{2}}(?:{SPACE}+[0-9]{{2,4}}){{6}})(?![\w/])")
DATE_NOTATION = (
    r"(?<!\w)(?:[0-9]{2,4}(?P<date_sep>[/\-])[0-9]{1,2}(?P=date_sep)[0-9]{1,2}"
    r"|[0-9]{1,2}(?P<trailing_date_sep>[/\-])[0-9]{1,2}(?P=trailing_date_sep)[0-9]{4})(?![\w/\-])"
)
DATE_SPAN = re.compile(DATE_NOTATION)
STANDARD_RATE = re.compile(r"(?:[0-9]{1,3}(?:[,٬][0-9]{3})+|[0-9]+)(?:[.٫][0-9]+)?")


def _spaced_number(raw):
    sign = ""
    if raw.startswith(("+", "-", "−", "–")):
        sign, raw = raw[0].replace("–", "−"), raw[1:]
    exponent = ""
    if re.search("[eE]", raw):
        raw, exponent = re.split("[eE]", raw)
        exponent = "e" + exponent
    value = raw.translate(str.maketrans("٬٫–", ",.−", " '\u2019\u00a0\u202f"))
    if re.fullmatch(r"[0-9]{1,3}(?:\.[0-9]{3})+,[0-9]+", value):
        value = value.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"[0-9]+,[0-9]{1,2}", value):
        value = value.replace(",", ".")
    value = value.replace(",", "")
    return sign + ("0" + value if value.startswith(".") else value) + exponent


def _contexts(text, start, end):
    left = CLAUSE.split(text[max(0, start - 55):start])[-1]
    right = CLAUSE.split(text[end:end + 55], maxsplit=1)[0]
    return left, right


def _rate_context(context):
    left, right = context
    def distance(pattern):
        before = [len(left) - match.end() for match in pattern.finditer(left)]
        after = [match.start() for match in pattern.finditer(right)]
        return min(before + after, default=float("inf"))
    return distance(RATE_CONTEXT) < distance(NONFINANCIAL_RATE)


def _quantity(match, context, numeric, *, signed=True, rate_only=False):
    prefix = None if rate_only else match["prefix"]
    marks = [m.strip() for m in (prefix, match["suffix"]) if m]
    mark = marks[-1] if marks else ""
    if mark in CONTEXTUAL_RATES and not _rate_context(context):
        return None
    if match["scale"] and mark not in CURRENCIES:
        return None
    if match["sign"] and match["inner_sign"]:
        return None
    sign = (match["sign"] if signed else "") or match["inner_sign"] or ""
    amount = numeric(_spaced_number(sign + match["value"]))
    if match["scale"]:
        amount += " " + SCALES[match["scale"]]
    label = CURRENCIES.get(mark) or RATE_NAMES.get(mark) or ""
    if mark == "¥" and YUAN_CONTEXT.search(" ".join(context)):
        label = "یوان"
    if len(marks) == 2:
        preceding = marks[0]
        if CURRENCIES[preceding] != label and mark not in SYMBOL_CURRENCIES.get(preceding, ()):
            amount = CURRENCIES[preceding] + " " + amount
    return amount, label


def financial_spans(text, excluded, numeric, digit_words, specialty_prefixes=(), *, context_bounds=None):
    occupied = list(excluded)

    def available(start, end):
        return not any(a < end and start < b for a, b in occupied)

    def protect_quantity_context(span, context, parts):
        if context_bounds is None:
            return
        start, end = span
        left, right = context
        patterns = []
        if any(part["suffix"] in CONTEXTUAL_RATES for part in parts):
            patterns.extend((RATE_CONTEXT, NONFINANCIAL_RATE))
        if any("¥" in part[0] for part in parts):
            patterns.append(YUAN_CONTEXT)
        for pattern in patterns:
            context_bounds.extend((start - len(left) + cue.start(), end) for cue in pattern.finditer(left))
            context_bounds.extend((start, end + cue.end()) for cue in pattern.finditer(right))

    dates = [match.span() for match in DATE_SPAN.finditer(text)]
    for match in IDENTIFIER_LABEL.finditer(text):
        start, end = match.span("identifier")
        if not available(start, end):
            continue
        raw = match["identifier"]
        prefix = "آی آر " if raw.startswith("IR") else ""
        if "*" in raw:
            prefix += numeric(str(raw.count("*"))) + " ستاره "
        yield start, end, prefix + digit_words(raw)
        occupied.append((start, end))
    for match in IR_IBAN.finditer(text):
        if available(*match.span()) and len(re.sub(r"[^0-9]", "", match[0])) == 24:
            yield match.start(), match.end(), "آی آر " + digit_words(match[0])
            occupied.append(match.span())
    for match in FX_PAIR.finditer(text):
        if available(*match.span()):
            yield match.start(), match.end(), f"{CURRENCY_CODES[match[1]]} به {CURRENCY_CODES[match[2]]}"
            occupied.append(match.span())

    for match in RANGE.finditer(text):
        if not available(*match.span()) or any(a < match.end() and match.start() < b for a, b in dates):
            continue
        context = _contexts(text, *match.span())
        if match["connector"].strip() == "-" and re.search(r"حاصل|تفریق|تفاضل|محاسبه", context[0]):
            continue
        parts = [AMOUNT.fullmatch(match[key].strip()) for key in ("first", "second")]
        if not all(parts):
            continue
        protect_quantity_context(match.span(), context, parts)
        left, right = (_quantity(part, context, numeric) for part in parts)
        if not left or not right or not (left[1] or right[1]):
            continue
        labels = ("", right[1] or left[1]) if left[1] == right[1] or not (left[1] and right[1]) else (left[1], right[1])
        result = " تا ".join(" ".join(filter(None, (value[0], label))) for value, label in zip((left, right), labels))
        yield match.start(), match.end(), result
        occupied.append(match.span())

    last_amount = None
    for match in AMOUNT.finditer(text):
        if not available(*match.span()) or any(a < match.end() and match.start() < b for a, b in dates):
            continue
        rate_only = match["prefix"] and match["suffix"] in RATE_NAMES
        mark = (match["suffix"] if rate_only else match["prefix"] or match["suffix"] or "").strip()
        if not mark:
            continue
        if mark in {"%", "٪"} and STANDARD_RATE.fullmatch(match["value"]):
            continue
        context = _contexts(text, *match.span())
        protect_quantity_context(match.span(), context, (match,))
        if match["prefix"] and not rate_only:
            start = match.start("prefix")
            end = start + len(match["prefix"].rstrip())
            if (start, end) in specialty_prefixes and not AMOUNT_CONTEXT.search(" ".join(context)):
                continue
        binary = (match["sign"] is not None and last_amount is not None
                  and not text[last_amount:match.start()].strip())
        reading = _quantity(match, context, numeric, signed=not binary and not rate_only, rate_only=rate_only)
        if reading and reading[1]:
            if rate_only:
                start = match.start("inner_sign") if match["inner_sign"] else match.start("value")
            else:
                start = match.end("sign") if binary else match.start()
            yield start, match.end(), " ".join(reading)
            occupied.append((start, match.end()))
            last_amount = match.end()
