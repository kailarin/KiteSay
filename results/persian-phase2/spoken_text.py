"""Verbalize structured spans before the Persian grapheme-to-phoneme model."""

import re
import unicodedata

from math_reading import DELIMITED_MATH, math_spans, mixed_quantity_spans, read_expression
from computing_lexicon import COMPUTING_PHONES, COMPUTING_TERMS
from financial_reading import DATE_NOTATION, IDENTIFIER_LABEL, financial_spans
from physical_units import UNIT_PATTERN, unit_words
from programming_reading import code_regions, programming_spans
from specialty_lexicon import pronunciations, specialty_spans
from technical_terms import TERMS, specialist_spans

DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
FORMAT_CONTROLS = re.compile(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
DIGIT_NAMES = "صفر یک دو سه چهار پنج شش هفت هشت نُه".split()
LETTER_NAMES = dict(zip("abcdefghijklmnopqrstuvwxyz", (
    "اِی", "بی", "سی", "دی", "ای", "اِف", "جی", "اِچ", "آی", "جِی", "کِی", "اِل", "اِم",
    "اِن", "اُ", "پی", "کیو", "آر", "اِس", "تی", "یو", "وی", "دابلیو", "اِکس", "وای", "زِد",
), strict=True))
SYMBOL_NAMES = {
    ".": "نقطه", "/": "خط مورب", "-": "خط تیره", "+": "به علاوه", "@": "اَت", "_": "زیرخط",
    ":": "دونقطه", "?": "علامت سؤال", "&": "اَمپرسند", "=": "مساوی", "%": "درصد", "#": "هشتگ",
    "~": "موجک",
}
LOANWORDS = {
    **TERMS,
    **COMPUTING_TERMS,
    "python": "پایتون", "json": "جِیسون", "linux": "لینوکس", "windows": "ویندوز",
    "android": "اندروید", "github": "گیت‌هاب", "git": "گیت", "docker": "داکِر",
    "ctrl": "کنترل", "alt": "آلت", "shift": "شیفت", "enter": "اِنتِر",
    "audio": "آدیو", "video": "ویدیو", "word": "وُرد",
}
NUM = r"(?:[0-9]{1,3}(?:[,٬][0-9]{3})+|[0-9]+)"
SCALAR = rf"[+−-]?(?:{NUM}(?:[.٫][0-9]+)?|[.٫][0-9]+)"
VULGAR_FRACTIONS = "¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞"
LATIN_LETTER = r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ſ]"
LATIN_ASCII = str.maketrans({"ß": "ss", "æ": "ae", "œ": "oe", "ø": "o", "ł": "l",
                             "đ": "d", "ð": "d", "þ": "th", "ı": "i"})
TIME_PERIOD = r"(?:[AaPp][Mm]|(?:[AaPp]\.[Mm]|[بق][ \t]*\.[ \t]*ظ)(?:\.(?=[ \t]+[^\W\d_]))?)"
DOMAIN = r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+"
COMMON_TLDS = r"com|org|net|edu|gov|mil|info|biz|io|ir|co|dev|app"
QUANTIFIED_RATIO = re.compile(
    rf"(?<![\w.٫٬])({SCALAR})[ \t]*({UNIT_PATTERN})[ \t]*/[ \t]*({SCALAR})"
    rf"[ \t]*({UNIT_PATTERN})(?![\w/])"
)
TOKEN = re.compile(
    r"(?P<url>(?:https?://|www\.)[^\s«»<>\"]+|[A-Za-z0-9._+%-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    rf"|{DOMAIN}[A-Za-z]{{2,}}[/?#][^\s«»<>\"]+"
    rf"|(?<![\w.]){DOMAIN}(?i:{COMMON_TLDS})(?![\w-]|\.[\w-]))"
    rf"|(?P<date>{DATE_NOTATION})"
    r"|(?P<clock>(?<!\w)(?:(?<=ساعت )[0-9]{1,2}\s*[:：]\s*[0-9]|[0-9]{1,2}\s*[:：]\s*[0-9]{2})"
    r"(?:\s*[:：]\s*[0-9]{2})?"
    rf"(?:[ \t]*{TIME_PERIOD})?(?![\w:：]))"
    r"|(?P<phone>(?<!\w)0[0-9]{2,4}(?:-[0-9]{2,5}){2,3}(?!\w))"
    rf"|(?P<fraction>(?<![\w/⁄])[+−-]?(?:{NUM}\s*[/⁄]\s*[+−-]?{NUM}(?![\w/⁄])|[{VULGAR_FRACTIONS}]))"
    rf"|(?P<range>(?<![\w.٫])(?P<range_start>{SCALAR})\s*[-–]\s*(?P<range_end>{SCALAR})(?![\w.٫٬]))"
    rf"|(?P<scientific>(?<!\w){SCALAR}[eE][+−-]?[0-9]+(?!\w))"
    r"|(?P<version>(?<!\w)[vV]?[0-9]+(?:[.٫][0-9]+){2,}(?!\w))"
    rf"|(?P<measurement>(?<![\w\u200c]){SCALAR}\s*(?P<unit>{UNIT_PATTERN})(?![\w/²³^·⋅]))"
    rf"|(?P<grouped>(?<![\w\u200c])[+−-]?[0-9]+(?:٬[0-9]+)+(?:[.٫][0-9]+)?(?:\s*[%٪])?(?![\w.٫٬]))"
    rf"|(?P<number>(?<![\w\u200c]){SCALAR}(?:\s*[%٪])?)"
    r"|(?P<standalone_unit>(?<!\w)(?:m/s²|m/s|km/h)(?![\w/]))"
    rf"|(?P<latin>(?:\.(?={LATIN_LETTER}))?{LATIN_LETTER}(?:{LATIN_LETTER}|[0-9])*"
    rf"(?:[+._/\-](?:{LATIN_LETTER}|[0-9])+)*"
    r")"
)
ID_CUE = re.compile(r"(?:کد|رمز|شمارهٔ?|شناسهٔ?)"
                    r"(?:\s+(?:ورود|تأیید|تایید|یک‌بارمصرف|تماس|تلفن|ملی|پیگیری|پرونده|نمونه|آزمایشی)){0,3}\s*$")
CLOCK_CUE = re.compile(r"(?<![\w‌])ساعت\s*[:：]?\s*$")
CLOCK_PERIOD = re.compile(r"\s*(?:[AaPp]\.?[Mm]|[بق][ \t]*\.[ \t]*ظ)\.?$")
RATIO_CUE = re.compile(r"(?<![\w‌])نسبت\s*[:：]?\s*$")
MINUTES_SECONDS_CUE = re.compile(r"دقیقه[ِٔ]?(?:\s+و\s+|\s*[:：/]\s*)ثانیه[ِٔ]?\s*[:：]?\s*$")
MONTH_FIRST = re.compile(r"ماه[\s‌،/-]+روز[\s‌،/-]+سال|ایالات[\s‌]+متحده|آمریکایی")
DAY_FIRST = re.compile(r"روز[\s‌،/-]+ماه[\s‌،/-]+سال")
SUBTRACTION_CUE = re.compile(
    r"(?<!\w)(?:حاصل|تفریق|تفاضل|محاسبه[ِٔ]?|عبارت[ِٔ]?(?:\s+ریاضی)?|تمرین|نتیجه)\s*[:：]?\s*$"
)
DECIMAL_CUE = re.compile(r"(?<!\w)(?:عدد[\sِٔ]+)?اعشاری\s*[:：]?\s*(?:(?P<word_sign>مثبت|منفی)\s+)?"
                         r"(?P<value>[+−-]?[0-9]+,[0-9]+)(?![\w.,٫٬])")
VERSION_CUE = re.compile(r"نسخهٔ?(?:\s+[A-Za-z][A-Za-z0-9._-]*)?\s*$")
MEHR_DATE = re.compile(r"(?<!\w)(?:0?[1-9]|[12][0-9]|30)[ \t]+(?P<month>مهر)(?=[ \t]+[1-9][0-9]{3}(?!\w))")
RADICAL_CUE = re.compile(r"(?<![\w‌])جذرِ?\s+$")
SPLIT_LATIN = re.compile(rf"{LATIN_LETTER}+|[0-9]+|[^\W\d_]+|[^\w]|_")
LATIN_TEXT = re.compile(rf"{LATIN_LETTER}+")
QUOTE_MARKS = str.maketrans({mark: " " for mark in '«»“”"'})
ATOMIC_KINDS = frozenset({"date", "clock", "phone", "version", "measurement",
                          "scientific", "standalone_unit"})
URL_TRAILING_MARKS = ".,!?;،؛؟)»"


def url_spans(tokens):
    return [(match.start(), match.start() + len(match[0].rstrip(URL_TRAILING_MARKS)))
            for match in tokens if match.lastgroup == "url"]


def inline_tags(text, pattern):
    matches = list(pattern.finditer(text))
    if not matches:
        return []
    literals = url_spans(TOKEN.finditer(text))
    literals.extend((region.start, region.end) for region in code_regions(text))
    return [match for match in matches
            if not any(start <= match.start() < end for start, end in literals)]


def digit_words(value):
    return " ".join(DIGIT_NAMES[int(digit)] for digit in value if digit.isascii() and digit.isdigit())


def scalar_words(value, cardinal, *, identifier=False):
    value = value.replace(",", "").replace("٬", "").replace("٫", ".")
    sign = {"-": "منفی ", "−": "منفی ", "+": "مثبت "}.get(value[:1], "")
    if sign:
        value = value[1:]
    whole, point, decimal = value.partition(".")
    whole = whole or "0"
    integer = (digit_words(whole) if len(whole) >= 19 or identifier or (len(whole) > 1 and whole.startswith("0"))
               else cardinal(int(whole)))
    return sign + integer + (f" ممیز {digit_words(decimal)}" if point else "")


def spell_latin(value, *, exact=False):
    if not exact and value.lower() in LOANWORDS:
        return LOANWORDS[value.lower()]
    parts = []
    for part in SPLIT_LATIN.findall(value):
        key = part.lower()
        if LATIN_TEXT.fullmatch(key) and not key.isascii():
            key = "".join(c for c in unicodedata.normalize("NFKD", key.translate(LATIN_ASCII))
                          if not unicodedata.combining(c))
        if not exact and key in LOANWORDS:
            parts.append(LOANWORDS[key])
        elif key.isascii() and key.isalpha():
            parts.extend(LETTER_NAMES[c] for c in key)
        elif part.isascii() and part.isdigit():
            parts.append(digit_words(part))
        else:
            parts.append(SYMBOL_NAMES.get(part, part))
    return " ".join(parts)


def numeric_notation(value, cardinal):
    if re.fullmatch(rf"{SCALAR}[eE][+−-]?[0-9]+", value):
        mantissa, exponent = re.split(r"[eE]", value)
        return f"{scalar_words(mantissa, cardinal)} ضرب در ده به توان {scalar_words(exponent, cardinal)}"
    if re.fullmatch(SCALAR, value):
        return scalar_words(value, cardinal)
    if re.fullmatch(r"[0-9]+[+−-]", value):
        return scalar_words(value[-1] + value[:-1], cardinal)
    if re.fullmatch(r"[+−-]?[0-9]+(?:[+−-][0-9]+)+", value):
        parts = re.split(r"(?<=[0-9])([+−-])", value)
        operators = {"+": "به علاوه", "-": "منهای", "−": "منهای"}
        return " ".join(operators[part] if part in operators else scalar_words(part, cardinal) for part in parts)
    parts = re.findall(r"[0-9]+|[+−-]", value)
    signs = {"+": "مثبت", "−": "منفی", "-": "منفی"}
    return " ".join(signs[part] if part in signs else scalar_words(part, cardinal) for part in parts)


def date_words(value, context, cardinal, ordinal):
    fields = re.split(r"[/\-]", value)
    a, b, c = map(int, fields)
    order = "year-first"
    if len(fields[2]) == 4:
        if MONTH_FIRST.search(context):
            dates, order = [(c, a, b)], "month-first"
        elif DAY_FIRST.search(context):
            dates, order = [(c, b, a)], "day-first"
        else:
            dates = [(year, month, day) for year, month, day in ((c, b, a), (c, a, b))
                     if 1 <= month <= 12 and 1 <= day <= 31]
    else:
        dates = [(a, b, c)]
    if len(set(dates)) == 1:
        year, month, day = dates[0]
        if 1 <= month <= 12 and 1 <= day <= 31:
            year, month, day = f"سال {cardinal(year)}", f"ماه {ordinal(month)}", f"روز {ordinal(day)}"
            orderings = {"year-first": (year, month, day), "month-first": (month, day, year),
                         "day-first": (day, month, year)}
            return "، ".join(orderings[order])
    return " ".join(cardinal(int(part)) if part.isdigit() else SYMBOL_NAMES[part]
                    for part in re.findall(r"[0-9]+|[/\-]", value))


def notation_tokens(text, tokens, cardinal, *, context_bounds=None):
    def numeric(value):
        return numeric_notation(value, cardinal)

    urls = url_spans(tokens)
    protected = [match.span() for match in tokens if match.lastgroup in ATOMIC_KINDS
                 or (match.lastgroup == "fraction" and re.search(r"[+−-]", match[0]))] + urls
    programming = list(programming_spans(text, urls, numeric, spell_latin))
    occupied = [(start, end) for start, end, _ in programming]
    delimited = [match.span() for match in DELIMITED_MATH.finditer(text)]
    ratios = tuple(QUANTIFIED_RATIO.finditer(text))
    ratio_bounds = [match.span() for match in ratios]
    specialty_candidates = list(specialty_spans(text, protected + occupied + delimited + ratio_bounds,
                                                context_bounds=context_bounds))
    specialty_prefixes = {(start, end) for start, end, _ in specialty_candidates}
    finance = list(financial_spans(text, urls + occupied + delimited, numeric, digit_words, specialty_prefixes,
                                   context_bounds=context_bounds))
    occupied.extend((start, end) for start, end, _ in finance)
    rates = []
    for match in ratios:
        if not any(a < match.end() and match.start() < b for a, b in urls + occupied + delimited):
            first = f"{numeric(match[1])} {unit_words(match[2], numeric)}"
            second = f"{numeric(match[3])} {unit_words(match[4], numeric)}"
            rates.append((match.start(), match.end(), f"{first} بر {second}"))
            occupied.append(match.span())
    specialties = [(start, end, spoken) for start, end, spoken in specialty_candidates
                   if not any(a < end and start < b for a, b in occupied)]
    occupied.extend((start, end) for start, end, _ in specialties)
    specialists = list(specialist_spans(text, protected + occupied, numeric, read_expression, spell_latin))
    occupied.extend((start, end) for start, end, _ in specialists)
    for match in MEHR_DATE.finditer(text):
        start, end = match.span("month")
        if not any(a < end and start < b for a, b in occupied + protected + delimited):
            specialists.append((start, end, "مِهر"))
            occupied.append((start, end))
    for match in DECIMAL_CUE.finditer(text):
        start, end = match.span("value")
        if not any(a < end and start < b for a, b in occupied + protected + delimited):
            value = match["value"].replace(",", ".")
            if (match["word_sign"] == "مثبت" and value.startswith("+")) or (
                    match["word_sign"] == "منفی" and value.startswith(("-", "−"))):
                value = value[1:]
            specialists.append((start, end, numeric(value)))
            occupied.append((start, end))
    def letter(value):
        return spell_latin(value, exact=True)

    quantities = finance + rates
    if quantities:
        quantity_bounds = {(start, end) for start, end, _ in quantities}
        blocked = [span for span in occupied if span not in quantity_bounds] + urls + delimited
        mixed = list(mixed_quantity_spans(text, quantities, blocked, numeric, letter))
        quantities = [(start, end, spoken) for start, end, spoken in quantities
                      if not any(a.start <= start and end <= a.end for a in mixed)]
        specialists.extend((span.start, span.end, span.spoken) for span in mixed)
        occupied.extend((span.start, span.end) for span in mixed)
    for span in math_spans(text, protected, numeric, letter):
        if not any(start < span.end and span.start < end for start, end in occupied):
            specialists.append((span.start, span.end, span.spoken))
            occupied.append((span.start, span.end))
    return ([(start, end, spoken, "computing") for start, end, spoken in programming]
            + [(start, end, spoken, True) for start, end, spoken in quantities]
            + [(start, end, spoken, True) for start, end, spoken in specialists]
            + [(start, end, spoken, "specialty") for start, end, spoken in specialties])


def context_spans(text, tokens):
    """Keep the context used to interpret a value in the same document segment."""
    spans = [match.span() for match in IDENTIFIER_LABEL.finditer(text)]
    rules = {"clock": (CLOCK_CUE, RATIO_CUE, MINUTES_SECONDS_CUE), "date": (MONTH_FIRST, DAY_FIRST),
             "number": (VERSION_CUE, RADICAL_CUE)}
    spans.extend(match.span() for match in DECIMAL_CUE.finditer(text))
    for token in tokens:
        start = max(0, token.start() - 45)
        prefix = text[start:token.start()]
        if token.lastgroup == "clock" and token[0].endswith("."):
            following = re.match(r"[ \t]+[^\W\d_]+", text[token.end():])
            if following:
                spans.append((token.start(), token.end() + following.end()))
        for rule in rules.get(token.lastgroup, ()):
            cue = rule.search(prefix)
            if cue:
                spans.append((start + cue.start(), token.end()))
    return spans


def verbalize(text, cardinal, ordinal, *, spoken=True, spans=None):
    text = FORMAT_CONTROLS.sub("", unicodedata.normalize("NFC", text))
    if not spoken:
        return text
    text = text.translate(DIGITS)
    # Consume an explicit clock introducer together with the time span.
    parts, cursor = [], 0
    tokens = list(TOKEN.finditer(text))
    specialized = notation_tokens(text, tokens, cardinal)
    entries = [(start, end, None, replacement, style) for start, end, replacement, style in specialized]
    entries.extend((match.start(), match.end(), match, None, True) for match in tokens
                   if not any(start < match.end() and match.start() < end for start, end, _, _ in specialized))
    for start, end, match, replacement, structure in sorted(entries, key=lambda entry: entry[:2]):
        if start < cursor:
            continue
        lead = text[cursor:start]
        context = text[max(0, start - 45):start]
        value = text[start:end]
        kind = match.lastgroup if match is not None else "notation"
        if kind == "notation":
            pass
        elif kind == "url":
            body = value.rstrip(URL_TRAILING_MARKS)
            replacement = spell_latin(body, exact=True) + value[len(body):]
        elif kind == "date":
            if "-" in value and SUBTRACTION_CUE.search(context):
                replacement = " منهای ".join(scalar_words(field, cardinal) for field in value.split("-"))
            else:
                replacement = date_words(value, context, cardinal, ordinal)
        elif kind == "clock":
            period = CLOCK_PERIOD.search(value)
            fields = [int(field) for field in re.split(r"\s*[:：]\s*", value[:period.start()] if period else value)]
            has_hour = CLOCK_CUE.search(lead)
            if not period and RATIO_CUE.search(context):
                replacement = " به ".join(map(cardinal, fields))
            elif not period and len(fields) == 2 and fields[1] < 60 and MINUTES_SECONDS_CUE.search(context):
                replacement = f"{cardinal(fields[0])} دقیقه و {cardinal(fields[1])} ثانیه"
            elif (fields[1] > 59 or (len(fields) == 3 and fields[2] > 59)
                  or (period and not 1 <= fields[0] <= 12)
                  or ((has_hour or len(fields) == 2) and fields[0] > 23)):
                replacement = " دونقطه ".join(map(cardinal, fields))
                if period:
                    replacement += " " + spell_latin(period[0].strip())
            else:
                if has_hour:
                    lead = lead[:has_hour.start()]
                replacement = (f"ساعت {cardinal(fields[0])}" if has_hour or period or len(fields) == 2
                               else f"{cardinal(fields[0])} ساعت")
                if fields[1] or len(fields) == 3:
                    replacement += f" و {cardinal(fields[1])} دقیقه"
                if len(fields) == 3:
                    replacement += f" و {cardinal(fields[2])} ثانیه"
                if period:
                    afternoon = period[0].lstrip()[0].lower() in {"p", "ب"}
                    if fields[0] == 12:
                        replacement += " ظهر" if afternoon else " بامداد" if any(fields[1:]) else " نیمه‌شب"
                    else:
                        replacement += " بعد از ظهر" if afternoon else " قبل از ظهر"
        elif kind == "phone":
            replacement = digit_words(value)
        elif kind in {"fraction", "range"}:
            if kind == "range":
                left, right = match["range_start"], match["range_end"]
            else:
                left, right = re.split(r"\s*[/⁄]\s*", unicodedata.normalize("NFKC", value))
            left_words = scalar_words(left, cardinal)
            denominator = right.replace(",", "").replace("٬", "")
            if kind == "fraction" and denominator.isdecimal() and len(denominator) < 19 and int(denominator) >= 2:
                replacement = f"{left_words} {ordinal(int(denominator))}"
            else:
                linker = "تا" if kind == "range" else "تقسیم بر"
                replacement = f"{left_words} {linker} {scalar_words(right, cardinal)}"
        elif kind == "scientific":
            replacement = numeric_notation(value, cardinal)
        elif kind == "version":
            replacement = " نقطه ".join(scalar_words(part, cardinal) for part in re.split(r"[.٫]", value.lstrip("vV")))
        elif kind == "measurement":
            unit = match["unit"]
            replacement = f"{scalar_words(value[:-len(unit)].strip(), cardinal)} {unit_words(unit, lambda value: numeric_notation(value, cardinal))}"
        elif kind in {"number", "grouped"}:
            quantity = value.rstrip("%٪").rstrip()
            if VERSION_CUE.search(context) and re.search(r"[.٫]", quantity):
                replacement = " نقطه ".join(scalar_words(part, cardinal) for part in re.split(r"[.٫]", quantity))
            else:
                malformed_group = (kind == "grouped"
                                   and re.fullmatch(SCALAR, quantity) is None)
                replacement = scalar_words(quantity, cardinal,
                                           identifier=malformed_group or bool(ID_CUE.search(context)))
            if radical := RADICAL_CUE.search(lead):
                lead = lead[:radical.start()]
                replacement = "جذر " + replacement
            if quantity != value:
                replacement += " درصد"
        elif kind == "standalone_unit":
            replacement = unit_words(value, lambda value: numeric_notation(value, cardinal))
        else:
            replacement = spell_latin(value)
            if value.lower() in COMPUTING_TERMS:
                structure = "computing"
            if re.search(r"[.][0-9]", value) and re.match(r"^[vV][0-9]", value):
                parts_of_version = value[1:].split(".")
                if all(part.isdigit() for part in parts_of_version):
                    replacement = "نسخهٔ " + " نقطه ".join(scalar_words(part, cardinal) for part in parts_of_version)
        if lead and lead[-1].isalpha():
            lead += " "
        elif not lead and parts and parts[-1][-1:].isalnum():
            lead = " "
        if end < len(text) and text[end].isalpha():
            replacement += " "
        parts.extend((lead, replacement))
        if spans is not None:
            spans.extend(((lead, False), (replacement, structure)))
        cursor = end
    parts.append(text[cursor:])
    if spans is not None:
        spans.append((text[cursor:], False))
    return "".join(parts)


# The closed vocabulary is pronounced directly so a digit or spelled letter
# cannot be skipped, repeated or reinterpreted by the sentence model.
ANCHOR_PHONES = dict(zip(
    ("صفر یک دو سه چهار پنج شش هفت هشت نه ده یازده دوازده سیزده چهارده پانزده شانزده "
     "هفده هجده نوزده بیست سی چهل پنجاه شصت هفتاد هشتاد نود صد دویست سیصد چهارصد پانصد "
     "ششصد هفتصد هشتصد نهصد هزار میلیون میلیارد تریلیون کوادریلیون").split(),
    ("sefɾ jek do se ʧæhɒɾ pænʤ ʃeʃ hæft hæʃt noh dæh jɒzdæh dævɒzdæh sizdæh ʧæhɒɾdæh pɒnzdæh ʃɒnzdæh "
     "hævdæh heʒdæh nuzdæh bist si ʧehel pænʤɒh ʃæst hæftɒd hæʃtɒd nævæd sæd devist sisæd ʧehɒɾsæd pɒnsæd "
     "ʃeʃsæd hæftsæd hæʃtsæd nohsæd hezɒɾ miljun miljɒɾd teɾiljun kuvɒdeɾiljun").split(), strict=True))
ANCHOR_PHONES.update(dict(zip(
    ("ای اِی بی سی دی اِف جی اِچ آی جِی کِی اِل اِم اِن اُ پی کیو آر اِس تی یو وی "
     "دابلیو اِکس وای زِد").split(),
    ("ʔej ʔej bi si di ʔef ʤi ʔeʧ ʔɒj ʤej kej ʔel ʔem ʔen ʔo pi kju ʔɒɾ ʔes ti ju vi "
     "dɒbliju ʔeks vɒj zed").split(), strict=True)))
ANCHOR_PHONES.update({
    "و": "o", "ممیز": "momæjjez", "مثبت": "mosbæt", "منفی": "mænfi", "درصد": "dæɾsæd",
    "ساعت": "sɒʔæt", "دقیقه": "dæɣiɣe", "ثانیه": "sɒnije", "به": "be", "تا": "tɒ",
    "سال": "sɒl", "ماه": "mɒh", "روز": "ɾuz", "مِهر": "mehɾ", "یکم": "jekom", "دوم": "dovvom", "سوم": "sevvom",
    "تقسیم": "tæɣsim", "بر": "bæɾ", "نقطه": "noɣte", "خط": "xæt", "مورب": "moɾæb",
    "تیره": "tiɾe", "دونقطه": "donoɣte", "علاوه": "ʔælɒve", "اَت": "ʔæt", "زیرخط": "ziɾxæt",
    "علامت": "ʔælɒmæt", "سؤال": "soʔɒl", "اَمپرسند": "ʔæmpæɾsænd", "مساوی": "mosɒvi",
    "هشتگ": "hæʃtæɡ", "موجک": "mowʤæk", "پایتون": "pɒjton", "جِیسون": "ʤejsun",
    "لینوکس": "linoks", "ویندوز": "vindoz", "اندروید": "ʔændɾojd", "گیت‌هاب": "ɡithɒb",
    "گیت": "ɡit", "داکِر": "dɒkeɾ", "کنترل": "kontoɾol", "آلت": "ʔɒlt", "شیفت": "ʃift",
    "اِنتِر": "ʔenteɾ", "آدیو": "ʔɒdijo", "ویدیو": "vidijo", "وُرد": "voɾd", "نسخهٔ": "nosxeje",
    "میلی": "mili", "میکرو": "mikɾo", "نانو": "nɒno", "هرتز": "heɾtz", "کیلو": "kilu",
    "مگا": "meɡɒ", "گیگا": "ɡiɡɒ", "ترا": "teɾɒ", "متر": "metɾ", "سانتی": "sɒnti",
    "گرم": "ɡæɾm", "لیتر": "litɾ", "مجذور": "mæʤzuɾ", "درجهٔ": "dæɾæʤeje",
    "سلسیوس": "selsius", "فارنهایت": "fɒɾenhɒjt", "وُلت": "volt", "وات": "vɒt",
    "بایت": "bɒjt", "بیت": "bit", "نُه": "noh",
    "ضرب": "zæɾb", "در": "dæɾ", "توان": "tævɒn",
    "منهای": "mænhɒje", "کوچک‌تر": "kuʧektæɾ", "بزرگ‌تر": "bozoɾɡtæɾ", "از": "ʔæz", "یا": "jɒ",
    "نیست": "nist", "تقریباً": "tæɣɾibæn", "قدر": "ɣædɾe", "مطلق": "motlæɣ", "پایان": "pɒjɒne",
    "جذر": "ʤæzɾe", "جذرِ": "ʤæzɾe", "ریشهٔ": "ɾiʃeje", "مرتبهٔ": "moɾtæbeje", "سومِ": "sevvome", "چهارمِ": "ʧæhɒɾome",
    "باز": "bɒz", "بسته": "bæste", "پرانتز": "pæɾɒntez", "آکولاد": "ʔɒkolɒd", "کروشه": "kɾuʃe",
    "انتگرال": "ʔenteɡɾɒl", "دوگانه": "doɡɒne", "سه‌گانه": "seɡɒne", "کران": "kæɾɒne",
    "آغاز": "ʔɒɣɒz", "مجموع": "mæʤmuʔ", "حاصل": "hɒsele", "وقتی": "væɣti", "حد": "hæd",
    "کسر": "kæsɾ", "با": "bɒ", "صورت": "suɾæt", "مخرج": "mæxɾæʤ", "زیرنویس": "ziɾnevis",
    "مشتق": "moʃtæɣ", "جزئی": "ʤozʔi", "نسبت": "nesbæt", "پریم": "pɾim", "سمت": "sæmte",
    "سینوس": "sinus", "کسینوس": "kosinus", "تانژانت": "tɒnʒɒnt", "کتانژانت": "kotɒnʒɒnt",
    "آرک": "ʔɒɾk", "سکانت": "sekɒnt", "لگاریتم": "loɡɒɾitm", "طبیعی": "tæbiʔi", "فاکتوریل": "fɒktoɾijel",
    "ماتریس": "mɒtɾis", "ردیف": "ɾædif", "دترمینان": "deteɾminɒn", "احتمال": "ʔehtemɒl",
    "هم‌نهشت": "hæmneheʃt", "متناسب": "motænɒseb", "عضوِ": "ʔozve", "عضو": "ʔozv",
    "اشتراک": "ʔeʃteɾɒk", "اجتماع": "ʔeʤtemɒʔ", "مجموعهٔ": "mæʤmuʔeje", "تهی": "tohi",
    "زیرمجموعهٔ": "ziɾmæʤmuʔeje", "زیرمجموعه": "ziɾmæʤmuʔe", "بی‌نهایت": "binæhɒjæt",
    "نتیجه": "nætiʤe", "می‌دهد": "midehæd", "اگر": "ʔæɡæɾ", "تنها": "tænhɒ", "منطقی": "mænteɣi",
    "نقیض": "næɣiz", "وجود": "voʤud", "دارد": "dɒɾæd", "به‌ازای": "beʔæzɒje", "هر": "hæɾ",
    "نابلا": "nɒblɒ", "موازی": "movɒzi", "عمود": "ʔæmud", "زاویهٔ": "zɒvijeje",
    "آلفا": "ʔɒlfɒ", "بتا": "betɒ", "گاما": "ɡɒmɒ", "دلتا": "deltɒ", "اپسیلون": "ʔepsilon",
    "زتا": "zetɒ", "اتا": "ʔetɒ", "تتا": "tetɒ", "یوتا": "jutɒ", "کاپا": "kɒpɒ", "لامبدا": "lɒmdɒ",
    "مو": "mu", "نو": "nu", "کسی": "ksi", "اومیکرون": "ʔomikɾon", "رو": "ɾo", "سیگما": "siɡmɒ",
    "تاو": "tɒv", "اوپسیلون": "ʔopsilon", "فی": "fi", "خی": "xi", "پسی": "psi", "امگا": "ʔomeɡɒ",
    "نیوتن": "njutæn", "ژول": "ʒul", "پاسکال": "pɒskɒl", "کلوین": "kelvin", "آمپر": "ʔɒmpeɾ",
    "اهم": "ʔohm", "مول": "mol", "الکترون": "ʔelektɾon", "تسلا": "teslɒ", "وبر": "vebæɾ",
    "گری": "ɡɾej", "سیورت": "siveɾt", "فاراد": "fɒɾɒd", "کولن": "kulon", "رادیان": "ɾɒdijɒn",
    "درجه": "dæɾæʤe", "مربع": "moɾæbbæʔ", "مکعب": "mokæʔʔæb",
    "هیدروژن": "hidɾoʒen", "اکسیژن": "ʔoksiʒen", "نیتروژن": "nitɾoʒen", "کربن": "kæɾbon",
    "گوگرد": "ɡuɡeɾd", "کلر": "koloɾ", "سدیم": "sodijum", "کلسیم": "kælsijom",
    "آهن": "ʔɒhæn", "مس": "mes", "پتاسیم": "potɒsijom", "بار": "bɒɾ", "تبدیل": "tæbdil",
    "می‌شود": "miʃævæd", "تعادل": "tæʔɒdol", "محلول": "mæhlule", "آبی": "ʔɒbi",
    "جامد": "ʤɒmed", "مایع": "mɒjeʔ", "گاز": "ɡɒz", "آب‌پوشیده": "ʔɒbpuʃide",
    "پلاس": "pelɒs", "شارپ": "ʃɒɾp", "دات": "dɒt", "نِت": "net", "جاوا": "ʤɒvɒ",
    "اسکریپت": "eskɾipt", "تایپ": "tɒjp", "بزرگ": "bozoɾɡ", "کوچک": "kuʧek",
    "تتای": "tetɒje", "امگای": "ʔomeɡɒje",
    "شرطِ": "ʃæɾte", "اعداد": "ʔæʔdɒde", "صحیح": "sæhih", "گویا": "ɡujɒ",
    "حقیقی": "hæɣiɣi", "مختلط": "moxtælæt", "وَلیو": "vælju", "اِرور": "ʔeɾoɾ",
    "باقی‌ماندهٔ": "bɒɣimɒndeje", "پیمانه": "pejmɒne", "آزمون": "ʔɒzmune", "برابری": "bæɾɒbæɾi",
    "انتساب": "ʔentesɒb", "سخت‌گیرانه": "sæxtɡiɾɒne", "پیکان": "pejkɒn",
    "مساویِ": "mosɒvije", "نامساویِ": "nɒmosɒvije", "باقی‌مانده": "bɒɣimɒnde",
    "فمتو": "femto", "پیکو": "piko", "دسی": "desi", "فلوئور": "foluʔoɾ", "اورانیوم": "ʔoɾɒnijom",
    "اوگانسون": "ʔoɡɒnson", "برم": "boɾom", "ید": "jod", "منیزیم": "mæɡnezijom",
    "ترکیب": "tæɾkib", "انتخاب": "ʔentexɒb", "بردار": "boɾdɒɾ", "منها": "mænhɒ",
    "جمع": "ʤæmʔ", "عضویت": "ʔozvijæt", "عدم": "ʔædæme", "نامساوی": "nɒmosɒvi", "مجموعه": "mæʤmuʔe",
})
ANCHOR_MARKS = str.maketrans({"،": ",", "؛": ";", "؟": "?", "！": "!"})
ANCHOR_PHONES.update(COMPUTING_PHONES)
ANCHOR_PHONES.update({
    "دلار": "dolɒɾ", "آمریکا": "ʔæmɾikɒ", "یورو": "juɾo", "تومان": "tumɒn",
    "ریال": "ɾijɒl", "ایران": "ʔiɾɒn", "پوند": "pond", "بریتانیا": "beɾitɒnijɒ",
    "درهم": "deɾhæm", "امارات": "ʔemɒɾɒt", "فرانک": "fɾɒŋk", "سوئیس": "suʔis",
    "کانادا": "kɒnɒdɒ", "استرالیا": "ʔostɾɒlijɒ", "ین": "jen", "ژاپن": "ʒɒpon",
    "یوان": "juɒn", "چین": "ʧin", "لیر": "liɾ", "ترکیه": "toɾkije",
    "عربستان": "ʔæɾæbestɒn", "قطر": "ɣætæɾ", "دینار": "dinɒɾ", "کویت": "kovejt",
    "روپیه": "ɾupije", "هند": "hend", "وون": "vun", "کره": "koɾe", "روبل": "ɾubl",
    "روسیه": "ɾusije", "بیت‌کوین": "bitkojn", "اتر": "ʔetæɾ",
    "واحد": "vɒhede", "پایه": "pɒje",
    "ایزو": "ʔizo",
})
ANCHOR_TOKENS = re.compile(r"[،؛:!.؟?…]+|[^\s،؛:!.؟?…]+")


def anchor_ipa(text):
    if phones := pronunciations().get(text.strip()):
        return phones
    phones = []
    for word in ANCHOR_TOKENS.findall(text):
        ipa = ANCHOR_PHONES.get(word)
        if word == "جذر" and phones[-1:] == [ANCHOR_PHONES["پایان"]]:
            ipa = "ʤæzɾ"
        if ipa is None and word.endswith("م"):
            base = ANCHOR_PHONES.get(word[:-1])
            if base:
                ipa = base + "om"
        if ipa is None and all(mark in "،؛:!.؟?…" for mark in word):
            phones[-1:] = [phones[-1] + word.translate(ANCHOR_MARKS)] if phones else [word.translate(ANCHOR_MARKS)]
            continue
        if ipa is None:
            return None
        if phones and phones[-1] in {"sɒʔæt", "sɒl", "mɒh", "ɾuz", "xæt"} and word != "و":
            phones[-1] += "e" + ipa
        else:
            phones.append(ipa)
    return " ".join(phones) if phones else None


def computing_fragments(text):
    """Keep verifiable notation and spelled names when nearby words need G2P."""
    start, anchored = 0, None
    for token in ANCHOR_TOKENS.finditer(text):
        known = anchor_ipa(token[0]) is not None
        if anchored is not None and anchored != known:
            yield text[start:token.start()], anchored
            start = token.start()
        anchored = known
    if start < len(text):
        yield text[start:], anchored
