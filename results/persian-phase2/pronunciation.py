"""Preserve written Persian pronunciation cues in the G2P output."""

import re
import unicodedata
from functools import lru_cache

SHORT_VOWELS = {"َ": "/", "ِ": "e", "ُ": "o", "ْ": ""}
EXPLICIT_MARKS = frozenset(SHORT_VOWELS) | {"ّ", "ٔ"}
LETTERS = dict(zip("بپتثجحخدذرزسشصضطظعغفقکلمنه", "bptsjhxdzrzs$sztz@qfqklmnh", strict=True))
LETTERS.update({
    "ژ": "(?:Z|zh|;)", "چ": "(?:[cC]|ch)",
    "خ": "(?:x|kh)", "ش": r"(?:[$S]|sh)", "ق": "(?:q|gh)", "غ": "(?:q|gh)",
    "گ": "g", "و": "[vou]", "ی": "[iy]", "آ": "@?[aA]",
    "ا": "(?:@?(?=[/eo])|@?[aAi])", "أ": "@", "ء": "@", "ئ": "@", "ؤ": "[v@o]",
})
WORD = re.compile(r"[\u0621-\u063a\u0641-\u065f\u0670\u067e\u0686\u0698\u06a9\u06af\u06cc\u200c]+")
EDGE = '«»“”"\'()[]{}،؛:؟?!,.…！'
PAUSES = str.maketrans({"،": ",", "؛": ";"})
TERMINALS = str.maketrans({"؟": "?", "！": "!"})
CLOSERS = '»”"\')]}'
TERMINAL_MARKS = re.compile(r"[.؟?!！…]+$")
PHONE_MARKS = re.compile(r"[.,;:!،؛؟…]+$")
CONSONANT_DIGRAPHS = frozenset({"sh", "zh", "kh", "gh", "ch"})
DIGRAPH_BOUNDARY = "\u200c"
REPEATED_PHONES = re.compile(r"\b(?P<block>[^\W\d_]{6,}(?: [^\W\d_]{2,}){0,2})(?: (?P=block))+\b")
NOUN_MODIFIERS = {
    "جوان", "پیر", "سالخورده", "میانسال", "بزرگ", "بزرگواری", "دانا", "دانایی",
    "مهربان", "مهربانی", "غریبه", "خوب", "خوبی", "مسن",
}
COPULAS = {"است", "بود", "هست", "نیست", "نبود", "باش", "باشد"}
PREDICATE_ADJECTIVES = {"تشنه", "گرسنه", "خسته", "بیدار", "آماده", "حاضر", "نیازمند", "ممنوع", "خالی", "شلوغ"}
OPEN_CLOSE_STATES = frozenset({"باز", "بسته"})
CLAUSE_COORDINATORS = frozenset({"و", "یا", "ولی", "اما"})
LOCATION_PREDICATES = frozenset({"نزدیک", "کنار", "داخل", "جلوی", "پشت", "روبه‌روی"})
PRONUNCIATION_REPAIRS = {
    "گزارش": (r"^go/re\$(?=e?1?$)", "gozare$"),
    "تدارکات": (r"^t/darkat(?=e?1?$)", "t/darokat"),
    "برای": (r"^b/rayeye1?$", "b/raye1"),
    "درباره": (r"^d/rbareyeye1?$", "d/rbareye1"),
    "شروع": (r"^\$oru(?:ye1)?@ye1?$", "$oru@e1"),
}
CREAM_MODIFIERS = {"ضدآفتاب", "ضد", "مرطوب‌کننده", "مرطوب", "آرایشی", "ترمیم‌کننده", "دست", "صورت", "پودر"}
WORM_MODIFIERS = {"خاکی", "ابریشم", "روده", "کدو", "انگل", "ریز"}
PAST_STEMS = ("آمد", "افتاد", "ایستاد", "برگشت", "پرید", "پرسید", "خوابید", "دوید",
              "رسید", "رفت", "سوخت", "گریخت", "مرد", "گذاشت", "گفت", "دید", "خورد",
              "گرفت", "نوشت", "داشت", "برد", "خواند")
FINITE_PAST = re.compile(rf"(?:ن)?(?:{'|'.join(PAST_STEMS)})(?:م|ی|یم|ید|ند)?$")
RETURNED_FIRST_PERSON = re.compile(r"(?:ن?(?:می‌?)?)?برگشتم$")
COME_PAST = re.compile(r"(?:ن?(?:می‌?)?)?(?:آمد|اومد)(?:م|ی|یم|ید|ند|ن)?$")
COME_PHONES = re.compile(r"(?:n[/e])?(?:mi)?@?[aAu]m[/eo]?d(?:[/eo]m|i|im|id|[/eo]nd|[/eo]n)?$")
SORAQ_PHONES = re.compile(r"sor[aA]q(?:e1?)?")
PARTICIPLE = re.compile(rf"(?:ن)?(?:{'|'.join(PAST_STEMS)})ه$")
PAST_AUXILIARY = re.compile(r"(?:ن)?بود(?:م|ی|یم|ید|ند)?$")
VERB_STEMS = {"توان", "خواه", "دان", "رس", "آی", "رو", "گفت", "گو", "رفت", "دانست", "خوان",
              "فهم", "پرس", "بین", "دید", "شنو", "شنید", "گیر", "گرفت", "نویس", "نوشت", "کن",
              "کرد", "شو", "شد", "کش", "کشید", "برگرد", "برگشت", "افت", "افتاد", "خورد", "خور"}
VERBAL_SPACES = re.compile(rf"(?<![\w‌])(ن?می) +(?=(?:{'|'.join(sorted(VERB_STEMS))})(?:م|ی|د|یم|ید|ند|ه|ن)?(?![\w‌]))")
HOURS = frozenset("یک دو سه چهار پنج شش هفت هشت نه ده یازده دوازده سیزده چهارده پانزده شانزده "
                  "هفده هجده نوزده بیست".split())
CLOCK_GOVERNORS = {"از", "تا", "حدود", "حوالی", "قبل", "بعد", "بین", "راس", "رأس", "نزدیک", "زنگ", "عقربه"}
DURATION_UNITS = frozenset("ثانیه دقیقه ساعت شبانه‌روز روز هفته ماه سال".split())
LOCATION_WORDS = frozenset("روی توی در داخل زیر بالای پایین کنار پشت".split())
WRITING_SURFACES = frozenset("برگه کاغذ دفتر دفترچه تخته صفحه مقوا تابلو دیوار نقشه تصویر کارت فرم بوم".split())
COUNT_WORDS = HOURS | frozenset("چند سی چهل پنجاه شصت هفتاد هشتاد نود صد هزار".split())
COUNTED_CONTENT = frozenset("خط سطر عبارت متن جمله کلمه واژه نکته سؤال سوال حرف عدد رقم نام شماره بیت بند پاراگراف "
                            "علامت نشانه دایره مربع مثلث شکل تصویر نقطه طرح".split())
WRITING_ACTIONS = frozenset("یادداشت ثبت رسم تایپ درج اضافه پاک ویرایش".split())
LIGHT_VERB = re.compile(r"ن?(?:می‌?)?(?:کرد(?:م|ی|یم|ید|ند|ن|ه)?|ب?کن(?:م|ی|د|یم|ید|ند|ن|ه)?)")
CONTENT_VERB = re.compile(
    r"(?:ن?(?:می‌?)?(?:نوشت|کشید|خواند|دید|گذاشت|زد)(?:م|ی|یم|ید|ند|ن|ه)?"
    r"|(?:ن?می‌?|ب|ن)(?:نویس|کش|خوان|بین|گذار|زن)(?:م|ی|د|یم|ید|ند|ن|ه)?)")
COLORS = {"آبی", "بنفش", "خاکستری", "زرد", "سبز", "سرخ", "سفید", "سیاه", "قهوه‌ای",
          "صورتی", "قرمز", "نارنجی", "نخودی", "کرم"}
COLOR_NOUNS = {"پرده", "دیوار", "در", "لباس", "کاغذ", "پارچه", "پاکت", "فرش", "پیراهن", "مانتو",
               "کیف", "کفش", "شال", "پالتو", "رنگ", "رنگش", "رنگشان", "رنگشون"}
BELL_COMPLEMENTS = frozenset("تلفن ساعت در مدرسه خطر هشدار تفریح استراحت".split())
DETERMINERS = frozenset("این آن همین همان یک هر".split())
ROLE_HEADS = frozenset("معلم استاد آموزگار دبیر مدیر سرپرست مسئول پزشک پرستار درمانگر داروساز پژوهشگر دانشجو "
                       "دانش‌آموز کارشناس بازرس حسابرس حسابدار وکیل قاضی سردفتر تعمیرکار تکنسین مهندس راننده "
                       "مربی داور گوینده خبرنگار مترجم تدوینگر فروشنده کارمند نویسنده معمار نقاش نجار کارگر آشپز".split())
AFFILIATIONS = frozenset("مدرسه کلاس دانشگاه دانشکده شرکت کارخانه کارگاه اداره مرکز بخش گروه باشگاه بیمارستان تیم شیفت".split())
OBJECT_HEADS = DETERMINERS | frozenset("معیارنامه برگه فرم کارنامه دفتر دفترچه پرونده نتیجه نمونه گزارش برنامه جدول فهرست "
                                       "سند نامه قرارداد قطعه دستگاه سفارش ابزار نقشه تصویر متن کتاب یادداشت محصول کلید بسته "
                                       "رمز شناسه گوشی تلفن مدار مدارک رسید مبلغ هزینه فاکتور آزمون تمرین فایل".split())
OBJECT_ACTION = re.compile(r"(?:ن?می‌?)?(?:برداشت|آورد|برد|گرفت|دید|نوشت|خواند|گذاشت|داد|کشید|کرد|یافت|"
                           r"خرید|فروخت|ساخت|فرستاد|پذیرفت|شنید|شمرد|زد)(?:ند)?$")
DOUBLED_CONSONANT = re.compile(r"([bptdszjhqxgkfvmnlr$SZcC])\1+")
LEXICAL_VOWELS = {"پرتو": "o", "آهو": "u", "بازو": "u", "آرزو": "u"}
DIGGING_OBJECTS = {"خاک", "زمین", "چاله", "چاه", "گودال", "کانال", "حفره"}
SUBJUNCTIVE_CUES = {"باید", "شاید", "اگر", "تا", "کاش", "لازم", "بتواند", "توانست"}
REACH_PAST = re.compile(r"(?:ن?(?:می‌?)?)رسید(?:م|ی|یم|ید|ند|ن)?$")
GO_PAST = re.compile(r"(?:ن?(?:می‌?)?)رفت(?:م|ی|یم|ید|ند)?$")
SWEEP_COMPOUND_TAILS = {"رو", "روب", "روی"}


def plain(word):
    return "".join(char for char in word if not unicodedata.combining(char))


def unexpected_repetition(written, ipa):
    if REPEATED_PHONES.search(ipa) is None:
        return False
    words = WORD.findall(plain(written).replace("\u200c", " "))
    # The user may have written emphasis, echoes, or consecutive equal digits.
    for width in range(1, 4):
        if any(words[i:i+width] == words[i+width:i+2*width] for i in range(len(words) - 2*width + 1)):
            return False
    return True


def spellings(word):
    return re.findall(r"[^\u064b-\u065f\u0670][\u064b-\u065f\u0670]*", word)


@lru_cache(maxsize=4096)
def stem_pattern(groups):
    if not groups or any(group[0] not in LETTERS for group in groups):
        return None
    pattern = ""
    for index, group in enumerate(groups):
        consonant = LETTERS[group[0]]
        if group[0] == "ه" and index == len(groups) - 1 and index:
            consonant = "[he]"
        if "ّ" in group and group[0] not in "اآ":
            name = f"letter{index}"
            pattern += f"(?P<{name}>{consonant})(?P={name})?([/eo]?)"
        else:
            pattern += f"({consonant})([/eo]?)"
    return re.compile(pattern)


def apply_written_vowels(word, phones, joins):
    """Edit vowel slots only if the generated stem fits the written letters."""
    groups = tuple(spellings(word.replace("‌", "")))
    pattern = stem_pattern(groups)
    if pattern is None:
        return phones
    inflected = re.compile(pattern.pattern + r"(ye1?|1)?")
    match = inflected.fullmatch(phones)
    if not match and "ْ" in word:
        # A written sukun supplies the boundary of an adjacent consonant pair.
        clusters = [2 * i + 1 for i, group in enumerate(groups[:-1]) if "ْ" in group]
        candidates = {}
        for offset, phone in enumerate(phones):
            if phone not in "bptdszjhqxgkfvmnlr$SZcC@":
                continue
            shorter = phones[:offset] + phones[offset + 1:]
            candidate = inflected.fullmatch(shorter)
            if candidate and any(candidate.end(slot) == candidate.start(slot + 2) == offset for slot in clusters):
                candidates[shorter] = candidate
        if len(candidates) == 1:
            match = next(iter(candidates.values()))
    if not match and word.endswith("ء"):
        match = inflected.fullmatch(phones + "@")
    if not match:
        return phones

    long_alef = {i for i in range(1, len(groups)) if groups[i][0] == "ا" and "ّ" in groups[i - 1]
                 and not SHORT_VOWELS.keys() & set(groups[i - 1])}
    lexical_vowel = (LEXICAL_VOWELS.get(plain(word))
                     if joins and groups[-1][0] == "و" and "ِ" in groups[-1] else None)
    result = []
    for index, group in enumerate(groups):
        stem, vowel = match.group(2 * index + 1, 2 * index + 2)
        for mark in group[1:]:
            if mark in SHORT_VOWELS and not (joins and index == len(groups) - 1 and mark == "ِ"):
                vowel = SHORT_VOWELS[mark]
        if "ّ" in group and group[0] not in "اآ":
            stem *= 2
        if index + 1 in long_alef:
            vowel = ""
        if index in long_alef:
            stem, vowel = "a", ""
        if lexical_vowel and index == len(groups) - 2 and not SHORT_VOWELS.keys() & set(group):
            vowel = ""
        if lexical_vowel and index == len(groups) - 1:
            stem, vowel = lexical_vowel, ""
        result.append(stem + vowel)
    suffix = match.groups()[-1] or ""
    if joins and groups[-1][0] == "ه" and "ٔ" in groups[-1]:
        return "".join(result).removesuffix("h").removesuffix("e") + "eye1"
    if joins and "ِ" in groups[-1]:
        stem = "".join(result).removesuffix("e") if groups[-1][0] != "ه" else "".join(result)
        ends_in_vowel = stem.endswith(("a", "A", "u", "i", "e")) or (
            groups[-1][0] == "و" and stem.endswith("o"))
        return stem + ("ye1" if ends_in_vowel else "e1")
    return "".join(result) + suffix


def contextualize(word, phones, previous, following, *, color_modifier=False):
    if repair := PRONUNCIATION_REPAIRS.get(word):
        pattern, replacement = repair
        phones = re.sub(pattern, replacement, phones)
    if REACH_PAST.fullmatch(word):
        phones = re.sub(r"r[/o](?=sid)", "re", phones)
    if word == "مرد" and following in COPULAS:
        return re.sub(r"^m[/eo]rde?1?$", "m/rd", phones)
    if word == "مرد" and (following in NOUN_MODIFIERS or previous in {"هر", "یک"}):
        return re.sub(r"^m[/eo]rd(?=e?1?$)", "m/rd", phones)
    if word == "مبدل" and (previous in {"سوی", "ورودی", "خروجی", "ظرفیت"}
                           or following in {"حرارتی", "کاتالیستی"}):
        return re.sub(r"^mob/dd/l(?=e?1?$)", "mob/ddel", phones)
    cream_stem = re.fullmatch(r"k[/eo]r(?:[/eo]r)?[/eo]?m(e?1?)", phones) if word == "کرم" else None
    if cream_stem:
        suffix = cream_stem[1]
        if following in WORM_MODIFIERS:
            return "kerm" + suffix
        if color_modifier or following in CREAM_MODIFIERS or previous in {"رنگ", "به‌رنگ"}:
            return "kerem" + suffix
    return phones


def remove_inferred_ezafe(word, phones, *, allow_gemination=False):
    if word.endswith(("ِ", "ٔ")):
        return phones
    pattern = stem_pattern(tuple(spellings(word.replace("‌", ""))))
    if pattern is None:
        return phones

    def matches(value):
        return (pattern.fullmatch(value)
                or allow_gemination and pattern.fullmatch(DOUBLED_CONSONANT.sub(r"\1", value)))

    body = phones.removesuffix("1")
    ending = "ye" if plain(word).endswith(("ه", "ا", "آ", "و", "ی")) else "e"
    if body.endswith(ending) and matches(body[:-len(ending)]):
        body = body[:-len(ending)]
    if matches(body):
        # The converter discards this separator but it prevents a lexical
        # final vowel from being interpreted as a new ezafe.
        return body + "‌" if body.endswith(ending) else body
    return phones


def repair_ezafe_form(word, phones):
    if not phones.endswith("eye1") or word.endswith(("ه", "ا", "آ", "و", "ی")):
        return phones
    pattern = stem_pattern(tuple(spellings(word.replace("‌", ""))))
    stem = phones.removesuffix("eye1")
    return stem + "e1" if pattern and pattern.fullmatch(stem) else phones


def color_predicate(keys, index):
    return (index > 0 and index + 1 < len(keys) and keys[index] in COLORS
            and keys[index + 1] in COPULAS
            and (keys[index - 1] in COLOR_NOUNS or "رنگ" in keys[max(0, index - 4):index]))


def writing_predicate(keys, index):
    return (index + 1 < len(keys) and keys[index] in WRITING_ACTIONS
            and LIGHT_VERB.fullmatch(keys[index + 1]) is not None)


def counted_object_boundary(keys, index):
    """Recognize a locative followed by a counted object within this clause."""
    if (not index or keys[index] not in WRITING_SURFACES or keys[index-1] not in LOCATION_WORDS
            or index + 3 >= len(keys) or keys[index+1] not in COUNT_WORDS):
        return False
    noun = index + 2
    if keys[noun] == "تا":
        noun += 1
    if keys[noun] not in COUNTED_CONTENT:
        return False
    for pos in range(noun + 1, min(len(keys), noun + 6)):
        if keys[pos] in CLAUSE_COORDINATORS:
            break
        if CONTENT_VERB.fullmatch(keys[pos]) or writing_predicate(keys, pos):
            return True
    return False


def blocks_ezafe(keys, index):
    following = keys[index + 1:]
    if not following:
        return False
    if RETURNED_FIRST_PERSON.fullmatch(following[0]) or (len(following) == 1 and FINITE_PAST.fullmatch(following[0])):
        return True
    if len(following) == 2 and (following[0] in PREDICATE_ADJECTIVES and following[1] in COPULAS
                               or PARTICIPLE.fullmatch(following[0]) and PAST_AUXILIARY.fullmatch(following[1])):
        return True
    if (len(following) >= 2 and following[0] in OPEN_CLOSE_STATES and following[1] in COPULAS
            and (len(following) == 2 or following[2] in CLAUSE_COORDINATORS)):
        return True
    if following[0] in LOCATION_PREDICATES:
        predicate = following[:following.index("و")] if "و" in following else following
        if len(predicate) == 3 and predicate[-1] in COPULAS:
            return True
        if len(predicate) == 4 and PARTICIPLE.fullmatch(predicate[-2]) and predicate[-1] in COPULAS:
            return True
    if color_predicate(keys, index + 1):
        return True
    if (len(following) >= 3 and following[0] in HOURS and following[1] in DURATION_UNITS
            and following[2] in {"زودتر", "دیرتر"} and not {"را", "رو"}.intersection(following[3:])):
        return True
    return (len(following) > 2 and following[0] == "ساعت" and following[1] in HOURS
            and keys[index] not in CLOCK_GOVERNORS and not {"را", "رو"}.intersection(following[2:]))


def bell_complement(keys, index):
    if index + 1 >= len(keys) or keys[index + 1] not in BELL_COMPLEMENTS:
        return False
    noun = keys[index + 1]
    after = keys[index + 2] if index + 2 < len(keys) else ""
    if noun == "در":
        return not after or after in {"به", "را", "رو", "خراب", "بلند", "قطع", "سالم"}
    return noun != "ساعت" or after not in HOURS


def written_link_spans(text):
    """Keep written ezafe and established noun complements together in documents."""
    words = tuple(WORD.finditer(text))
    keys = [plain(word[0]) for word in words]
    for i, (head, dependent) in enumerate(zip(words, words[1:])):
        gap = text[head.end():dependent.start()]
        if not gap or gap.strip(" \t\u00a0\u202f"):
            continue
        if (head[0].endswith(("ِ", "ٔ", "ه‌ی"))
                or keys[i] == "زنگ" and bell_complement(keys, i)):
            yield head.start(), dependent.end()


def subject_boundary(words, keys):
    """Find a short subject before a separate, marked direct object."""
    head = int(bool(keys) and keys[0] in DETERMINERS)
    if len(keys) < head + 4:
        return None
    role = keys[head]
    person = role in ROLE_HEADS or any(role.removesuffix(ending) in ROLE_HEADS
                                       for ending in ("‌ها", "ها", "ان"))
    bell = role == "زنگ" and bell_complement(keys, head)
    if not (person or bell):
        return None
    end = head + int(bell or keys[head + 1] in AFFILIATIONS)
    following = keys[end + 1:]
    if not following or words[end].endswith(("ِ", "ٔ")):
        return None
    if following[0] not in OBJECT_HEADS and not (bell and following[0] in {"خوابم", "خوابمان"}):
        return None
    marker = next((i for i, word in enumerate(following[1:6], 1) if word in {"را", "رو"}), None)
    if marker is None:
        return None
    predicate = following[marker + 1:marker + 8]
    if "و" in predicate:
        predicate = predicate[:predicate.index("و")]
    if any(OBJECT_ACTION.fullmatch(word) for word in predicate):
        return end
    return None


def terminal_marks(text):
    match = TERMINAL_MARKS.search(text.rstrip(CLOSERS))
    return match[0] if match else ""


def normalize_terminal_marks(text):
    text = re.sub(r"(?<=[؟?!！])\s+(?=[؟?!！])", "", text)
    return re.sub(r"\.{3,}", "…", text)


def normalize_verbal_spaces(text):
    return VERBAL_SPACES.sub(r"\1‌", text)


def pronunciation_prompt(text):
    marks = terminal_marks(text)
    if marks and (len(marks) > 1 or marks == "…"):
        stem = text[:-len(marks)].rstrip()
        return stem + ("؟" if {"؟", "?"}.intersection(marks) else "") if stem else text
    return text.removesuffix(":").rstrip() or text


def align_written_words(written, tokens, *, compound_boundaries=None):
    """Resolve selective half-space splits if their phone groups agree."""
    if len(written) == len(tokens):
        return written
    @lru_cache(maxsize=None)
    def align(word_index, phone_index):
        if word_index == len(written):
            return 0, () if phone_index == len(tokens) else None
        if phone_index >= len(tokens):
            return 0, None
        word = written[word_index]
        components = tuple(piece for piece in word.split("‌") if piece)
        options = [(1, (word,))]
        if len(components) > 1:
            options.append((1, components))
        if word_index + 1 < len(written) and WORD.fullmatch(word):
            options.append((2, ("‌".join(written[word_index:word_index + 2]),)))
        best_score, best = -1, None
        for consumed, pieces in options:
            end = phone_index + len(pieces)
            observed = tokens[phone_index:end]
            if len(observed) != len(pieces):
                continue
            matching = 0
            for piece, token in zip(pieces, observed):
                groups = tuple(spellings(piece.strip(EDGE).replace("‌", "")))
                pattern = stem_pattern(groups)
                token = PHONE_MARKS.sub("", token).removesuffix("1")
                matching += bool(pattern and (
                    pattern.fullmatch(token) or token.endswith("ye") and pattern.fullmatch(token[:-2])))
            if (len(pieces) > 1 or consumed > 1) and matching != len(pieces):
                continue
            score, rest = align(word_index + consumed, end)
            score += matching + int(consumed > 1)
            if rest is not None and score > best_score:
                boundaries = (len(pieces) > 1,) * (len(pieces) - 1) + (False,)
                best_score, best = score, tuple(zip(pieces, boundaries, strict=True)) + rest
        return best_score, best

    result = align(0, 0)[1] or ()
    if compound_boundaries is not None:
        compound_boundaries.update(i for i, (_, internal) in enumerate(result) if internal)
    return tuple(word for word, _ in result)


def marked_word_matches(word, token):
    word = word.strip(EDGE)
    if not EXPLICIT_MARKS.intersection(word):
        return None
    pattern = stem_pattern(tuple(spellings(word.replace("‌", ""))))
    if pattern is None:
        return None
    token = PHONE_MARKS.sub("", token).removesuffix("1")
    return bool(pattern.fullmatch(token) or token.endswith("ye") and pattern.fullmatch(token[:-2]))


def unmatched_marked_words(text, phones):
    """Return suspect indices, or None if the words and phone tokens cannot align."""
    written = text.split()
    tokens = phones.split()
    if not any(EXPLICIT_MARKS.intersection(word) for word in written):
        return []
    if len(written) != len(tokens):
        return None
    return [i for i, (word, phone) in enumerate(zip(written, tokens, strict=True))
            if marked_word_matches(word, phone) is False]


def recover_marked_words(text, original, alternate, mismatches):
    """Replace mismatched marked tokens when an unmarked reading fits their letters."""
    written = text.split()
    replacement = alternate.split()
    if len(replacement) != len(written):
        return original
    if mismatches is None:
        return original if unmatched_marked_words(text, alternate) else alternate
    tokens = original.split()
    for i in mismatches:
        if marked_word_matches(written[i], replacement[i]):
            tokens[i] = replacement[i]
    return " ".join(tokens)


def repair_semicolon(text, ge2pe):
    # The phoneme model also uses semicolon for ژ, including inside joined words.
    ambiguous = ge2pe.count(";")
    if not ambiguous or ";" in text or "؛" in text:
        return ge2pe
    written_zhe = text.count("ژ")
    if written_zhe == ambiguous + ge2pe.count("Z") + ge2pe.count("zh"):
        return ge2pe.replace(";", "Z")
    if written_zhe or ambiguous != 1:
        return ge2pe
    offset = ge2pe.index(";")
    candidate = ge2pe.replace(";", "z")
    for word in WORD.finditer(text):
        groups = tuple(spellings(word[0].replace("‌", "")))
        slots = [2 * i + 1 for i, group in enumerate(groups) if group[0] in "زذضظ"]
        if len(groups) < 4 or not slots:
            continue
        pattern = stem_pattern(groups)
        if pattern and any(match.start(slot) == offset for match in pattern.finditer(candidate) for slot in slots):
            return candidate
    return ge2pe


@lru_cache(maxsize=4096)
def digraph_stem(word):
    groups = tuple(spellings(word.replace(DIGRAPH_BOUNDARY, "")))
    slots = []
    for i, (left, right) in enumerate(zip(groups, groups[1:])):
        # These spellings can encode a single consonant or two adjacent ones.
        if right[0] not in "حه":
            continue
        first = LETTERS.get(left[0])
        if first and first + "h" in CONSONANT_DIGRAPHS:
            slots.append(2 * i + 1)
    return (stem_pattern(groups), slots) if slots else (None, ())


def separate_written_consonants(written, ge2pe):
    if not any(pair in ge2pe for pair in CONSONANT_DIGRAPHS):
        return ge2pe
    words = [match[0] for match in WORD.finditer(written)]
    tokens = ge2pe.split()
    offsets = set()

    def collect(match, slots, start=0):
        for left in slots:
            right = left + 2
            if (match.end(left) == match.start(right)
                    and match[left] + match[right] in CONSONANT_DIGRAPHS):
                offsets.add(start + match.end(left))

    if len(words) == len(tokens):
        start = 0
        for word, token in zip(words, tokens, strict=True):
            pattern, slots = digraph_stem(word)
            match = pattern.fullmatch(PHONE_MARKS.sub("", token).removesuffix("1")) if pattern else None
            if match:
                collect(match, slots, start)
            start += len(token) + 1
    else:
        # A complete written stem can still match inside a merged phone token.
        for word in set(words):
            if len(plain(word)) < 4:
                continue
            pattern, slots = digraph_stem(word)
            if pattern:
                for match in pattern.finditer(ge2pe):
                    collect(match, slots)
    for offset in sorted(offsets, reverse=True):
        ge2pe = ge2pe[:offset] + DIGRAPH_BOUNDARY + ge2pe[offset:]
    return ge2pe


def remove_inserted_az_after_baad(written, tokens):
    keys = [plain(word.strip(EDGE)) for word in written]
    written_baad = [i for i, key in enumerate(keys) if key == "بعد"]
    spoken_baad = [i for i, token in enumerate(tokens) if token == "b/@d"]
    if len(written_baad) != len(spoken_baad):
        return
    for word, sound in reversed(list(zip(written_baad, spoken_baad, strict=True))):
        if word + 1 >= len(keys) or sound + 2 >= len(tokens) or tokens[sound + 1] != "@/z":
            continue
        following = keys[word + 1]
        phones = PHONE_MARKS.sub("", tokens[sound + 2])
        if (COME_PAST.fullmatch(following) and COME_PHONES.fullmatch(phones)
                or following == "سراغ" and SORAQ_PHONES.fullmatch(phones)):
            del tokens[sound + 1]


def restore_spelling(text, ge2pe, *, preserve_pauses=False, counted_phrases=False):
    ge2pe = repair_semicolon(text, ge2pe)
    written = text.split()
    tokens = ge2pe.split()
    if not written or not tokens:
        return ge2pe
    if "b/@d @/z" in ge2pe:
        remove_inserted_az_after_baad(written, tokens)
    compound_boundaries = set()
    written = align_written_words(written, tokens, compound_boundaries=compound_boundaries)
    if written:
        words = [part.strip(EDGE) for part in written]
        keys = [plain(word) for word in words]
        # Punctuation partitions grammatical evidence into separate clauses.
        breaks = [i + 1 for i, part in enumerate(written) if part.rstrip(CLOSERS).endswith(
            ("،", ",", "؛", ";", ":", ".", "؟", "?", "!", "！", "…"))] + [len(words)]
        start = 0
        end = breaks.pop(0)
        boundary = subject_boundary(words[start:end], keys[start:end])
        for index, (word, token) in enumerate(zip(words, tokens)):
            if index == end:
                start, end = end, breaks.pop(0)
                boundary = subject_boundary(words[start:end], keys[start:end])
            if not WORD.fullmatch(word):
                continue
            following = keys[index + 1] if index + 1 < end else ""
            previous = keys[index - 1] if index > start else ""
            punctuation = written[index].rstrip(CLOSERS)[-1:]
            if keys[index].endswith("ژ"):
                token = re.sub(r";(?=[.,;:!،؛؟…]*$)", "Z", token, count=1)
            suffix = PHONE_MARKS.search(token)
            phones = token[:suffix.start()] if suffix else token
            if "ژ" in keys[index]:
                pattern = stem_pattern(tuple(spellings(word.replace("‌", ""))))
                if pattern and pattern.fullmatch(phones.removesuffix("1")):
                    phones = phones.replace(";", "Z")
            mark = suffix[0] if suffix else ""
            marks = terminal_marks(written[index])
            if ("؟" in marks or "?" in marks) and not keys[index].endswith(("ء", "ئ", "أ", "ؤ")):
                phones = re.sub(r"[@?]+$", "", phones) or phones
            marked_color_head = previous in COLOR_NOUNS and words[index - 1].endswith(("ِ", "ٔ"))
            phones = contextualize(keys[index], phones, previous, following, color_modifier=marked_color_head)
            if (word == keys[index] and GO_PAST.fullmatch(word)
                    and previous not in {"را", "رو"}
                    and not (following == "و" and index + 2 < end and keys[index + 2] in SWEEP_COMPOUND_TAILS)):
                phones = re.sub(r"^((?:n[/e])?(?:mi)?)ro(?=ft)", r"\1r/", phones)
            if keys[index] == "کرم" and color_predicate(keys[start:end], index - start):
                phones = re.sub(r"^k[/eo]r[/eo]?m(?=e?1?$)", "kerem", phones)
            if word != keys[index]:
                phones = apply_written_vowels(word, phones, bool(following))
            if following:
                phones = repair_ezafe_form(keys[index], phones)
            if (word == "کَند" and index >= start + 2 and not following
                    and keys[index - 1] in {"را", "رو"} and keys[index - 2] in DIGGING_OBJECTS
                    and not SUBJUNCTIVE_CUES.intersection(keys[start:index - 2]) and phones == "k/n/d"):
                phones = "k/nd"
            if word.removesuffix("ِ") == "مدرک":
                phones = re.sub(r"^m/drek(?=e?1?$)", "m/dr/k", phones)
            if word in {"بایست", "بایستید"} and marks and not following:
                phones = re.sub(r"^bayest(?=(?:id)?$)", "bayist", phones)
            is_boundary = index - start == boundary
            counted = predicate = False
            # Between two verbs, colloquial /o/ is unstressed. A glottal onset
            # after the final stop can make it sound like a new word.
            if (counted_phrases and word == "و" and phones == "@o"
                    and previous.endswith("ت") and FINITE_PAST.fullmatch(previous)
                    and FINITE_PAST.fullmatch(following)):
                phones = "o"
            if counted_phrases and not word.endswith(("ِ", "ٔ", "ه‌ی")):
                counted = counted_object_boundary(keys[start:end], index - start)
                predicate = (keys[index] in COUNTED_CONTENT and index > start
                             and (previous in COUNT_WORDS or previous == "تا" and index > start + 1
                                  and keys[index - 2] in COUNT_WORDS)
                             and writing_predicate(keys[:end], index + 1))
            if word == keys[index] and phones.endswith("he1") and RETURNED_FIRST_PERSON.fullmatch(following):
                phones = phones.removesuffix("e1")
            if (counted or predicate or is_boundary or index in compound_boundaries
                    or following and blocks_ezafe(keys[start:end], index - start)):
                phones = remove_inferred_ezafe(word, phones, allow_gemination=is_boundary)
            if (keys[index] == "زنگ" and bell_complement(keys[:end], index)
                    and re.fullmatch(r"z/ng?(?:e1?)?", phones)):
                phones = "z/nge1"
            if preserve_pauses and is_boundary:
                mark = ","
            # Preserve a weak final vowel before the count. Use only a model
            # boundary, leaving written marks and their explicit pauses alone.
            if (counted and preserve_pauses and word.endswith("ه") and phones.endswith("e")
                    and not mark and not re.search("[،,؛;]", text)):
                mark = ";"
            if preserve_pauses and following == "" and punctuation in {"،", "؛", ",", ";", ":"}:
                phones = phones.removesuffix("1")
                mark = punctuation.translate(PAUSES)
            if marks:
                mark = marks.translate(TERMINALS).replace("?", "؟")
            tokens[index] = phones + mark

    terminal = terminal_marks(text)
    if terminal:
        marks = terminal.translate(TERMINALS)
        # A literal '?' in GE2PE is a glottal stop, so use its Persian counterpart.
        tokens[-1] = tokens[-1].rstrip(".؟!…") + marks.replace("?", "؟")
    return separate_written_consonants(text, " ".join(tokens))
