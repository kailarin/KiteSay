"""Preserve written Persian pronunciation cues in the G2P output."""

import re
import unicodedata

SHORT_VOWELS = {"َ": "/", "ِ": "e", "ُ": "o", "ْ": ""}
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
NOUN_MODIFIERS = {
    "جوان", "پیر", "سالخورده", "میانسال", "بزرگ", "بزرگواری", "دانا", "دانایی",
    "مهربان", "مهربانی", "غریبه", "خوب", "خوبی", "مسن",
}
COPULAS = {"است", "بود", "هست", "نیست", "نبود", "باش", "باشد"}
CREAM_MODIFIERS = {"ضدآفتاب", "ضد", "مرطوب‌کننده", "مرطوب", "آرایشی", "ترمیم‌کننده", "دست", "صورت", "پودر"}
WORM_MODIFIERS = {"خاکی", "ابریشم", "روده", "کدو", "انگل", "ریز"}


def plain(word):
    return "".join(char for char in word if not unicodedata.combining(char))


def spellings(word):
    return re.findall(r"[^\u064b-\u065f\u0670][\u064b-\u065f\u0670]*", word)


def apply_written_vowels(word, phones, joins):
    """Edit vowel slots only if the generated stem fits the written letters."""
    groups = spellings(word.replace("‌", ""))
    if not groups or any(group[0] not in LETTERS for group in groups):
        return phones
    pattern = ""
    for index, group in enumerate(groups):
        consonant = LETTERS[group[0]]
        if group[0] == "ه" and index == len(groups) - 1 and index:
            consonant = "[he]"
        pattern += f"({consonant})([/eo]?)"
    match = re.fullmatch(pattern + r"(ye1?|1)?", phones)
    if not match:
        return phones

    result = []
    for index, group in enumerate(groups):
        stem, vowel = match.group(2 * index + 1, 2 * index + 2)
        for mark in group[1:]:
            if mark in SHORT_VOWELS:
                vowel = SHORT_VOWELS[mark]
        result.append(stem + vowel)
    suffix = match.groups()[-1] or ""
    if joins and groups[-1][0] == "ه" and "ٔ" in groups[-1]:
        return "".join(result).removesuffix("h").removesuffix("e") + "eye1"
    if joins and "ِ" in groups[-1] and not suffix.startswith("ye"):
        suffix = "1"
    return "".join(result) + suffix


def contextualize(word, phones, previous, following):
    if word == "مرد" and following in COPULAS:
        return re.sub(r"^m[/eo]rde?1?$", "m/rd", phones)
    if word == "مرد" and (following in NOUN_MODIFIERS or previous in {"هر", "یک"}):
        return re.sub(r"^m[/eo]rd(?=e?1?$)", "m/rd", phones)
    if word == "کرم" and re.fullmatch(r"k[/eo]r[/eo]?me?1?", phones):
        suffix = phones[phones.index("m") + 1:]
        if following in WORM_MODIFIERS:
            return "kerm" + suffix
        if following in CREAM_MODIFIERS or previous in {"رنگ", "به‌رنگ"}:
            return "kerem" + suffix
    return phones


def restore_spelling(text, ge2pe, *, preserve_pauses=False):
    written = text.split()
    tokens = ge2pe.split()
    if not written or not tokens:
        return ge2pe
    words = [part.strip(EDGE) for part in written]
    # A half-space may appear as a full token boundary in the G2P output.
    if len(words) < len(tokens):
        expanded = [part for word in written for part in word.split("‌") if part]
        if len(expanded) == len(tokens):
            written = expanded
            words = [part.strip(EDGE) for part in written]
    if len(words) == len(tokens):
        keys = [plain(word) for word in words]
        for index, (word, token) in enumerate(zip(words, tokens)):
            if not WORD.fullmatch(word):
                continue
            following = keys[index + 1] if index + 1 < len(words) and written[index].endswith(word) else ""
            previous = keys[index - 1] if index and written[index - 1].endswith(words[index - 1]) else ""
            punctuation = written[index].rstrip('»”"\')]}')[-1:]
            suffix = re.search(r"[.,;!،؛؟…]+$", token)
            phones = token[:suffix.start()] if suffix else token
            mark = suffix[0] if suffix else ""
            question = re.search(r"[؟?][!！]*$", written[index].rstrip('»”"\')]}'))
            if question and not plain(word).endswith(("ء", "ئ", "أ", "ؤ")):
                phones = re.sub(r"[@?]+$", "", phones) or phones
            phones = contextualize(keys[index], phones, previous, following)
            if word != keys[index]:
                phones = apply_written_vowels(word, phones, bool(following))
            if preserve_pauses and following == "" and punctuation in "،؛,;":
                phones = phones.removesuffix("1")
                mark = punctuation.translate(PAUSES)
            tokens[index] = phones + mark

    terminal = re.search(r"[.؟?!！…]+$", text.rstrip('»”"\')]}'))
    if terminal:
        marks = terminal[0].translate(TERMINALS)
        # A literal '?' in GE2PE is a glottal stop, so use its Persian counterpart.
        tokens[-1] = tokens[-1].rstrip(".؟!…") + marks.replace("?", "؟")
    return " ".join(tokens)
