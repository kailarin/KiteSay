"""Score literal and orthographic differences in Persian speech recognition."""

from collections import deque
import re
import unicodedata

from math_reading import OPERATORS
from physical_units import unit_words
from spoken_text import DIGITS, FORMAT_CONTROLS, LETTER_NAMES, TOKEN, scalar_words


SCORING_VERSION = 7


LETTERS = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ؤ": "و", "أ": "ا", "إ": "ا", "‌": " "})
STANDALONE_LATIN_LETTER = re.compile(r"(?<![\w./-])[A-Za-z](?!\w|[./-][A-Za-z0-9])")
MARKED_WORD = re.compile(r"[\w\u064b-\u065f\u0670\u200c]+")
NUMBER = re.compile(
    r"(?<![\w‌+−/.:٫٬-])[+−-]?(?:[0-9]{1,3}(?:[,٬][0-9]{3})+|[0-9]+)"
    r"(?:[.٫][0-9]+)?(?:[ \t]*[%٪])?(?![\w‌]|[.,٫٬:+−/-][0-9])"
)
OPERAND = r"(?:[A-Za-zΑ-Ωα-ω]|\d+(?:[.٫]\d+)?)"
FORMULA_OPERATOR = re.compile(r"[+−\-×*÷/=<>≤≥≠^]")
FORMULA = re.compile(rf"(?<![\w./-]){OPERAND}(?:[ \t]*{FORMULA_OPERATOR.pattern}[ \t]*{OPERAND})+(?![\w./-])")


def clean(text):
    text = unicodedata.normalize("NFKC", text).translate(LETTERS)
    text = FORMULA.sub(
        lambda match: FORMULA_OPERATOR.sub(lambda op: f" {OPERATORS[op[0]]} ", match[0]), text
    )
    text = "".join(char for char in text if unicodedata.category(char)[0] != "M")
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def edit_count(left, right):
    previous = list(range(len(right) + 1))
    for index, expected in enumerate(left, 1):
        current = [index]
        for col, observed in enumerate(right, 1):
            current.append(min(previous[col] + 1, current[-1] + 1, previous[col - 1] + (expected != observed)))
        previous = current
    return previous[-1]


def normalized_text(text, cardinal):
    text = FORMAT_CONTROLS.sub("", unicodedata.normalize("NFC", text)).translate(DIGITS)
    parts, cursor = [], 0
    for match in TOKEN.finditer(text):
        if match.lastgroup == "measurement":
            start, end = match.span("unit")
            numeric = str if cardinal is None else lambda value: scalar_words(value, cardinal)
            parts.extend((text[cursor:start], " ", unit_words(match["unit"], numeric)))
            cursor = end
    text = unicodedata.normalize("NFKC", "".join([*parts, text[cursor:]])).casefold()
    if cardinal is not None:
        def number(match):
            value = match[0]
            percent = value.endswith(("%", "٪"))
            reading = scalar_words(value[:-1].rstrip() if percent else value, cardinal)
            return reading + (" درصد" if percent else "")
        text = NUMBER.sub(number, text)
    return clean(text)


def joined_words(words):
    return [tuple("".join(words[end-width:end]) for width in range(1, min(end, 3) + 1))
            for end in range(len(words) + 1)]


def spacing_edits(reference, hypothesis):
    """Ignore exact character matches across up to three adjacent word tokens."""
    expected, observed = joined_words(reference), joined_words(hypothesis)
    recent = deque([list(range(len(hypothesis) + 1))], maxlen=3)
    for i, endings in enumerate(expected[1:], 1):
        row = [i]
        previous = recent[-1]
        for j, candidates in enumerate(observed[1:], 1):
            score = min(previous[j] + 1, row[j - 1] + 1,
                        previous[j - 1] + (endings[0] != candidates[0]))
            if score:
                for width, letters in enumerate(endings, 1):
                    for other_width, candidate in enumerate(candidates, 1):
                        if width + other_width > 2 and letters == candidate:
                            score = min(score, recent[-width][j - other_width])
            row.append(score)
        recent.append(row)
    return recent[-1][-1]


def recognition_scores(reference, hypothesis, *, cardinal=None):
    expected, observed = clean(reference), clean(hypothesis)
    written = set(MARKED_WORD.findall(unicodedata.normalize("NFKC", reference)))
    spelled_letters = {letter: name for letter, name in LETTER_NAMES.items()
                       if name in written and any(unicodedata.combining(char) for char in name)}

    def letter_name(match):
        return spelled_letters.get(match[0].lower(), match[0])

    canonical = normalized_text(STANDALONE_LATIN_LETTER.sub(letter_name, reference), cardinal)
    recognized = normalized_text(STANDALONE_LATIN_LETTER.sub(letter_name, hypothesis), cardinal)
    words, recognized_words = canonical.split(), recognized.split()
    return dict(
        recognized=hypothesis,
        chars=len(expected.replace(" ", "")),
        char_edits=edit_count(expected.replace(" ", ""), observed.replace(" ", "")),
        words=len(expected.split()),
        word_edits=edit_count(expected.split(), observed.split()),
        normalized_chars=len(canonical.replace(" ", "")),
        normalized_char_edits=edit_count(canonical.replace(" ", ""), recognized.replace(" ", "")),
        normalized_words=len(words),
        normalized_word_edits=edit_count(words, recognized_words),
        spacing_word_edits=spacing_edits(words, recognized_words),
    )
