"""Plan and render local language switches in Persian speech."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
from functools import lru_cache
import base64
import json
from math import gcd
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unicodedata

import numpy as np
import regex
from scipy.signal import resample_poly

from audio_io import validate_audio
from spoken_text import DELIMITED_MATH, DIGITS, TOKEN, inline_tags, notation_tokens, url_spans
from programming_reading import code_regions

LOCALE = r"[a-z]{2,3}(?:-[A-Z]{2}|-[0-9]{3})?"
LANGUAGE_TAG = re.compile(rf"\[\[(?P<locale>{LOCALE}):(?P<text>[^\[\]\n]+)\]\]")
TAG_START = re.compile(r"\[\[[a-z]{2,3}(?:-|:)", re.I)
ASCII_QUANTITY = r"[+-]?[0-9]+(?:[.,][0-9]+)*"
NUMERIC_BRIDGE = re.compile(rf"[ \t]+{ASCII_QUANTITY}[ \t]+")
NUMERIC_PREFIX = re.compile(rf"[ \t]*{ASCII_QUANTITY}[ \t]+")
NUMERIC_SUFFIX = re.compile(rf"[ \t]+{ASCII_QUANTITY}(?=[ \t.?!,;:]*$)")
ENGLISH_NUMERIC_MARKS = str.maketrans("٫٬", ".,")
DOTTED_ACRONYM = r"(?<!\w)(?:[A-Z]\.){2,}"
SCRIPT_SETS = (
    r"\p{Latin}", r"\p{Arabic}", r"\p{Cyrillic}", r"\p{Greek}", r"\p{Devanagari}",
    r"\p{Han}\p{Hiragana}\p{Katakana}", r"\p{Hangul}", r"\p{Georgian}", r"\p{Malayalam}",
    r"\p{Hebrew}", r"\p{Armenian}", r"\p{Thai}", r"\p{Tamil}", r"\p{Bengali}",
)
WORD = regex.compile(DOTTED_ACRONYM + "|" + "|".join(
    rf"[{script}][{script}\p{{M}}\u200c]*(?:[-'’][{script}][{script}\p{{M}}\u200c]*)*"
    for script in SCRIPT_SETS
))
GREEK_PHRASE = regex.compile(r"(?<![\p{L}\p{M}])\p{Greek}[\p{Greek}\p{M}]*"
                             r"(?:[ \t]+\p{Greek}[\p{Greek}\p{M}]*)*(?![\p{L}\p{M}])")
HINT = re.compile(r"(?:به\s+(?:زبان\s+)?|(?:واژه[ٔ‌ی]*|عبارت|نام)\s+)(?P<name>"
                  r"انگلیسی|فرانسوی|آلمانی|اسپانیایی|پرتغالی|ایتالیایی|عربی|روسی|اوکراینی|ترکی|چینی|هندی|"
                  r"اردو|هلندی|لهستانی|ویتنامی|یونانی|سوئدی|اندونزیایی|گرجی|ژاپنی|کره‌ای|عبری|"
                  r"چکی|دانمارکی|فنلاندی|نروژی|رومانیایی|کاتالان|باسکی|مجاری|ایسلندی|قزاقی|کردی|"
                  r"لتونیایی|لیتوانیایی|استونیایی|ولزی|مالایالام|نپالی|صربی|کرواتی|بلغاری|آلبانیایی|"
                  r"اسلواکی|اسلوونیایی|لوکزامبورگی|سواحیلی)"
                  r"""[ \t:：،«“„‘"'(\[（［—–-]*$""")
HINT_CODES = dict(zip(
    "انگلیسی فرانسوی آلمانی اسپانیایی پرتغالی ایتالیایی عربی روسی اوکراینی ترکی چینی هندی اردو هلندی "
    "لهستانی ویتنامی یونانی سوئدی اندونزیایی گرجی ژاپنی کره‌ای عبری "
    "چکی دانمارکی فنلاندی نروژی رومانیایی کاتالان باسکی مجاری ایسلندی قزاقی کردی "
    "لتونیایی لیتوانیایی استونیایی ولزی مالایالام نپالی صربی کرواتی بلغاری آلبانیایی "
    "اسلواکی اسلوونیایی لوکزامبورگی سواحیلی".split(),
    "en fr de es pt it ar ru uk tr zh hi ur nl pl vi el sv id ka ja ko he "
    "cs da fi no ro ca eu hu is kk ku lv lt et cy ml ne sr hr bg sq sk sl lb sw".split(), strict=True))
PREFERRED = {locale.split("-")[0]: locale for locale in (
    "en-US", "fr-FR", "de-DE", "es-ES", "pt-BR", "it-IT", "ru-RU", "uk-UA", "tr-TR", "zh-CN", "hi-IN",
    "ur-PK", "ar-JO", "nl-NL", "pl-PL", "vi-VN", "el-GR", "sv-SE", "id-ID", "ka-GE", "ja-JP", "ko-KR", "he-IL")}
COMMON_LATIN = {word: language for language, words in {
    "en": "hello goodbye thanks please welcome english the this that these those should could would",
    "fr": "bonjour bonsoir merci enchanté français bibliothèque déjà",
    "de": "danke tschüss grüß willkommen deutsch aufwiedersehen straße guten",
    "es": "hola gracias adiós español mañana",
    "it": "ciao grazie buongiorno arrivederci italiano",
    "pt": "obrigado obrigada português olá saudade",
    "tr": "merhaba teşekkür günaydın türkçe hoşça istanbul",
    "nl": "goedemorgen bedankt nederlands",
    "pl": "dziękuję cześć dzień dobry polski",
    "vi": "chào tiếng việt",
    "sv": "hej tack svenska",
    "id": "selamat terima kasih indonesia",
}.items() for word in words.split()}
SCRIPT_LANGUAGES = {
    "CYRILLIC": "ru", "CJK": "zh", "HIRAGANA": "ja", "KATAKANA": "ja", "HANGUL": "ko",
    "GREEK": "el", "DEVANAGARI": "hi", "GEORGIAN": "ka", "HEBREW": "he",
    "ARMENIAN": "hy", "THAI": "th", "TAMIL": "ta", "BENGALI": "bn", "MALAYALAM": "ml",
}
ARABIC_SCRIPT_BOUNDARY = frozenset("را رو و به بود است هست شد این آن شنیدم بخوان گفت خواند نوشت ثبت".split())
CASE_SENSITIVE_NOTATION = frozenset({"pH", "pKa", "pKb", "eGFR", "HbA1c", "SpO2", "VoIP", "IPv4", "IPv6"})
ENGLISH_LETTERS = dict(zip("abcdefghijklmnopqrstuvwxyz", (
    "ay", "bee", "cee", "dee", "ee", "eff", "gee", "aitch", "eye", "jay", "kay", "ell", "em",
    "en", "oh", "pee", "cue", "are", "ess", "tee", "you", "vee", "double you", "ex", "why", "zee",
), strict=True))
FOREIGN_RESPONSE_TIMEOUT = 60


@dataclass(frozen=True)
class SpeechSpan:
    text: str
    locale: str
    start: int
    end: int
    initialism_start: int | None = None


def tag_spans(text):
    return [match.span() for match in inline_tags(text, LANGUAGE_TAG)]


def language_of_word(word):
    names = {unicodedata.name(char, "").split(" ", 1)[0] for char in word if char.isalpha()}
    if names == {"ARABIC"} and re.search(r"[ٹڈڑںھہے]", word):
        return "ur"
    if not names or names == {"ARABIC"}:
        return "fa"
    if names == {"LATIN"}:
        return "latin"
    if names.intersection({"HIRAGANA", "KATAKANA"}):
        return "ja"
    if names == {"CYRILLIC"} and re.search(r"[әғқңұүһӘҒҚҢҰҮҺ]", word):
        return "kk"
    if names == {"CYRILLIC"} and re.search(r"[ђјљњћџЂЈЉЊЋЏ]", word):
        return "sr"
    if names == {"CYRILLIC"} and re.search(r"[ієїґІЄЇҐ]", word):
        return "uk"
    for script, code in SCRIPT_LANGUAGES.items():
        if script in names:
            return code
    return "fa"


def phrase_identifier(local, supported):
    if local.is_dir() and str(local) not in sys.path:
        sys.path.insert(0, str(local))
    fast = None
    compressed = local / "lid.176.ftz"
    if compressed.is_file():
        try:
            import fasttext
        except ImportError:
            pass
        else:
            fast = fasttext.load_model(str(compressed))
    slow = None
    try:
        from langid.langid import LanguageIdentifier, model
    except ImportError:
        pass
    else:
        slow = LanguageIdentifier.from_modelstring(model, norm_probs=True)
        candidates = sorted(supported.intersection(slow.nb_classes))
        if candidates:
            slow.set_languages(candidates)
        else:
            slow = None

    @lru_cache(maxsize=4096)
    def identify(text):
        if fast is not None:
            labels, probabilities = fast.predict([text])
            if labels[0]:
                label = labels[0][0].removeprefix("__label__")
                if label in supported and probabilities[0][0] >= .75:
                    return label
        if slow is not None:
            label, confidence = slow.classify(text)
            if confidence >= .90:
                return label
        return None

    return identify


class VoiceRouter:
    def __init__(self, manifest, default="en-US", *, spell_initialisms=False):
        self.manifest = manifest.resolve()
        self.voices = json.loads(self.manifest.read_text(encoding="utf-8"))
        if not isinstance(self.voices, dict) or not all(re.fullmatch(LOCALE, key) for key in self.voices):
            raise ValueError("foreign voice manifest must map locales to voice settings")
        if default not in self.voices:
            raise ValueError(f"foreign default voice is unavailable: {default}")
        self.default = default
        self.spell_initialisms = spell_initialisms
        languages = {locale.split("-")[0] for locale in self.voices}
        self.classifier = phrase_identifier(self.manifest.parent / "deps", languages)

    def asset_paths(self):
        for voice in self.voices.values():
            if voice["engine"] == "espeak":
                continue
            path = self.manifest.parent / voice["model"]
            if voice["engine"] == "piper":
                yield from (path, self.manifest.parent / voice["tokens"], path.parent / "lexicon.txt")
                yield from path.parent.glob("*.fst")
                if voice.get("data_dir"):
                    yield self.manifest.parent / voice["data_dir"]
            elif voice["engine"] == "supertonic":
                yield from path.glob("*")
                yield self.manifest.parent / voice["style"]

    def locale(self, language):
        if language == self.default.split("-")[0]:
            return self.default
        preferred = PREFERRED.get(language)
        if preferred in self.voices:
            return preferred
        for key in self.voices:
            if key.split("-")[0] == language:
                return key
        raise ValueError(f"no local voice for {language}; install a voice or specify a supported locale")

    def foreign_locale(self, value, code, left):
        hint = HINT.search(left[-70:])
        if hint:
            return self.locale(HINT_CODES[hint["name"]])
        if code != "latin":
            return self.locale(code)
        language = {COMMON_LATIN.get(word.lower()) for word in WORD.findall(value)} - {None}
        if len(language) == 1:
            return self.locale(next(iter(language)))
        if len(value) >= 16 and len(WORD.findall(value)) >= 3:
            label = self.classifier(value)
            if label:
                return self.locale(label)
        return self.default

    def latin_boundaries(self, text, start, end):
        if HINT.search(text[max(0, start-70):start]):
            return [(start, end)]
        cuts = [start]
        previous = None
        for word in WORD.finditer(text, start, end):
            language = COMMON_LATIN.get(word[0].lower())
            if language is None:
                continue
            if previous is not None and language != previous:
                cuts.append(word.start())
            previous = language
        cuts.append(end)
        return [(a, a + len(text[a:b].rstrip())) for a, b in zip(cuts, cuts[1:])]

    def plan(self, text):
        code = [(r.start, r.end) for r in code_regions(text)]
        explicit = inline_tags(text, LANGUAGE_TAG)
        masked = list(text)
        for match in explicit:
            masked[match.start():match.end()] = " " * len(match[0])
        digits = "".join(masked).translate(DIGITS)
        tokens = tuple(TOKEN.finditer(digits))
        urls = url_spans(tokens)
        # A Greek word can contain letters that also serve as mathematical symbols.
        # Hide prose runs from notation matching but retain isolated variables and formulas.
        notation_text = list(digits)
        for match in GREEK_PHRASE.finditer(digits):
            if (not any(a < match.end() and match.start() < b for a, b in urls)
                    and any(sum(char.isalpha() for char in word) >= 3 for word in match[0].split())):
                notation_text[match.start():match.end()] = " " * len(match[0])
        notation_text = "".join(notation_text)
        protected = (urls + [(t.start(), t.end()) for t in tokens if t.lastgroup not in {"url", "latin", "number"}]
                     + [r.span() for r in DELIMITED_MATH.finditer(text)]
                     + code)
        notation = notation_tokens(notation_text, tokens, str)
        initials = []
        if self.spell_initialisms:
            # Only override lexical expansions. Formulas, codes, units and explicit
            # locale tags keep their original boundaries.
            reserved = protected + [(a, b) for a, b, _, kind in notation if kind != "specialty"]
            for token in tokens:
                if token.lastgroup != "latin" or not re.fullmatch(r"(?:[A-Z]{2,}|[A-Z](?:\.[A-Z])+)", token[0]):
                    continue
                start, stop = token.span()
                if any(a < stop and start < b for a, b in reserved):
                    continue
                locale = self.default if self.default in {"en-US", "en-GB"} else "en-US"
                if locale not in self.voices:
                    raise ValueError("English voice required for spelling initialisms")
                # Keep the written token boundary separate from the letter boundaries.
                for letter in re.finditer(r"[A-Z]\.?", token[0]):
                    initials.append(SpeechSpan(letter[0][0], locale, start + letter.start(),
                                               start + letter.end(), initialism_start=start))
                protected.append((start, stop))
        protected.extend((a, b) for a, b, _, _ in notation)
        tag_bounds = [m.span() for m in explicit]
        if inline_tags("".join(masked), TAG_START):
            raise ValueError("invalid inline locale; use [[locale:text]]")
        selected = initials
        for match in explicit:
            locale = match["locale"]
            if locale not in self.voices and locale not in {"fa", "fa-IR"}:
                locale = self.locale(locale) if "-" not in locale else locale
                if locale not in self.voices:
                    raise ValueError(f"foreign voice is unavailable: {locale}")
            value = match["text"].strip()
            if not any(char.isalnum() for char in value):
                raise ValueError("an inline locale needs readable text")
            selected.append(SpeechSpan(value, "fa" if locale in {"fa", "fa-IR"} else locale, *match.span()))

        def visible_matches():
            hinted_script, last_end = None, 0
            for match in WORD.finditer(text):
                a, b = match.span()
                if any(x < b and a < y for x, y in protected + tag_bounds):
                    hinted_script = None
                    continue
                code = language_of_word(match[0])
                if code in {"fa", "ur"}:
                    hint = HINT.search(text[max(0, a-70):a])
                    if hint and HINT_CODES[hint["name"]] in {"ar", "ur"}:
                        hinted_script = HINT_CODES[hint["name"]]
                    elif text[last_end:a].strip(" \t") or match[0] in ARABIC_SCRIPT_BOUNDARY:
                        hinted_script = None
                    if hinted_script:
                        code = hinted_script
                else:
                    hinted_script = None
                last_end = b
                value = match[0]
                acronym = 1 < len(value) <= 4 and value.isupper() and not value.endswith(".")
                if code == "fa" or (code == "latin" and (acronym or value in CASE_SENSITIVE_NOTATION)):
                    continue
                yield a, b, code

        groups = []
        for start, end, code in visible_matches():
            if groups:
                first, previous_end, previous = groups[-1]
                gap = text[previous_end:start]
                family = {code, previous}
                compatible = (code == previous or family == {"zh", "ja"}
                              or ("ru" in family and family <= {"ru", "uk", "kk", "sr"}))
                numeric_gap = gap.translate(DIGITS).translate(ENGLISH_NUMERIC_MARKS)
                numeric_bridge = (code == previous == "latin" and NUMERIC_BRIDGE.fullmatch(numeric_gap)
                                  and not any(a < start and previous_end < b for a, b in protected))
                comma_bridge = code == previous == "latin" and bool(re.fullmatch(r"[,،][ \t]+", gap))
                if compatible and (not gap.strip(" \t") or numeric_bridge or comma_bridge):
                    direction = code if previous in {"ru", "zh"} else previous
                    groups[-1] = (first, end, direction)
                    continue
            groups.append((start, end, code))
        for start, end, code in groups:
            if code == "latin" and len(groups) == 1 and not explicit:
                if (NUMERIC_PREFIX.fullmatch(digits[:start].translate(ENGLISH_NUMERIC_MARKS))
                        and not any(a < start for a, _ in protected)):
                    start = 0
                suffix = NUMERIC_SUFFIX.match(digits.translate(ENGLISH_NUMERIC_MARKS), end)
                if suffix and not any(a < suffix.end() and end < b for a, b in protected):
                    end = suffix.end()
            boundaries = self.latin_boundaries(text, start, end) if code == "latin" else [(start, end)]
            for a, b in boundaries:
                value = text[a:b]
                locale = self.foreign_locale(value, code, text[:a])
                selected.append(SpeechSpan(value, locale, a, b))
        if not selected:
            return [SpeechSpan(text, "fa", 0, len(text))]
        spans, cursor = [], 0
        for span in sorted(selected, key=lambda span: span.start):
            bridge = text[cursor:span.start]
            if bridge.strip():
                spans.append(SpeechSpan(bridge, "fa", cursor, span.start))
            spans.append(span)
            cursor = span.end
        if text[cursor:].strip():
            spans.append(SpeechSpan(text[cursor:], "fa", cursor, len(text)))
        return spans


def spoken_letter(locale, text):
    if not locale.startswith("en-"):
        return text
    text = text.translate(DIGITS).translate(ENGLISH_NUMERIC_MARKS)
    letter = re.fullmatch(r"([a-zA-Z])([.,:;?!…]*)", text)
    if not letter:
        return text
    value = letter[1].lower()
    name = "zed" if value == "z" and locale == "en-GB" else ENGLISH_LETTERS[value]
    return name + letter[2]


FOREIGN_CACHE_ENTRY_LIMIT = 96
DEFAULT_FOREIGN_CACHE_BYTES = 16 * 1024 * 1024


class ForeignSpeech:
    def __init__(self, manifest, python, *, cache_bytes=DEFAULT_FOREIGN_CACHE_BYTES, cache_directory=None):
        if cache_bytes < 0:
            raise ValueError("foreign audio cache budget cannot be negative")
        command = [str(python), str(Path(__file__).with_name("foreign_voice_worker.py")), str(manifest)]
        self.worker = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        self.reader = ThreadPoolExecutor(max_workers=1)
        self._cache_budget = cache_bytes
        self._cache_directory = cache_directory
        self._segments = OrderedDict()
        self._retained_bytes = 0
        self._spill = None
        self._next_file = 0

    def __enter__(self):
        return self

    def close(self):
        try:
            try:
                self.worker.stdin.close()
            except BrokenPipeError:
                pass
            try:
                self.worker.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait()
            self.reader.shutdown(wait=True)
            self.worker.stdout.close()
        finally:
            self._segments.clear()
            self._retained_bytes = 0
            if self._spill is not None:
                self._spill.cleanup()

    def __exit__(self, *exc):
        self.close()

    def render(self, locale, text, speed):
        key = (locale, text, speed)
        if key in self._segments:
            cached = self._segments[key]
            self._segments.move_to_end(key)
            return np.load(cached, allow_pickle=False) if isinstance(cached, Path) else cached

        signal = self._render(locale, text, speed)
        if len(self._segments) == FOREIGN_CACHE_ENTRY_LIMIT:
            _, discarded = self._segments.popitem(last=False)
            if isinstance(discarded, Path):
                discarded.unlink()
            else:
                self._retained_bytes -= discarded.nbytes
        if self._retained_bytes + signal.nbytes <= self._cache_budget:
            self._segments[key] = signal
            self._retained_bytes += signal.nbytes
        else:
            # Retain the original waveform on disk without changing the logical LRU.
            if self._spill is None:
                self._spill = TemporaryDirectory(prefix=".foreign-segments-", dir=self._cache_directory)
            path = Path(self._spill.name) / f"{self._next_file}.npy"
            self._next_file += 1
            np.save(path, signal, allow_pickle=False)
            self._segments[key] = path
        return signal

    def _render(self, locale, text, speed):
        text = spoken_letter(locale, text)
        try:
            self.worker.stdin.write(json.dumps({"locale": locale, "text": text, "speed": speed}) + "\n")
            self.worker.stdin.flush()
            pending = self.reader.submit(self.worker.stdout.readline)
            line = pending.result(timeout=FOREIGN_RESPONSE_TIMEOUT)
        except FutureTimeout as error:
            self.worker.kill()
            self.worker.wait()
            raise ValueError("local foreign voice engine timed out") from error
        except OSError as error:
            raise ValueError("could not communicate with the local foreign voice engine") from error
        if not line:
            raise ValueError("local foreign voice engine exited without an audio response")
        response = json.loads(line)
        if "error" in response:
            raise ValueError(response["error"])
        audio = np.frombuffer(base64.b64decode(response["audio"]), dtype="<f4")
        rate = response["rate"]
        if rate != 24000:
            factor = gcd(rate, 24000)
            audio = resample_poly(audio, 24000 // factor, rate // factor)
        validate_audio(audio, locale)
        return audio
