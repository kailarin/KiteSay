"""Load and match the Persian specialty pronunciation lexicon."""

import csv
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

LEXICON_DIR = Path(__file__).resolve().parents[2] / "lexicons" / "fa"
FIELDS = ("specialty", "written", "spoken", "cues", "ipa")
LATIN_WORD = r"[A-Za-z0-9À-ÖØ-öø-ÿĀ-ſ]+"
LATIN = re.compile(LATIN_WORD)
ATOMS = re.compile(rf"{LATIN_WORD}|[\u0621-\u063a\u0641-\u065f\u066e-\u06d3]+|[^\s\u200c]")
VOWELS = re.compile(r"[\u064b-\u0652\u0670]")
ARABIC_VARIANTS = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ۀ": "ه", "ٔ": None, "ـ": None,
                                "–": "-", "‑": "-", "−": "-"})
CLAUSE_END = frozenset(".!؟?؛;")
CONTEXT_RADIUS = 14
CONTEXT_INTRODUCERS = frozenset("در بخش حوزه زمینه درس برای از با".split())
BARE_ALIAS_FOLLOWERS = frozenset("را رو و یا که به در با برای از تا بود است شد هست آمده آمد رسید رفت می‌رسد"
                                 .split())


@dataclass(frozen=True)
class Term:
    domain: str
    specialty: str
    written: str
    spoken: str
    cues: tuple[str, ...]
    ipa: str = ""
    alias: bool = False

    @property
    def acronym(self):
        return self.written.isascii() and self.written.isupper() and any(c.isalpha() for c in self.written)


def atom_key(word):
    if LATIN.fullmatch(word):
        word = "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))
    return VOWELS.sub("", word.translate(ARABIC_VARIANTS)).casefold()


def phrase_key(phrase):
    return tuple(key for key, _, _ in text_atoms(unicodedata.normalize("NFC", phrase)))


def text_atoms(text):
    for match in ATOMS.finditer(text):
        key = atom_key(match[0])
        a, b = match.span()
        if key == "-" and a and b < len(text):
            neighbors = text[a - 1] + text[b]
            if LATIN.fullmatch(neighbors) and neighbors.isalpha():
                continue
        if key:
            yield key, a, b


def context_atoms(text, excluded):
    """Count each protected span as one word without using its contents as cues."""
    bounds = []
    for start, end in sorted(excluded):
        if bounds and start <= bounds[-1][1]:
            bounds[-1] = (bounds[-1][0], max(end, bounds[-1][1]))
        else:
            bounds.append((start, end))
    atoms = iter(text_atoms(text))
    atom = next(atoms, None)
    for start, end in bounds:
        while atom is not None and atom[2] <= start:
            yield atom
            atom = next(atoms, None)
        yield "", start, end
        while atom is not None and atom[1] < end:
            atom = next(atoms, None)
    if atom is not None:
        yield atom
    yield from atoms


@lru_cache(maxsize=1)
def terms():
    entries = []
    for path in sorted(LEXICON_DIR.glob("[0-9]*.tsv")):
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE, restval="")
            if tuple(reader.fieldnames or ()) != FIELDS:
                raise ValueError(f"{path}: expected {' '.join(FIELDS)}")
            for row in reader:
                if None in row or not all(row.get(key) for key in FIELDS[:3]):
                    raise ValueError(f"{path}:{reader.line_num}: incomplete term")
                spoken = unicodedata.normalize("NFC", row["spoken"])
                if re.search(r"[A-Za-z0-9]", spoken):
                    raise ValueError(f"{path}:{reader.line_num}: spoken form contains unsounded characters")
                entries.append(Term(path.stem, row["specialty"], row["written"], spoken,
                                    tuple(filter(None, row["cues"].split("|"))), row["ipa"]))
    return tuple(entries)


@lru_cache(maxsize=1)
def term_index():
    phrases = defaultdict(list)
    aliases = defaultdict(list)
    for term in terms():
        key = phrase_key(term.written)
        phrases[key].append(term)
        if LATIN.match(term.written) and (term.ipa or VOWELS.search(term.spoken)):
            alias = phrase_key(term.spoken)
            bare = len(alias) == 1 and term.ipa and not term.cues and len(alias[0]) >= 4
            if (len(alias) > 1 or bare) and alias != key:
                aliases[alias].append(replace(term, written=VOWELS.sub("", term.spoken), cues=(), alias=True))
    for alias, readings in aliases.items():
        phrases.setdefault(alias, readings)
    by_first = defaultdict(list)
    for key, alternatives in phrases.items():
        by_first[key[0]].append((key, alternatives))
    return {start: sorted(matches, key=lambda row: len(row[0]), reverse=True)
            for start, matches in by_first.items()}


@lru_cache(maxsize=1)
def pronunciations():
    return {term.spoken: term.ipa for term in terms() if term.ipa}


@lru_cache(maxsize=None)
def cue_keys(cues):
    return tuple(phrase_key(cue) for cue in cues)


def _context(keys, start, end):
    left = []
    for i in range(start - 1, max(-1, start - CONTEXT_RADIUS - 1), -1):
        if keys[i] in CLAUSE_END:
            break
        left.append(keys[i])
    right = []
    for i in range(end, min(len(keys), end + CONTEXT_RADIUS)):
        if keys[i] in CLAUSE_END:
            break
        right.append(keys[i])
    return tuple(reversed(left)), tuple(right)


def compatible_vowels(raw, spoken):
    def letters(text):
        return re.findall(r"[^\s\u200c\u064b-\u0652\u0670][\u064b-\u0652\u0670]*",
                          unicodedata.normalize("NFC", text).translate(ARABIC_VARIANTS))

    source, reference = letters(raw), letters(spoken)
    return len(source) == len(reference) and all(
        a[0] == b[0] and set(a[1:]) <= set(b[1:]) for a, b in zip(source, reference, strict=True)
    )


def _choose(alternatives, raw, nearby):
    scored = []
    for term in alternatives:
        if term.acronym and "".join(raw.translate(ARABIC_VARIANTS).split()) != "".join(term.written.split()):
            continue
        if (not term.written.isascii() and VOWELS.search(raw)
                and not (term.ipa and term.alias and compatible_vowels(raw, term.spoken))):
            continue
        if term.alias and len(phrase_key(term.written)) == 1 and nearby[1]:
            following = nearby[1][0]
            if following.isalnum() and following not in BARE_ALIAS_FOLLOWERS:
                continue
        cue_offsets = ()
        if term.cues:
            evidence = []
            for cue in cue_keys(term.cues):
                for context, preceding in zip(nearby, (True, False)):
                    for i in range(len(context) - len(cue) + 1):
                        if context[i:i + len(cue)] == cue:
                            distance = len(context) - i - len(cue) if preceding else i
                            evidence.append(((len(cue), -distance), preceding, distance))
            if not evidence:
                continue
            score = max(item[0] for item in evidence)
            cue_offsets = tuple((side, distance + size) for (size, rank), side, distance in evidence
                                if (size, rank) == score)
        else:
            score = (0, 0)
        scored.append((score, term.spoken, cue_offsets))
    if not scored:
        return None
    best = max(score for score, _, _ in scored)
    winners = {spoken for score, spoken, _ in scored if score == best}
    offsets = [offset for score, _, offsets in scored if score == best for offset in offsets]
    left = max((n for side, n in offsets if side), default=0)
    right = max((n for side, n in offsets if not side), default=0)
    return (next(iter(winners)) if len(winners) == 1 else None), left, right


def specialty_spans(text, excluded, *, context_bounds=None):
    index = term_index()
    tokens = list(context_atoms(text, excluded))
    keys = tuple(token[0] for token in tokens)
    cursor = 0
    for i, (first, start, _) in enumerate(tokens):
        if start < cursor:
            continue
        for phrase, alternatives in index.get(first, ()):
            stop = i + len(phrase)
            if keys[i:stop] != phrase:
                continue
            end = tokens[stop - 1][2]
            raw = text[start:end]
            if "\n" in raw:
                continue
            reading = _choose(alternatives, raw, _context(keys, i, stop))
            if reading is None:
                continue
            spoken, left, right = reading
            if context_bounds is not None and (left or right):
                first_context = i - left
                while first_context and keys[first_context - 1] in CONTEXT_INTRODUCERS:
                    first_context -= 1
                context_bounds.append((tokens[first_context][1], tokens[stop + right - 1][2]))
            if spoken is None:
                continue
            cursor = end
            yield start, end, spoken
            break
