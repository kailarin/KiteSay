"""Read mathematical notation in source order, preserving grouping and bounds."""

import re
from dataclasses import dataclass

from physical_units import UNIT_PATTERN, unit_words

OPERATORS = {
    "+": "به علاوه", "-": "منهای", "−": "منهای", "×": "ضرب در", "*": "ضرب در", "·": "ضرب در", "⋅": "ضرب در",
    "÷": "تقسیم بر", "/": "تقسیم بر", "=": "مساوی", "≡": "هم‌نهشت با", "≠": "مساوی نیست با",
    "<": "کوچک‌تر از", ">": "بزرگ‌تر از", "≤": "کوچک‌تر یا مساوی", "≥": "بزرگ‌تر یا مساوی",
    "≈": "تقریباً مساوی", "≃": "تقریباً مساوی", "∝": "متناسب با", "^": "به توان", "_": "با زیرنویس",
    "∈": "عضوِ", "∉": "عضو نیست در", "⊂": "زیرمجموعهٔ", "⊆": "زیرمجموعه یا مساوی",
    "∩": "اشتراک", "∪": "اجتماع", "∖": "تفاضل مجموعه‌ای با", "±": "با علامت مثبت یا منفی",
    "∓": "با علامت منفی یا مثبت", "→": "به سمت", "⇒": "نتیجه می‌دهد", "⇔": "اگر و تنها اگر",
    "∧": "و منطقی", "∨": "یا منطقی", "⌊": "کفِ", "⌈": "سقفِ", "⌋": "پایان کف", "⌉": "پایان سقف",
    "∞": "بی‌نهایت", "∅": "مجموعهٔ تهی", "∂": "مشتق جزئی", "∀": "به‌ازای هر", "∃": "وجود دارد",
    "¬": "نقیض", "∇": "نابلا", "∥": "موازی با", "⊥": "عمود بر", "∠": "زاویهٔ", "‰": "در هزار",
    ",": "،", "،": "،", ";": "؛", ":": "دونقطه", "…": "و غیره", "′": "پریم", "″": "دو پریم",
    "ℕ": "اعداد طبیعی", "ℤ": "اعداد صحیح", "ℚ": "اعداد گویا", "ℝ": "اعداد حقیقی",
    "ℂ": "اعداد مختلط", "ℏ": "اِچ بار", "⫽": "به شرطِ",
}
FUNCTIONS = {
    "sin": "سینوس", "cos": "کسینوس", "tan": "تانژانت", "cot": "کتانژانت", "sec": "سکانت",
    "arcsin": "آرک سینوس", "arccos": "آرک کسینوس", "arctan": "آرک تانژانت",
    "sinh": "سینوس هذلولوی", "cosh": "کسینوس هذلولوی", "tanh": "تانژانت هذلولوی",
    "log": "لگاریتم", "ln": "لگاریتم طبیعی", "exp": "تابع نمایی", "lim": "حد",
    "det": "دترمینان", "min": "کمینه", "max": "بیشینه", "gcd": "بزرگ‌ترین مقسوم‌علیه مشترک",
    "lcm": "کوچک‌ترین مضرب مشترک", "mod": "به پیمانه", "Pr": "احتمال", "deg": "درجه",
    "arg": "آرگومان", "grad": "گرادیان", "rank": "رتبه", "tr": "اثر ماتریس",
}
GREEK = dict(zip(
    "αβγδεζηθικλμνξοπρστυφχψω",
    ("آلفا بتا گاما دلتا اپسیلون زتا اتا تتا یوتا کاپا لامبدا مو نو کسی اومیکرون پی "
     "رو سیگما تاو اوپسیلون فی خی پسی امگا").split(), strict=True))
GREEK.update({letter.upper(): name for letter, name in list(GREEK.items())})
GREEK.update({"ϕ": "فی", "ϑ": "تتا", "ς": "سیگما"})

TEX_COMMANDS = {
    "int": "∫", "iint": "∬", "iiint": "∭", "oint": "∮", "sum": "∑", "prod": "∏", "sqrt": "√",
    "times": "×", "cdot": "·", "div": "÷", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥",
    "neq": "≠", "ne": "≠", "approx": "≈", "equiv": "≡", "propto": "∝", "pm": "±", "mp": "∓",
    "infty": "∞", "in": "∈", "notin": "∉", "emptyset": "∅", "subset": "⊂", "subseteq": "⊆",
    "cup": "∪", "cap": "∩", "setminus": "∖", "to": "→", "rightarrow": "→", "Rightarrow": "⇒",
    "iff": "⇔", "Leftrightarrow": "⇔", "land": "∧", "lor": "∨", "neg": "¬", "partial": "∂",
    "forall": "∀", "exists": "∃", "nabla": "∇", "pi": "π", "ldots": "…",
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "Delta": "Δ", "epsilon": "ε",
    "theta": "θ", "lambda": "λ", "mu": "μ", "sigma": "σ", "phi": "φ", "omega": "ω",
    "left": "", "right": "", "quad": " ", "qquad": " ", ",": " ", ";": " ", "!": "",
    "{": "{", "}": "}", "|": "|", "%": "%",
    "dfrac": "frac", "tfrac": "frac", "lvert": "|", "rvert": "|", "dbinom": "binom",
    "lfloor": "⌊", "rfloor": "⌋", "lceil": "⌈", "rceil": "⌉",
}
LARGE_OPERATORS = {
    "∫": "انتگرال", "∬": "انتگرال دوگانه", "∭": "انتگرال سه‌گانه", "∮": "انتگرال بسته",
    "∑": "مجموع", "∏": "حاصل ضرب",
}
SYMBOL_NAMES = {
    **LARGE_OPERATORS, "+": "جمع", "-": "منها", "−": "منها", "×": "ضرب", "*": "ضرب",
    "/": "تقسیم", "÷": "تقسیم", "=": "مساوی", "≠": "نامساوی", "√": "جذر", "∛": "ریشهٔ سوم",
    "∜": "ریشهٔ چهارم", "∞": "بی‌نهایت", "∅": "مجموعهٔ تهی", "∂": "مشتق جزئی", "∇": "نابلا",
    "∈": "عضویت", "∉": "عدم عضویت", "∪": "اجتماع", "∩": "اشتراک", "≤": "کوچک‌تر یا مساوی",
    "≥": "بزرگ‌تر یا مساوی", "<": "کوچک‌تر", ">": "بزرگ‌تر", "→": "پیکان", "±": "مثبت یا منفی",
}
OPENERS = {"(": (")", "پرانتز"), "[": ("]", "کروشه"), "{": ("}", "آکولاد")}
SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋", "0123456789+-")
DIGIT = r"[0-9]"
NUMBER = (rf"(?:(?:{DIGIT}{{1,3}}(?:[,٬]{DIGIT}{{3}})+|{DIGIT}+)(?:[.٫]{DIGIT}+)?"
          rf"|[.٫]{DIGIT}+)(?:[eE][+−-]?{DIGIT}+)?")
DIFFERENTIAL = r"(?<![A-Za-z])[d∂](?:[²³]|\^[2-9])?\s*[A-Za-zα-ω]?\s*/\s*[d∂]\s*[A-Za-zα-ω](?:[²³]|\^[2-9])?"
# Single spaces may belong to a formula. Newlines and Persian prose delimit spans.
CANDIDATE = re.compile(r"[A-Za-z0-9Α-Ωα-ωϕϑςµ⁰-⁹₀-₉¹²³⁺⁻₊₋∑∏∫∮∬∭√∛∜∇∂∞∅∈∉⊂⊆∪∩∖∀∃¬∧∨∥⊥∠±∓≈≃≡≠≤≥∝→⇒⇔⌊⌋⌈⌉ℕℤℚℝℂℏ+−*/×÷·⋅=<>|_^&%٪‰°′″.,،٬٫:;!(){}\[\]$\\~\ue000-\uf8ff -]+")
LEXER = (rf"(?P<derivative>{DIFFERENTIAL})|(?P<number>{NUMBER})|(?P<word>[A-Za-z]+)|(?P<super>[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)"
         r"|(?P<sub>[₀-₉₊₋]+)|(?P<symbol>[^\s])")
MATH_LEXER = re.compile(LEXER)
MEASUREMENT_LEXER = re.compile(
    rf"(?P<measurement>{NUMBER}(?:\s+|(?=°))(?:{UNIT_PATTERN})(?![\w/²³^·⋅]))|{LEXER}"
)
TEX = re.compile(r"\\([A-Za-z]+|[,;!{}|%])")
DELIMITED_MATH = re.compile(
    r"\$\$[^$]+\$\$|(?<!\$)\$[^$\n\u0621-\u063a\u0641-\u065f\u066e-\u06d3]+\$(?![\d$])"
    r"|\\\([^\n]*?\\\)|\\\[[\s\S]*?\\\]"
)
MATH_HINT = re.compile(r"حاصل|محاسب|حساب\s+کن|معادله|فرمول|رابطه|تفریق|جمع|تفاضل|عبارت|ریاضی|الگوریتم|تابع|ماشین[ ‌-]?حساب|تمرین|تخته|نمایشگر")
SYMBOL_HINT = re.compile(r"(?:علامت|نماد|عملگر)[ِٔ]?\s*$")
RANGE_HINT = re.compile(r"(?:از|(?:صفحه|بازه|سطر|فصل|سال|شماره|ردیف)(?:[ٔ‌]|‌?های)?|صفحات)\s*$")
SIGNAL = re.compile(r"[+−×÷*=<>≤≥≠≈≃≡∝^√∛∜∫∬∭∮∑∏∈∉⊂⊆∪∩∖∂∇∞∅∀∃¬∧∨∥⊥∠±∓→⇒⇔⌊⌋⌈⌉⁰-⁹¹²³₀-₉]|[Α-Ωα-ωϕϑς]")
BINARY = frozenset("+-−×*·÷/=≡≠<>≤≥≈≃∝^_∈∉⊂⊆∩∪∖±∓→⇒⇔∧∨∥⊥")
PREFIX = frozenset("√∛∜∂∀∃¬∇∠")
SECONDARY = frozenset("!%٪‰")
ENVIRONMENT = re.compile(r"\\begin\{(pmatrix|bmatrix|vmatrix|matrix|cases|dcases)\}(.*?)\\end\{\1\}", re.S)
CASE_CONDITION = re.compile(r"^\\text\{\s*(?:if|when)\s*\}\s*", re.I)
CASE_DEFAULT = re.compile(r"\\text\{\s*(?:otherwise|else)\s*\}", re.I)


@dataclass(frozen=True)
class NotationSpan:
    start: int
    end: int
    spoken: str


def math_spans(text, excluded, numeric, letter, resolved=None):
    """Locate symbolic expressions while leaving dates, links and measurements intact."""
    delimited = []
    for match in DELIMITED_MATH.finditer(text):
        if any(lo <= match.start() < hi for lo, hi in excluded):
            continue
        opening = 2 if match[0].startswith(("$$", "\\(", "\\[")) else 1
        replacement = read_expression(match[0][opening:-opening], numeric, letter, units=True)
        if replacement:
            delimited.append(match.span())
            yield NotationSpan(match.start(), match.end(), replacement)
    for match in CANDIDATE.finditer(text):
        raw = match[0]
        body = raw.lstrip(" ،:;").rstrip(" .,،:;")
        if body.endswith("!") and not re.search(r"[\d)\]}]!?$", body):
            body = body.rstrip("!")
        if not body:
            continue
        start = match.start() + raw.index(body)
        end = start + len(body)
        context = text[max(0, start - 60):start]
        if any(lo <= start and end <= hi for lo, hi in excluded) or any(lo < end and start < hi for lo, hi in delimited):
            continue
        if body in SYMBOL_NAMES and (body == text.strip() or SYMBOL_HINT.search(context)):
            yield NotationSpan(start, end, SYMBOL_NAMES[body])
            continue
        if not any(c.isalnum() or c in "∞∅" or (resolved and c in resolved) for c in body):
            continue
        symbolic = SIGNAL.search(body) or (
            body.startswith(("$", "\\")) or "∫" in body or "∑" in body or "∏" in body or
            body.count("|") >= 2 or re.search(r"\d!|&&|\|\||\d\s*%\s*\d|[ℕℤℚℝℂℏ]", body)
            or re.search(DIFFERENTIAL, body)
            or re.search(r"\b(?:sin|cos|tan|log|ln|det|lim|mod|P|Pr)\s*[(_{]", body))
        minus = (MATH_HINT.search(context) or re.search(r"\s-\s", body)) and not RANGE_HINT.search(context)
        if not symbolic and not ("-" in body and minus):
            continue
        if body.startswith(("-", "+", "−")) and re.fullmatch(rf"[+−-]{NUMBER}", body):
            continue
        # Leave an isolated scientific measurement, an ASCII shortcut and a plain range to the existing reader.
        if re.fullmatch(r"(?i)(?:ctrl|alt|shift|super|win)(?:\+[a-z0-9]+)+", body):
            continue
        replacement = read_expression(body, numeric, letter, units=True, resolved=resolved)
        if replacement:
            yield NotationSpan(start, end, replacement)


def mixed_quantity_spans(text, quantities, excluded, numeric, letter):
    """Let the expression reader compose amounts that already have a reading."""
    if not quantities or not (SIGNAL.search(text) or "-" in text):
        return
    pieces, positions, spoken = [], {}, {}
    cursor = 0
    markers = (chr(i) for i in range(0xE000, 0xF900) if chr(i) not in text)
    # Padding keeps the positions of tokens around a quantity unchanged.
    for (start, end, reading), marker in zip(sorted(quantities), markers):
        pieces.extend((text[cursor:start], marker + " " * (end - start - 1)))
        positions[marker] = (start, end)
        spoken[marker] = reading
        cursor = end
    pieces.append(text[cursor:])
    masked = "".join(pieces)
    for span in math_spans(masked, excluded, numeric, letter, resolved=spoken):
        covered = [positions[mark] for mark in masked[span.start:span.end] if mark in positions]
        if not covered:
            continue
        end = max(span.end, covered[-1][1])
        if not any(a < end and span.start < b for a, b in excluded):
            yield NotationSpan(span.start, end, span.spoken)


def read_expression(expression, numeric, letter, units=False, resolved=None):
    expression = expression.strip("$ ")
    environment = ENVIRONMENT.search(expression)
    if environment:
        rows = [line.strip() for line in environment[2].split(r"\\") if line.strip()]
        if not rows:
            return None
        spoken = []
        cases = environment[1] in {"cases", "dcases"}
        for line in rows:
            if cases:
                value, _, condition = line.partition("&")
                value = read_expression(value.strip(), numeric, letter, units, resolved)
                condition = CASE_CONDITION.sub("", condition.strip())
                if not value:
                    return None
                if CASE_DEFAULT.fullmatch(condition):
                    spoken.append(f"{value} در غیر این صورت")
                elif condition:
                    criterion = read_expression(condition, numeric, letter, units, resolved)
                    if not criterion:
                        return None
                    spoken.append(f"{value} اگر {criterion}")
                else:
                    spoken.append(value)
            else:
                values = [read_expression(cell.strip(), numeric, letter, units, resolved)
                          for cell in line.split("&")]
                if not all(values):
                    return None
                spoken.append("ردیف " + "، ".join(values))
        label = "حالت‌ها" if cases else "ماتریس"
        reading = f"{label} " + "؛ ".join(spoken) + f" پایان {label}"
        if environment.span() == (0, len(expression)):
            return reading
        marker = next((chr(i) for i in range(0xE000, 0xF900)
                       if chr(i) not in expression and (not resolved or chr(i) not in resolved)), None)
        if marker is None:
            return None
        masked = expression[:environment.start()] + marker + expression[environment.end():]
        return read_expression(masked, numeric, letter, units, {**(resolved or {}), marker: reading})
    if "\\" in expression:
        expression = re.sub(r"\\mathbb\{([NZQRC])\}", lambda match: dict(zip("NZQRC", "ℕℤℚℝℂ"))[match[1]], expression)
        expression = re.sub(r"\\(?:mathrm|mathit|text)\{([A-Za-z]+)\}", r"\1", expression)
        expression = TEX.sub(lambda part: TEX_COMMANDS.get(part[1], part[1]), expression)
    expression = expression.strip("$ ").replace("$$", "")
    if expression in SYMBOL_NAMES:
        return SYMBOL_NAMES[expression]
    expression = re.sub(r"\s*<=\s*", "≤", expression)
    expression = re.sub(r"\s*>=\s*", "≥", expression)
    expression = re.sub(r"\s*!=\s*", "≠", expression)
    expression = re.sub(r"\s*=>\s*", "⇒", expression)
    expression = re.sub(r"\s*->\s*", "→", expression)
    expression = expression.replace("==", "=").replace("&&", "∧").replace("||", "∨")
    expression = re.sub(r"(?<=\d)\s*%\s*(?=\d)", " mod ", expression)
    expression = re.sub(r"\b(?:P|Pr)\(([^()|]+)\|([^()|]+)\)", r"Pr(\1 ⫽ \2)", expression)
    lexer = MEASUREMENT_LEXER if units else MATH_LEXER
    tokens = []
    for token in lexer.finditer(expression):
        kind, value = token.lastgroup, token[0]
        if resolved and value in resolved:
            kind, value = "measurement", resolved[value]
        elif kind == "measurement":
            quantity = re.match(NUMBER, value)[0]
            value = numeric(quantity) + " " + unit_words(value[len(quantity):].strip(), numeric)
        elif kind == "derivative":
            top, bottom = map(str.strip, value.split("/"))
            order = re.search(r"[²³]|\^[2-9]", top)
            name = top[-1] if top[-1].isalpha() and len(top) > 1 else ""
            variable = next(char for char in bottom[1:] if char.isalpha())
            value = "مشتق جزئی" if top.startswith("∂") else "مشتق"
            if order:
                value += " مرتبهٔ " + numeric(order[0].lstrip("^").translate(SUPERSCRIPTS))
            if name:
                value += " " + (GREEK.get(name) or letter(name))
            value += " نسبت به " + (GREEK.get(variable) or letter(variable))
        tokens.append((kind, value))
    if len(tokens) > 180:
        return None
    reader = Reader(tokens, numeric, letter)
    return reader.sequence()


class Reader:
    def __init__(self, tokens, numeric, letter):
        self.tokens = tokens
        self.numeric = numeric
        self.letter = letter
        self.index = 0

    def peek(self):
        return self.tokens[self.index][1] if self.index < len(self.tokens) else ""

    def take(self):
        token = self.tokens[self.index]
        self.index += 1
        return token

    def group(self, opening, *, audible=True):
        end, label = OPENERS[opening]
        inside = self.sequence(end)
        if not inside:
            return None
        if audible and opening == "{" and "،" in inside:
            return f"مجموعهٔ {inside} پایان مجموعه"
        return f"{label} باز {inside} {label} بسته" if audible else inside

    def operand(self):
        if not self.peek():
            return None
        kind, value = self.take()
        if value in OPENERS:
            return self.group(value, audible=False)
        if value in {"−", "-", "+"}:
            following = self.operand()
            return f"{'مثبت' if value == '+' else 'منفی'} {following}" if following else None
        if kind == "number":
            return self.numeric(value)
        if kind in ("measurement", "derivative"):
            return value
        if value in GREEK:
            return GREEK[value]
        if kind == "word":
            return self.word(value)
        if value in {"∞", "∅"}:
            return OPERATORS[value]
        return None

    def word(self, word):
        if word in FUNCTIONS:
            return FUNCTIONS[word]
        if word in ("frac", "binom"):
            top, bottom = self.operand(), self.operand()
            if not (top and bottom):
                return None
            return f"کسر با صورت {top} و مخرج {bottom}" if word == "frac" else f"ترکیب {top} انتخاب {bottom}"
        if word in ("vec", "hat", "overline", "underline"):
            value = self.operand()
            label = {"vec": "بردار", "hat": "کلاه روی", "overline": "خط روی", "underline": "خط زیر"}
            return f"{label[word]} {value}" if value else None
        if word == "d":
            return "دی"
        if len(word) == 2 and word[0] == "d" and word[1] in "xyztruv":
            return "دی " + self.letter(word[1])
        return self.letter(word)

    def bounds(self, *, limit=False):
        lower, upper = None, None
        while self.peek() and (self.peek() in ("_", "^") or self.tokens[self.index][0] in ("sub", "super")):
            kind, mark = self.take()
            if kind in ("sub", "super"):
                lower_bound = kind == "sub"
                value = self.numeric(mark.translate(SUBSCRIPTS if lower_bound else SUPERSCRIPTS))
            else:
                lower_bound = mark == "_"
                value = self.operand()
            if not value:
                return None
            if lower_bound:
                lower = value
            else:
                upper = value
        if limit and lower and not upper:
            return f" وقتی {lower}"
        if lower and upper:
            return f" از {lower} تا {upper}"
        if lower:
            return f" با کران آغاز {lower}"
        if upper:
            return f" با کران پایان {upper}"
        return ""

    def sequence(self, closing=""):
        out = []
        previous = ""
        while self.peek() and self.peek() != closing:
            kind, token = self.take()
            if token in (")", "]", "}"):
                return None
            if token in OPENERS:
                word = self.group(token)
            elif token == "|":
                enclosed = self.sequence("|")
                word = f"قدر مطلق {enclosed} پایان قدر مطلق" if enclosed else None
            elif token in LARGE_OPERATORS or token == "lim":
                bounds = self.bounds(limit=token == "lim")
                word = LARGE_OPERATORS.get(token, "حد") + bounds if bounds is not None else None
            elif token in ("√", "∛", "∜"):
                if token == "√" and self.peek() == "[":
                    self.take()
                    order = self.group("[", audible=False)
                    radicand = self.operand()
                    word = f"ریشهٔ مرتبهٔ {order} از {radicand}" if order and radicand else None
                    token = ")"
                elif token == "√":
                    if self.peek() == "{":
                        start = self.index
                        radicand = self.operand()
                        word = None
                        if radicand:
                            word = f"جذرِ {radicand}"
                            if self.index - start > 3:
                                word += " پایان جذر"
                        token = ")"
                    else:
                        word = "جذر"
                else:
                    word = "ریشهٔ سومِ" if token == "∛" else "ریشهٔ چهارمِ"
            elif token in ("+", "-", "−") and (not previous or previous in BINARY | PREFIX | {",", ";", ":"}):
                word = "مثبت" if token == "+" else "منفی"
            elif token in SECONDARY:
                word = {"!": "فاکتوریل", "%": "درصد", "٪": "درصد", "‰": "در هزار"}[token] if previous else None
            elif kind in ("super", "sub"):
                value = token.translate(SUPERSCRIPTS if kind == "super" else SUBSCRIPTS)
                word = ("به توان " if kind == "super" else "با زیرنویس ") + self.numeric(value) if previous else None
            elif kind == "number":
                word = self.numeric(token)
            elif kind in ("measurement", "derivative"):
                word = token
            elif token in GREEK:
                word = GREEK[token]
            elif token in OPERATORS:
                word = OPERATORS[token]
            elif kind == "word":
                word = self.word(token)
            else:
                return None
            if not word:
                return None
            out.append(word)
            previous = token
        if closing:
            if self.peek() != closing:
                return None
            self.take()
        if not out or previous in BINARY or previous in PREFIX:
            return None
        return re.sub(r" +(?=[،؛])", "", " ".join(out))
