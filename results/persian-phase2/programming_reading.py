"""Read source notation, software names and machine-readable identifiers aloud."""

from dataclasses import dataclass
import ipaddress
import re

from computing_lexicon import COMPUTING_PHRASES, COMPUTING_TERMS

FENCED_CODE = re.compile(
    r"^[ \t]{0,3}(?P<fence>`{3,}|~{3,})[ \t]*(?P<language>[\w.+#-]*)[^\n]*\n"
    r"(?P<body>.*?)^[ \t]{0,3}(?P=fence)[ \t]*(?=\n|$)",
    re.MULTILINE | re.DOTALL,
)
INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`)([^\n]+?)(?<!`)\1(?!`)")
CODE_CUE = re.compile(r"کد|شرط|عملگر|متغیر|تابع|دستور|اسکریپت|کوئری|خطای|عبارت برنامه")
COMMAND_CUE = re.compile(r"دستور|ترمینال|پوسته|خط فرمان")
NETWORK_CUE = re.compile(r"آدرس|نشانی|شبکه|زیرشبکه|درگاه|پورت|سِروِر|سرور|\bIPv?[46]?\b|\bMAC\b", re.I)
PACKAGE_CUE = re.compile(r"نسخه|بسته|پکیج|وابستگی|انتشار")
FILE_CUE = re.compile(r"مسیر|فایل|پوشه|دایرکتوری")
SHELL = frozenset({"sh", "bash", "shell", "zsh", "fish", "powershell", "pwsh", "cmd", "console", "terminal"})
PYTHON = frozenset({"python", "py", "python3"})
MARKUP = frozenset({"html", "xhtml", "xml", "svg"})
CONFIGURATION = frozenset({"toml", "yaml", "yml", "ini", "json", "jsonc", "dotenv"})
LINE_COMMENT_LANGUAGES = frozenset({"js", "javascript", "ts", "typescript", "java", "c", "cpp", "csharp",
                                   "c++", "c#", "cs", "go", "rust", "rs", "swift", "kotlin"})
COMMANDS = frozenset(("git docker kubectl terraform ansible npm npx pnpm yarn pip pipx python python3 "
                      "cargo go make cmake sudo systemctl chmod curl cd ls grep cat echo rg").split())

CODE_SYMBOLS = {
    "===": "مساویِ سخت‌گیرانه", "!==": "نامساویِ سخت‌گیرانه", "==": "آزمون برابری", "!=": "مساوی نیست با",
    ">=": "بزرگ‌تر یا مساوی", "<=": "کوچک‌تر یا مساوی", "&&": "و منطقی", "||": "یا منطقی",
    "??": "عملگر مقدار جایگزین", "?.": "دسترسی اختیاری", "??=": "انتساب در صورت تهی بودن",
    "->": "پیکان", "=>": "پیکان دوتایی", "::": "دو دونقطه", ":=": "انتساب",
    "<<": "شیفت چپ", ">>": "شیفت راست", ">>>": "شیفت راست بدون علامت",
    "+=": "جمع و انتساب", "-=": "تفریق و انتساب", "*=": "ضرب و انتساب", "/=": "تقسیم و انتساب",
    "%=": "باقی‌مانده و انتساب", "<<=": "شیفت چپ و انتساب", ">>=": "شیفت راست و انتساب",
    "&=": "و بیتی و انتساب", "|=": "یا بیتی و انتساب", "^=": "یای انحصاری بیتی و انتساب",
    "++": "دو علامت جمع", "--": "دو خط تیره", "**": "دو ستاره", "//": "دو خط مورب",
    "**=": "توان و انتساب", "//=": "تقسیم صحیح و انتساب", "...": "سه نقطه", "..": "دو نقطه",
    "%": "باقی‌ماندهٔ تقسیم", "!": "نقیض", "<": "کوچک‌تر از", ">": "بزرگ‌تر از",
    "=": "انتساب", "+": "به علاوه", "-": "منهای", "*": "ضرب در", "/": "تقسیم بر",
    "(": "پرانتز باز", ")": "پرانتز بسته", "[": "کروشه باز", "]": "کروشه بسته",
    "{": "آکولاد باز", "}": "آکولاد بسته", ".": "نقطه", "_": "زیرخط", ":": "دونقطه",
    ";": "نقطه‌ویرگول", ",": "ویرگول", "&": "و بیتی", "|": "یا بیتی", "^": "یای انحصاری بیتی",
    "~": "نقیض بیتی", "#": "هشتگ", "@": "اَت", "?": "علامت سؤال", "$": "دلار", "`": "بک‌تیک",
    '"': "نقل قول دوتایی", "'": "نقل قول تکی", "\\": "خط مورب معکوس",
    "</": "کوچک‌تر و خط مورب", "/>": "خط مورب و بزرگ‌تر",
}
LITERAL_SYMBOLS = {
    **CODE_SYMBOLS, "+": "علامت جمع", "-": "خط تیره", "*": "ستاره", "/": "خط مورب", "|": "پایپ",
    "&": "اَمپرسند", "!": "علامت تعجب", "%": "درصد", "=": "علامت مساوی",
}
WORD_PARTS = re.compile(r"[A-Z]+(?=[A-Z][a-z]|$)|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
SYMBOL_PATTERN = "|".join(map(re.escape, sorted(CODE_SYMBOLS, key=len, reverse=True)))
BASED_NUMBER = r"0(?:[xX][0-9A-Fa-f](?:_?[0-9A-Fa-f])*|[bB][01](?:_?[01])*|[oO][0-7](?:_?[0-7])*)(?!\w)"
DECIMAL_NUMBER = r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
V4 = r"(?:[0-9]{1,3}\.){3}[0-9]{1,3}"
V6 = r"(?:[A-Fa-f0-9]{0,4}:){2,7}(?:[A-Fa-f0-9]{1,4}|"+V4+r")?"
MAC = r"[0-9A-Fa-f]{2}(?P<separator>[:-])(?:[0-9A-Fa-f]{2}(?P=separator)){4}[0-9A-Fa-f]{2}"
NETWORK = rf"(?:\[{V6}\](?::[0-9]{{1,5}})?|{V4}(?::[0-9]{{1,5}})?|{V6})(?:/[0-9]{{1,3}})?"
VERSION = r"[vV]?[0-9]+(?:\.[0-9]+){2}(?:-[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*)?(?:\+[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*)?"
PATH = r"(?:[A-Za-z]:\\|(?:\.{1,2}|~)/|/(?!/))[\w.-]+(?:[/\\][\w.-]+)*"
PACKAGE = r"(?:@[A-Za-z0-9][\w.-]*/)?[A-Za-z_][\w.-]*@"+VERSION
FILENAME = r"(?:\.[A-Za-z_][\w.-]*|[\w-]+\.(?:py|js|ts|tsx|jsx|go|rs|c|cpp|h|java|kt|json|toml|ya?ml|sh|conf|xml|sql|log|md|env|ini))"
TIME_ZONE = re.compile(r"(?<![\w/])(UTC|GMT)\s*([+−-])\s*([0-9]{1,2}):([0-9]{2})(?![\w:])")
STANDARD_REF = re.compile(
    r"(?<![\w/])(ISO/IEC|ISO|IEC|ASTM|ASME|IEEE|DIN|EN|ISIRI|NFPA|BS)"
    r"[ \t]+([A-Z]{0,4}[0-9]+(?:[.:-][0-9]+)*(?:/[A-Z]{0,4}[0-9]+[A-Z]?)?)(?![\w/])"
)
STANDARD_PART = re.compile(r"[A-Z]+|[0-9]+|[.:/-]")
URL = r"(?:https?|wss?)://[^\s\"'<>)`]+"
SYMBOLIC_TERMS = re.compile(
    r"(?<![\w.])(?:" + "|".join(re.escape(term).replace(r"\ ", r"[ \t]+")
                               for term in sorted(COMPUTING_PHRASES, key=len, reverse=True))
    + r")(?![\w+#])", re.I
)
ARTIFACT = re.compile(
    rf"(?<![\w/:.-])(?:(?P<package>{PACKAGE})|(?P<mac>{MAC})"
    rf"|(?P<network>{NETWORK})"
    rf"|(?P<version>{VERSION})|(?P<path>{PATH})|(?P<filename>{FILENAME}))(?![\w/:+-])"
)
CODE_LEXER = re.compile(
    rf"(?P<url>{URL})|(?P<path>(?<![\w/]){PATH})(?!\w)"
    rf"|(?P<package>{PACKAGE})(?![\w.+-])|(?P<mac>{MAC})(?![\w:])"
    rf"|(?P<network>{NETWORK})(?![\w:/])|(?P<version>{VERSION})(?![\w.+-])|(?P<based>{BASED_NUMBER})"
    rf"|(?P<number>{DECIMAL_NUMBER})|(?P<identifier>[A-Za-z][A-Za-z0-9]*)"
    rf"|(?P<quote>[\"'])|(?P<operator>{SYMBOL_PATTERN})|(?P<word>[^\W\d_]+[\w\u200c]*|[^\s])"
)
EXPRESSION = re.compile(
    r"(?<!\w)[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*"
    r"(?:[ \t]*(?:===|!==|==|!=|&&|\|\||\?\?|[+*/%-]=|:=|::|<<|>>|%)"
    r"[ \t]*[A-Za-z_0-9.]+)+", re.ASCII
)
COMMAND_LINE = re.compile(
    r"\b(?:" + "|".join(sorted(COMMANDS)) + r")(?=[ \t]+[A-Za-z0-9./~-])[\x20-\x7e]+"
)
LETTER_OR_DIGITS = re.compile(r"[A-Za-z]+|[0-9]+|[\u0600-\u06ff\u200c]+|[^\s]")


@dataclass(frozen=True)
class CodeRegion:
    start: int
    end: int
    body: str
    language: str = ""
    fenced: bool = False


def code_regions(text):
    blocks = [CodeRegion(match.start(), match.end(), match["body"], match["language"].lower(), True)
              for match in FENCED_CODE.finditer(text)]
    inline = [CodeRegion(match.start(), match.end(), match[2])
              for match in INLINE_CODE.finditer(text)
              if not any(block.start < match.end() and match.start() < block.end for block in blocks)]
    return sorted(blocks + inline, key=lambda region: region.start)


def code_line_markup(line, language):
    marker = max((len(m[0]) for m in re.finditer(r"`+", line)), default=0)
    fence = "`" * max(3, marker + 1)
    return f"{fence}{language}\n{line}\n{fence}"


def _letters_and_digits(raw, letter, *, exact=False):
    return " ".join(LITERAL_SYMBOLS.get(token) or (letter(token, exact=exact) if token.isascii() else token)
                    for token in LETTER_OR_DIGITS.findall(raw))


def _identifier(value, letter):
    if value.lower() in COMPUTING_TERMS:
        return letter(value)
    return " ".join(letter(part) for part in WORD_PARTS.findall(value)) or letter(value)


def _decimal_code(value, numeric):
    if value.startswith("."):
        value = "0" + value
    return numeric(value)


def _based_number(value, letter):
    name = {"x": "شانزده", "b": "دو", "o": "هشت"}[value[1].lower()]
    digits = " ".join("زیرخط" if char == "_" else letter(char, exact=True) for char in value[2:])
    return f"مبنای {name}، {digits}"


def _literal(value, letter):
    if value and all(c in "\t " for c in value):
        return "فاصله"
    normalized = []
    for part in re.findall(r"\\.|[A-Za-z]+|[0-9]+|[^A-Za-z0-9\\\s]+|\\", value):
        if part in {r"\n", r"\r", r"\t", r"\0"}:
            normalized.append({r"\n": "نویسهٔ سطر جدید", r"\r": "نویسهٔ بازگشت سطر",
                               r"\t": "نویسهٔ تب", r"\0": "نویسهٔ صفر"}[part])
        else:
            normalized.append(_letters_and_digits(part, letter))
    return " ".join(normalized)


def code_words(raw, numeric, letter, *, language=""):
    if not language and raw.strip() in {"C++", "C#", "F#", ".NET"}:
        return COMPUTING_PHRASES[raw.strip().lower()]
    first = re.match(r"[ \t]*([A-Za-z0-9]+)(?=[ \t]|$)", raw)
    command = language in SHELL or (not language and first and first[1] in COMMANDS)
    parts = []
    if language in PYTHON:
        indent = re.match(r"[ \t]+", raw)
        if indent:
            spaces = indent[0].count(" ")
            tabs = indent[0].count("\t")
            level = [f"{numeric(str(count))} {name}" for count, name in ((spaces, "فاصله"), (tabs, "تب")) if count]
            parts.append("تورفتگی " + " و ".join(level) + "،")
    quote = re.compile(r"""(["'])((?:\\.|(?!\1).)*)\1""")
    position = 0
    while match := CODE_LEXER.search(raw, position):
        token, kind = match[0], match.lastgroup
        position = match.end()
        if kind == "quote":
            label = LITERAL_SYMBOLS[token]
            if literal := quote.match(raw, match.start()):
                position = literal.end()
                words = _literal(literal[2], letter)
                parts.append(" ".join(filter(None, (label + " باز", words, label + " بسته"))))
            else:
                parts.append(label)
        elif kind in {"url", "path"}:
            parts.append(_letters_and_digits(token, letter))
        elif kind == "package":
            parts.append(_package_words(token, numeric, letter))
        elif kind == "network":
            parts.append(_network_words(token, numeric, letter) or _letters_and_digits(token, letter, exact=True))
        elif kind == "mac":
            parts.append(_letters_and_digits(token, letter, exact=True))
        elif kind == "version":
            parts.append(_version_words(token, numeric, letter))
        elif kind == "based":
            parts.append(_based_number(token, letter))
        elif kind == "number":
            parts.append(_decimal_code(token, numeric))
        elif kind == "identifier":
            parts.append(_identifier(token, letter))
        elif kind == "operator":
            if command:
                parts.append({"--": "دو خط تیره", "-": "خط تیره", "|": "پایپ",
                              "=": "علامت مساوی", ">": "هدایت خروجی", "<": "هدایت ورودی"}.get(
                                  token, LITERAL_SYMBOLS[token]))
            elif (language in PYTHON and token == "#") or (language in LINE_COMMENT_LANGUAGES and token.startswith("//")):
                position = match.start() + (1 if token == "#" else 2)
                parts.append("توضیح، " + _literal(raw[position:], letter))
                break
            elif (language in PYTHON and token in {"//", "**"}
                  and raw[:match.start()].rstrip()[-1:] not in {"", "(", "[", "{", ",", "=", ":"}):
                parts.append("تقسیم صحیح" if token == "//" else "به توان")
            elif language in MARKUP and token in {"<", ">", "</", "/>"}:
                parts.append({"<": "تگ آغاز", ">": "انتهای تگ", "</": "تگ پایانی", "/>": "تگ خودبسته"}[token])
            elif language in CONFIGURATION and token == "-":
                parts.append("خط تیره")
            else:
                parts.append(CODE_SYMBOLS[token])
        else:
            parts.append(token)
    return " ".join(parts)


def _context(text, start):
    return re.split(r"[؟!?؛\n]|(?<=\.)\s", text[max(0, start - 55):start])[-1]


def _network_words(value, numeric, letter):
    address, _, cidr = value.partition("/")
    port = ""
    if address.startswith("["):
        address, _, trailing = address[1:].partition("]")
        port = trailing.removeprefix(":")
    elif "." in address and address.count(":") == 1:
        address, port = address.split(":")
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return None
    if cidr and int(cidr) > ip.max_prefixlen or port and int(port) > 65535:
        return None
    if ip.version == 4:
        written = " نقطه ".join(numeric(section) for section in address.split("."))
    else:
        written = " ".join("دو دونقطه" if part == "::" else
                           "دونقطه" if part == ":" else
                           _letters_and_digits(part, letter, exact=True)
                           for part in re.findall(r"::|:|[A-Fa-f0-9.]+", address))
    if cidr:
        written += " خط مورب " + numeric(cidr)
    if port:
        written += "، درگاه " + numeric(port)
    return written


def _version_words(value, numeric, letter):
    parts = re.findall(r"[A-Za-z]+|[0-9]+|[.+-]", value)
    return " ".join(LITERAL_SYMBOLS.get(part) or (numeric(part) if part.isdecimal() else letter(part))
                    for part in parts)


def _package_words(value, numeric, letter):
    package, _, version = value.rpartition("@")
    return _letters_and_digits(package, letter) + "، نسخهٔ " + _version_words(version, numeric, letter)


def code_expression_spans(text):
    for match in EXPRESSION.finditer(text):
        if CODE_CUE.search(_context(text, match.start())):
            yield match.span()


def programming_spans(text, excluded, numeric, letter):
    """Prefer explicit code over prose numbers, then read context-sensitive artifacts."""
    occupied = list(excluded)
    for region in code_regions(text):
        lines = [code_words(line, numeric, letter, language=region.language)
                 for line in region.body.splitlines() if line.strip()]
        if lines:
            yield region.start, region.end, "؛ ".join(lines)
        occupied.append((region.start, region.end))

    def available(start, end):
        return not any(a < end and start < b for a, b in occupied)

    for match in TIME_ZONE.finditer(text):
        hour, minute = int(match[3]), int(match[4])
        if available(*match.span()) and hour < 24 and minute < 60:
            sign = "مثبت" if match[2] == "+" else "منفی"
            spoken = f"{letter(match[1], exact=True)} {sign} {numeric(str(hour))} ساعت"
            if minute:
                spoken += f" و {numeric(str(minute))} دقیقه"
            yield match.start(), match.end(), spoken
            occupied.append(match.span())
    for match in STANDARD_REF.finditer(text):
        if available(*match.span()):
            guide = {"ISO": "ایزو", "ISO/IEC": "ایزو خط مورب آی ای سی"}
            label = guide.get(match[1]) or letter(match[1], exact=True)
            parts = STANDARD_PART.findall(match[2])
            code = " ".join(numeric(part) if part.isdecimal() else
                            LITERAL_SYMBOLS.get(part) or letter(part, exact=True) for part in parts)
            yield match.start(), match.end(), f"{label} {code}"
            occupied.append(match.span())

    for regex, hint in ((COMMAND_LINE, COMMAND_CUE), (EXPRESSION, CODE_CUE)):
        for match in regex.finditer(text):
            written = match[0].rstrip(".,;:!? ")
            end = match.start() + len(written)
            if available(match.start(), end) and hint.search(_context(text, match.start())):
                language = "shell" if regex is COMMAND_LINE else ""
                yield match.start(), end, code_words(written, numeric, letter, language=language)
                occupied.append((match.start(), end))
    for match in re.finditer(rf"(?<!\w){BASED_NUMBER}", text):
        if available(*match.span()):
            yield match.start(), match.end(), _based_number(match[0], letter)
            occupied.append(match.span())
    for match in ARTIFACT.finditer(text):
        if not available(match.start(), match.end()):
            continue
        kind, value = match.lastgroup, match[0]
        before = _context(text, match.start())
        spoken = None
        if kind == "network" and (NETWORK_CUE.search(before) or ":" in value or "/" in value):
            spoken = _network_words(value, numeric, letter)
        elif kind == "mac" and (NETWORK_CUE.search(before) or ":" in value):
            spoken = _letters_and_digits(value, letter, exact=True)
        elif kind == "version" and (value[0] in "vV" or PACKAGE_CUE.search(before)):
            if "-" in value or "+" in value:
                spoken = _version_words(value, numeric, letter)
        elif kind == "package" and (PACKAGE_CUE.search(before) or value.startswith("@")):
            spoken = _package_words(value, numeric, letter)
        elif kind == "path":
            spoken = _letters_and_digits(value, letter)
        elif kind == "filename" and value.lower() not in COMPUTING_PHRASES:
            if FILE_CUE.search(before) or value.startswith("."):
                spoken = _letters_and_digits(value, letter)
        if spoken:
            yield match.start(), match.end(), spoken
            occupied.append(match.span())
    for match in SYMBOLIC_TERMS.finditer(text):
        if available(*match.span()):
            spoken = COMPUTING_PHRASES[re.sub(r"[ \t]+", " ", match[0].lower())]
            yield match.start(), match.end(), spoken
