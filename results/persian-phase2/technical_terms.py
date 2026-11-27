"""Specialist vocabulary and compositional reading of chemical formulas."""

import re

TERMS = {
    "c++": "سی پلاس پلاس", "c#": "سی شارپ", ".net": "دات نِت",
    "javascript": "جاوا اسکریپت", "typescript": "تایپ اسکریپت", "java": "جاوا",
    "rust": "راست", "valueerror": "وَلیو اِرور", "null": "نال", "none": "نان",
    "true": "ترو", "false": "فالس", "boolean": "بولیَن", "float": "فلوت", "string": "اِسترینگ",
    "regex": "رِجِکس", "numpy": "نامپای", "pytorch": "پای تورچ", "tensorflow": "تِنسورفلو",
    "react": "ری‌اکت", "kubernetes": "کوبرنِتیز", "postgresql": "پُستگرِس کیو اِل",
    "ubuntu": "اوبونتو", "unicode": "یونیکد", "cache": "کَش", "bytecode": "بایت‌کد",
    "api": "اِی پی آی", "sql": "اِس کیو اِل", "html": "اِچ تی اِم اِل",
    "cpu": "سی پی یو", "gpu": "جی پی یو", "ram": "رَم", "rom": "رام",
    "tcp": "تی سی پی", "http": "اِچ تی تی پی", "https": "اِچ تی تی پی اِس",
    "bios": "بایوس", "ssh": "اِس اِس اِچ", "gitlab": "گیت‌لَب", "bash": "بَش",
    "mutex": "میوتِکس", "semaphore": "سِمافور", "kernel": "کِرنل", "compiler": "کامپایلر",
    "iterator": "ایتِریتور", "recursion": "بازگشت", "generics": "جِنریک‌ها",
    "fourier": "فوریه", "laplace": "لاپلاس", "euler": "اویلر", "gauss": "گاوس",
    "newton": "نیوتن", "maxwell": "ماکسول", "boltzmann": "بولتسمن", "kelvin": "کلوین",
    "quark": "کوارک", "boson": "بوزون", "fermion": "فرمیون", "photon": "فوتون",
    "joule": "ژول", "pascal": "پاسکال", "coulomb": "کولن", "farad": "فاراد",
    "molarity": "مولاریته", "enthalpy": "آنتالپی", "entropy": "آنتروپی",
    "oxidation": "اکسایش", "isotope": "ایزوتوپ", "ph": "پی اِچ",
    "ecg": "ای سی جی", "mri": "اِم آر آی", "eeg": "ای ای جی", "bmi": "بی اِم آی",
    "stress": "تنش", "strain": "کرنش", "torque": "گشتاور",
}
COMPLEXITY = re.compile(r"(?<!\w)([OoΘΩ])\s*\(((?:[^()\n]|\([^()\n]*\))+)\)")
ELEMENTS = {
    "H": "هیدروژن", "He": "هلیم", "Li": "لیتیم", "Be": "بریلیم", "B": "بور",
    "C": "کربن", "N": "نیتروژن", "O": "اکسیژن", "F": "فلوئور", "Ne": "نئون",
    "Na": "سدیم", "Mg": "منیزیم", "Al": "آلومینیم", "Si": "سیلیسیم", "P": "فسفر",
    "S": "گوگرد", "Cl": "کلر", "Ar": "آرگون", "K": "پتاسیم", "Ca": "کلسیم",
    "Sc": "اسکاندیم", "Ti": "تیتانیم", "V": "وانادیم", "Cr": "کروم", "Mn": "منگنز",
    "Fe": "آهن", "Co": "کبالت", "Ni": "نیکل", "Cu": "مس", "Zn": "روی",
    "Ga": "گالیم", "Ge": "ژرمانیم", "As": "آرسنیک", "Se": "سلنیم", "Br": "برم", "Kr": "کریپتون",
    "Rb": "روبیدیم", "Sr": "استرانسیم", "Y": "ایتریم", "Zr": "زیرکونیم", "Nb": "نیوبیم", "Mo": "مولیبدن",
    "Tc": "تکنسیم", "Ru": "روتنیم", "Rh": "رودیم", "Pd": "پالادیم", "Ag": "نقره", "Cd": "کادمیم",
    "In": "ایندیم", "Sn": "قلع", "Sb": "آنتیموان", "Te": "تلوریم", "I": "ید", "Xe": "زنون",
    "Cs": "سزیم", "Ba": "باریم", "La": "لانتان", "W": "تنگستن", "Pt": "پلاتین", "Au": "طلا",
    "Hg": "جیوه", "Pb": "سرب", "Bi": "بیسموت", "Rn": "رادون", "Ra": "رادیم",
    "Th": "توریم", "U": "اورانیوم", "Pu": "پلوتونیم",
    "Ce": "سریم", "Pr": "پرازئودیمیم", "Nd": "نئودیمیم", "Pm": "پرومتیم", "Sm": "ساماریم",
    "Eu": "یوروپیم", "Gd": "گادولینیم", "Tb": "تربیم", "Dy": "دیسپروزیم", "Ho": "هولمیم",
    "Er": "اربیم", "Tm": "تولیم", "Yb": "ایتربیم", "Lu": "لوتتیم", "Hf": "هافنیم",
    "Ta": "تانتال", "Re": "رنیم", "Os": "اسمیم", "Ir": "ایریدیم", "Tl": "تالیم",
    "Po": "پولونیم", "At": "استاتین", "Fr": "فرانسیم", "Ac": "اکتینیم", "Pa": "پروتاکتینیم",
    "Np": "نپتونیم", "Am": "امریسیم", "Cm": "کوریم", "Bk": "برکلیم", "Cf": "کالیفرنیم",
    "Es": "اینشتینیم", "Fm": "فرمیم", "Md": "مندلیفیم", "No": "نوبلیم", "Lr": "لارنسیم",
    "Rf": "رادرفوردیم", "Db": "دوبنیم", "Sg": "سیبورگیم", "Bh": "بوریم", "Hs": "هاسیم",
    "Mt": "مایتنریم", "Ds": "دارمشتاتیم", "Rg": "رونتگنیم", "Cn": "کوپرنیسیم", "Nh": "نیهونیم",
    "Fl": "فلروویم", "Mc": "مسکوویم", "Lv": "لیورموریم", "Ts": "تنسین", "Og": "اوگانسون",
}
CHEMICAL_CUE = re.compile(r"مولکول|اتم|یون|ترکیب|واکنش|شیمی|کاتالیزور|اکسید|محلول|عنصر|نمک|رسوب")
ELEMENT = r"[A-Z][a-z]?"
COUNT = r"[0-9₀-₉]+"
ATOM = rf"{ELEMENT}(?:{COUNT})?"
GROUP = rf"(?:{ATOM}|\((?:{ATOM})+\)(?:{COUNT})?|\[(?:{ATOM}|\((?:{ATOM})+\)(?:{COUNT})?)+\](?:{COUNT})?)"
CHARGE = re.compile(r"([⁰¹²³⁴⁵⁶⁷⁸⁹]*)([⁺⁻])$")
PHASE = {"(aq)": "در محلول آبی", "(s)": "جامد", "(l)": "مایع", "(g)": "گاز"}
CHEM_FORMULA = re.compile(
    rf"(?<![\w/])(?:{COUNT})?(?:{GROUP})+(?:[·⋅](?:{COUNT})?(?:{GROUP})+)?"
    r"(?:[⁰¹²³⁴⁵⁶⁷⁸⁹]*[⁺⁻])?(?:\((?:aq|s|l|g)\))?(?![\w/])"
)
CHEM_TOKENS = re.compile(rf"{ELEMENT}|{COUNT}|[⁰¹²³⁴⁵⁶⁷⁸⁹]+|[^\s]")
CHEM_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "01234567890123456789")
COMMON_FORMULAS = {"NaCl", "NaOH", "HCl", "KCl", "HBr", "HI", "HF", "CO", "NO", "H2", "N2", "O2",
                   "F2", "Cl2", "Br2", "I2", "CaO", "MgO", "FeS"}
REACTION_GAP = re.compile(r"\s*(?:\+|→|⟶|->|⇌|⇄|<=>|=)\s*")
REACTION_LINK = {"+": "به علاوه", "→": "تبدیل می‌شود به", "⟶": "تبدیل می‌شود به",
                 "->": "تبدیل می‌شود به", "⇌": "در تعادل با", "⇄": "در تعادل با",
                 "<=>": "در تعادل با", "=": "برابر با"}


def chemical_formula(raw, numeric, *, explicit=False):
    phase = next((mark for mark in PHASE if raw.endswith(mark)), None)
    if phase:
        raw = raw[:-len(phase)]
    charge = CHARGE.search(raw)
    if charge:
        raw = raw[:charge.start()]
    tokens = CHEM_TOKENS.findall(raw)
    elements = [value for value in tokens if value[0].isalpha()]
    if not elements or any(symbol not in ELEMENTS for symbol in elements):
        return None
    has_counts = any(value.translate(CHEM_SUBSCRIPTS).isdigit() for value in tokens)
    if not (explicit or charge or phase or raw in COMMON_FORMULAS
            or has_counts and (len(elements) >= 2 or elements[0] in {"H", "N", "O", "F", "Cl", "Br", "I"})
            or any(mark in raw for mark in "₀₁₂₃₄₅₆₇₈₉")):
        return None
    parts = []
    for value in tokens:
        if value in ELEMENTS:
            parts.append(ELEMENTS[value])
        elif value.translate(CHEM_SUBSCRIPTS).isdigit():
            parts.append(numeric(value.translate(CHEM_SUBSCRIPTS)))
        else:
            parts.append({"(": "پرانتز باز", ")": "پرانتز بسته", "[": "کروشه باز", "]": "کروشه بسته",
                          "·": "آب‌پوشیده با", "⋅": "آب‌پوشیده با"}[value])
    if charge:
        magnitude = numeric(charge[1].translate(CHEM_SUBSCRIPTS) or "1")
        parts.extend(("با بار", magnitude, "مثبت" if charge[2] == "⁺" else "منفی"))
    if phase:
        parts.append(PHASE[phase])
    return " ".join(parts)


def specialist_spans(text, excluded, numeric, math, letter):
    for match in COMPLEXITY.finditer(text):
        if any(a <= match.start() < b for a, b in excluded):
            continue
        context = text[max(0, match.start() - 45):match.start()]
        if not re.search(r"پیچیدگی|الگوریتم|زمان اجرا|مرتبه|حد بالا|حد پایین", context):
            continue
        inner = math(match[2], numeric, letter)
        if inner:
            guide = {"O": "اُ بزرگ", "o": "اُ کوچک", "Θ": "تتای بزرگ", "Ω": "امگای بزرگ"}
            yield match.start(), match.end(), f"{guide[match[1]]} از {inner}"
    formulas = []
    for match in CHEM_FORMULA.finditer(text):
        if any(a < match.end() and match.start() < b for a, b in excluded):
            continue
        context = re.split(r"[.!؟?!؛\n]", text[max(0, match.start() - 48):match.start()])[-1]
        explicit = bool(CHEMICAL_CUE.search(context))
        if re.search(r"فرمت|فایل|نسخه|کد|مدل|نوع|کلید|گزینه|برچسب", context) and not explicit:
            continue
        formula = chemical_formula(match[0], numeric, explicit=explicit)
        if formula:
            formulas.append((match.start(), match.end(), formula))
    i = 0
    while i < len(formulas):
        start, end, spoken = formulas[i]
        i += 1
        while i < len(formulas):
            a, b, following = formulas[i]
            gap = text[end:a]
            if not REACTION_GAP.fullmatch(gap):
                break
            nearby = text[max(0, start - 32):min(len(text), b + 25)]
            reaction = any(mark in nearby for mark in ("→", "⟶", "⇌", "⇄", "->", "<=>"))
            if gap.strip() == "+" and not reaction and not CHEMICAL_CUE.search(text[max(0, start - 38):start]):
                break
            spoken += " " + REACTION_LINK[gap.strip()] + " " + following
            end = b
            i += 1
        yield start, end, spoken
