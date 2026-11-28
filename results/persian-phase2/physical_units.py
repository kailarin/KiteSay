"""Read atomic and compound scientific units in their written order."""

import re

UNITS = {
    "ms": "میلی ثانیه", "µs": "میکرو ثانیه", "μs": "میکرو ثانیه", "ns": "نانو ثانیه",
    "s": "ثانیه", "Hz": "هرتز", "kHz": "کیلو هرتز", "MHz": "مگا هرتز", "GHz": "گیگا هرتز",
    "m": "متر", "cm": "سانتی متر", "mm": "میلی متر", "km": "کیلو متر", "kg": "کیلو گرم",
    "g": "گرم", "mg": "میلی گرم", "ug": "میکرو گرم", "mcg": "میکرو گرم",
    "mL": "میلی لیتر", "ml": "میلی لیتر",
    "L": "لیتر", "m/s": "متر بر ثانیه", "m/s²": "متر بر مجذور ثانیه", "km/h": "کیلو متر بر ساعت",
    "°C": "درجهٔ سلسیوس", "°F": "درجهٔ فارنهایت", "V": "وُلت", "W": "وات",
    "N": "نیوتن", "J": "ژول", "Pa": "پاسکال", "kPa": "کیلو پاسکال", "MPa": "مگا پاسکال",
    "mmHg": "میلی متر جیوه", "cmH₂O": "سانتی متر آب",
    "K": "کلوین", "A": "آمپر", "Ω": "اهم", "kΩ": "کیلو اهم", "mol": "مول",
    "mol/L": "مول بر لیتر", "mol·L⁻¹": "مول بر لیتر", "eV": "الکترون وُلت", "T": "تسلا",
    "Wb": "وبر", "Gy": "گری", "Sv": "سیورت", "F": "فاراد", "C": "کولن", "N·m": "نیوتن متر",
    "rad/s": "رادیان بر ثانیه", "m²": "متر مربع", "m³": "متر مکعب", "°": "درجه",
}
for _prefix, _name in (("", ""), ("k", "کیلو "), ("K", "کیلو "), ("M", "مگا "),
                       ("G", "گیگا "), ("T", "ترا ")):
    for _symbol, _unit in (("B", "بایت"), ("b", "بیت")):
        _short = _prefix + _symbol
        UNITS[_short] = _name + _unit
        UNITS[_short + "/s"] = _name + _unit + " بر ثانیه"
        UNITS[_short + "ps"] = _name + _unit + " بر ثانیه"

PREFIXES = {
    "f": "فمتو", "p": "پیکو", "n": "نانو", "µ": "میکرو", "μ": "میکرو",
    "m": "میلی", "c": "سانتی", "d": "دسی", "k": "کیلو", "M": "مگا",
    "G": "گیگا", "T": "ترا",
}
for _base in ("s", "m", "g", "L", "Hz", "V", "W", "N", "J", "Pa", "A", "Ω", "mol", "eV", "F"):
    for _prefix, _prefix_word in PREFIXES.items():
        UNITS.setdefault(_prefix + _base, _prefix_word + " " + UNITS[_base])

POWER = r"(?:\^[+−-]?[0-9]{1,3}|[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]{1,3})"
SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
ATOMS = "|".join(map(re.escape, sorted((unit for unit in UNITS if unit.isalnum() or unit in {"Ω", "°", "°C", "°F"}), key=len, reverse=True)))
UNIT_ATOM = rf"(?:{ATOMS})(?:{POWER})?"
COMPOUND = rf"{UNIT_ATOM}(?:[·⋅*/]{UNIT_ATOM})*"
NAMED = "|".join(map(re.escape, sorted((unit for unit in UNITS if re.search(r"[·⋅/]|[²³]", unit)), key=len, reverse=True)))
UNIT_PATTERN = rf"(?:{COMPOUND}|{NAMED})"
ATOM_PARTS = re.compile(rf"({ATOMS})({POWER})?")


def unit_words(unit, numeric):
    if unit in UNITS:
        return UNITS[unit]
    parts = []
    for factor in re.split(r"([·⋅*/])", unit):
        if factor in {"·", "⋅", "*", "/"}:
            parts.append("بر" if factor == "/" else "ضرب در")
            continue
        match = ATOM_PARTS.fullmatch(factor)
        if match is None:
            raise ValueError(f"invalid unit: {unit}")
        name = UNITS[match[1]]
        exponent = (match[2] or "").lstrip("^").translate(SUPERSCRIPT)
        if exponent == "2":
            name = "مجذور " + name
        elif exponent == "3":
            name = "مکعب " + name
        elif exponent:
            name += " به توان " + numeric(exponent)
        parts.append(name)
    return " ".join(parts)
