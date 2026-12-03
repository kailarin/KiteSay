"""Measure language routing and local voice substitution on independently labeled text."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

from multilingual import VoiceRouter
from synthesize import utterances


CONTEXTS = (
    ("او گفت ", " و ادامه داد."),
    ("در یادداشت عبارت «", "» را پیدا کردم."),
    ("لطفاً ", " را برای گروه بخوان."),
    ("گوینده به‌روشنی گفت: ", " و مکث کرد."),
    ("در پایان نوشت ", " و برگه را بست."),
    ("شنیدم که گفت «", "» و بعد خندید."),
    ("در پرونده ثبت شد که ", " جملهٔ این بخش بود."),
    ("خبرنگار عبارت ", " را نقل کرد."),
    ("برای آزمون دوم بنویس (", ") و مقدار ۰٫۷۵ را ثبت کن."),
    ("اگر عبارت ", " را دیدی، ساعت را روی ۰۷:۳۰ تنظیم کن."),
    ("آیا گفتی ", " یا من اشتباه شنیدم؟"),
    ("در بخش تمرین: ", " — بعد برای سؤال سوم مکث کن."),
)
CONTROLS = (
    "در رادیولوژی CT را ثبت کرد.",
    "مبلغ €1 250.05 ثبت شد.",
    "کد پیگیری: ۰۰۴-۲۹ را بخوان.",
    "این گزارش نسخه 2.10.1 است.",
    "در جدول ۵ mg و ۱۲۰ mmHg ثبت شد.",
    "نشانی https://example.com/hello?q=1 را بررسی کن.",
    "شرط `x != 4` را بخوان.",
    r"حاصل $\int_0^1 x^2\,dx$ را بنویس.",
    "زنگِ تلفن بلند شد. این معلّم، معیارنامهٔ نمره‌دهی را روی میز گذاشت.",
    "مبلغ ‎£۳۴٫۵۰ و نرخ بهره 25bp ثبت شد.",
    "برای پرونده به help@example.org نامه بفرست.",
    "مسیر `C:\\work\\main.py` را باز کن.",
    "در نتیجهٔ آزمایش، pH و 12 kg·m/s² را درج کن.",
    "زمان تحویل ۷:۳۰ p.m. است.",
    "سرمایهٔ ۳٫۲٪ و عدد منفی −۱۲ را بخوان.",
    r"زاویهٔ $\alpha + \beta$ و ریشهٔ $\sqrt{7}$ را حساب کن.",
)
HINTS = (
    ("به عربی مرحباً يا صديقي را بخوان.", [("ar-JO", "مرحباً يا صديقي")]),
    ("به فرانسوی Élodie را صدا زد.", [("fr-FR", "Élodie")]),
    ("به آلمانی Danke schön را می‌گویند.", [("de-DE", "Danke schön")]),
    ("امروز bonjour و guten Tag شنیدم.", [("fr-FR", "bonjour"), ("de-DE", "guten Tag")]),
    ("او گفت привет و 你好.", [("ru-RU", "привет"), ("zh-CN", "你好")]),
    ("حرف Z را به انگلیسی بخوان؛ بعد بگو [[en-GB:Z]].", [("en-US", "Z"), ("en-GB", "Z")]),
    ("کنار مبلغ €25، عبارت [[it-IT:buon viaggio]] را نوشتم.", [("it-IT", "buon viaggio")]),
    ("«[[fr-FR:Bonjour !]]»؛ عبارت [[de-DE:Guten Morgen]] هم روی تابلو بود.",
     [("fr-FR", "Bonjour !"), ("de-DE", "Guten Morgen")]),
    ("این کد `[[fr-FR:Bonjour]]` است و بعد بنویس hola.", [("es-ES", "hola")]),
    ("گفتbonjourو خوشحال شد.", [("fr-FR", "bonjour")]),
    ("او bonjour guten Tag را پشت هم نوشت.", [("fr-FR", "bonjour"), ("de-DE", "guten Tag")]),
    ("در سالن こんにちは و 내일 아침에 만나요 شنیده شد.", [("ja-JP", "こんにちは"), ("ko-KR", "내일 아침에 만나요")]),
)


def route(router, plan):
    switches = []
    for text, _, _ in plan:
        cursor = 0
        for span in router.plan(text):
            if span.start < cursor or span.end <= span.start or text[cursor:span.start].strip():
                raise ValueError("language spans are overlapping or omit source text")
            cursor = span.end
            if span.locale != "fa":
                switches.append((span.locale, span.text.strip()))
        if text[cursor:].strip():
            raise ValueError("language spans omit the end of the source text")
    return switches


def run(args):
    with args.cases.open(encoding="utf-8", newline="") as stream:
        samples = list(csv.DictReader(stream, delimiter="\t"))
    router = VoiceRouter(args.voices)
    args.out.mkdir(parents=True, exist_ok=True)
    by_entry = {mode: Counter() for mode in ("sentence", "document", "dialogue")}
    by_locale = Counter()
    groups = Counter()
    failures = 0
    with tempfile.TemporaryDirectory() as temporary, (args.out/"routing.jsonl").open("w", encoding="utf-8") as evidence:
        file = Path(temporary)/"sample"
        for index in range(args.count):
            mode = tuple(by_entry)[index % 3]
            number = f"{701+index:,}"
            prefix, suffix = CONTEXTS[(index//3) % len(CONTEXTS)]
            entry = samples[(index//(3*len(CONTEXTS))) % len(samples)]
            variant = (index//(3*len(CONTEXTS)*len(samples))) % 4
            if index % 17 == 0:
                body = CONTROLS[(index//17) % len(CONTROLS)]
                desired, case = [], "structured-persian"
            elif index % 19 == 0:
                body, desired = HINTS[(index//19) % len(HINTS)]
                case = "hint-or-mixed"
            else:
                value, locale = entry["text"], entry["locale"]
                automatic = variant % 2 == 0 and entry["automatic"] == "1"
                body = prefix + (value if automatic else f"[[{locale}:{value}]]") + suffix
                desired, case = [(locale,value)], "automatic" if automatic else "explicit"
            message = f"در پروندهٔ شماره {number} این نکته ثبت شد. {body}" if index % 2 else f"{body} سپس شمارهٔ {number} را نوشت."
            options = dict(text=None, text_file=None, dialogue=None, foreign_voices=args.voices,
                           style="neutral" if index % 7 == 0 else "auto", intensity=.8)
            if mode == "sentence":
                options["text"] = message
            elif mode == "document":
                file.write_text(message, encoding="utf-8-sig" if index % 2 else "utf-8")
                options["text_file"] = file
            else:
                file.write_text(json.dumps([{"text": message}, {"text": "گزارش آماده است."}], ensure_ascii=False))
                options["dialogue"] = file
            try:
                actual = route(router, utterances(SimpleNamespace(**options)))
                error = None
            except ValueError as exc:
                actual, error = [], str(exc)
            correct = actual == desired and not error
            by_entry[mode].update(tests=1, matches=correct)
            by_locale.update(locale for locale, _ in desired)
            groups.update({case:1})
            failures += not correct
            if not correct and failures <= 300:
                evidence.write(json.dumps(dict(id=index, text=message, mode=mode, expected=desired, actual=actual,
                                              error=error), ensure_ascii=False) + "\n")
    summary = dict(tests=args.count, failures=failures, reference_fragments=len(samples),
                   by_entry=by_entry, cases=groups, expected_switches_by_locale=by_locale)
    (args.out/"routing-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n")
    print(summary, flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--voices", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--count", type=int, default=100_000)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    raise SystemExit(run(args))
