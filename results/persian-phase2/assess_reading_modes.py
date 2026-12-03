"""Evaluate reviewed Persian pronunciation targets through all synthesis input modes."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from assess_domain_scale import EvaluationFrontend, json_report, write_row
from pronunciation import unexpected_repetition
from synthesize import colloquial_text, phonemize_plan, utterances


INTRODUCTIONS = ("قبل از ادامه گفت", "در یادداشت آمده بود", "گوینده با صدای بلند خواند",
                 "مسئول شیفت توضیح داد", "معلم از روی برگه خواند", "با تعجب پرسید",
                 "در گزارش نهایی نوشته شد", "پس از یک مکث گفت")
AFTERWORDS = ("بعد سکوت کرد.", "در پایان یادداشت را بست.", "سپس جلسه ادامه پیدا کرد.",
              "دستش را بالا برد.", "بعد از مدتی دوباره صحبت کرد.")
QUOTES = (("«", "»"), ("“", "”"), ('"', '"'))
MODES = ("sentence", "document", "dialogue")


def contexts(text):
    yield text
    for i, intro in enumerate(INTRODUCTIONS):
        for j, tail in enumerate(AFTERWORDS):
            opening, closing = QUOTES[(i + j) % len(QUOTES)]
            yield f"{intro}: {opening}{text}{closing} {tail}"


def plan_for(mode, text, staging, index):
    arguments = dict(text=None, text_file=None, dialogue=None, style="auto", intensity=.8)
    if mode == "sentence":
        arguments["text"] = text
    elif mode == "document":
        path = staging / "reading.txt"
        if index % 2:
            text = "گزارش آماده است.\n…\n" + text
        path.write_text(text, encoding="utf-8-sig" if index % 3 == 0 else "utf-8")
        arguments["text_file"] = path
    else:
        path = staging / "dialogue.json"
        turns = [{"text": text, "style": "auto", "intensity": .8}, {"text": "سپس یادداشت را ثبت کردند."}]
        path.write_text(json.dumps(turns, ensure_ascii=False), encoding="utf-8")
        arguments["dialogue"] = path
    return utterances(SimpleNamespace(**arguments))


def run(args):
    with args.cases.open(encoding="utf-8", newline="") as stream:
        seeds = list(csv.DictReader(stream, delimiter="\t"))
    args.out.mkdir(parents=True, exist_ok=True)
    total = Counter()
    by_mode, by_family = defaultdict(Counter), defaultdict(Counter)
    scenarios = []
    with TemporaryDirectory() as staging:
        for index, seed in enumerate(seeds):
            expected = re.compile(seed["expect"])
            texts = list(contexts(seed["text"]))[:args.contexts]
            for variant, text in enumerate(texts):
                for mode in MODES:
                    plan = plan_for(mode, text, Path(staging), variant)
                    scenarios.append((f"{mode}-{index:03d}-{variant:02d}", mode, seed, expected, plan))
    frontend = EvaluationFrontend(args.assets, args.device)
    items = sorted({colloquial_text(text) for *_, plan in scenarios for text, _, _ in plan}, key=lambda s: (len(s), s))
    for start in range(0, len(items), args.batch_size):
        frontend.batch(items[start:start+args.batch_size], preserve_pauses=True)
        if start % (16 * args.batch_size) == 0:
            print(f"prepared {min(start+args.batch_size,len(items))}/{len(items)}", flush=True)

    with (args.out/"results.jsonl").open("w", encoding="utf-8") as stream:
        for name, mode, seed, pattern, plan in scenarios:
            try:
                delivered = list(phonemize_plan(frontend, plan, preserve_pauses=True, register="colloquial",
                                                split_document=mode == "document"))
                segments = [dict(text=text, style=style, intensity=intensity, ipa=row["ipa"],
                                 normalized=row["normalized"]) for (text, style, intensity), row in delivered]
                ipa = " ".join(segment["ipa"] for segment in segments)
                repeats = any(unexpected_repetition(seg["normalized"], seg["ipa"]) for seg in segments)
                error = None
            except ValueError as exc:
                ipa, segments, repeats, error = "", [], False, str(exc)
            matched = bool(pattern.search(ipa)) and not repeats
            for counts in (total, by_mode[mode], by_family[seed["family"]]):
                counts.update(inputs=1, matched=matched, errors=bool(error), repeats=repeats)
            write_row(stream, dict(id=name, mode=mode, **seed, ipa=ipa, matched=matched, error=error,
                                   segments=segments))
    json_report(args.out/"summary.json", dict(overall=total, by_mode=by_mode, by_family=by_family))
    print(dict(total), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--contexts", type=int, choices=range(1, 42), default=41, metavar="1..41")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(4)
    run(args)
