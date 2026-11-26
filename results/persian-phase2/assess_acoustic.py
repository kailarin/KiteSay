import argparse
import json
import re
from pathlib import Path

import torch

from audio_io import write_wav
from evaluate import Recognizer, row_result, summarize
from persian_runtime import apply_weights, load_start, mix_voice
from prepare import OUT, PersianFrontend, SR, save_json
from synthesize import phonemize, phonemize_with_pauses
from train import render


FRESH = (
    "امروز هوا آفتابی است، ولی عصر احتمال باران داریم.",
    "صدای برخورد قطره‌ها با شیشه را می‌شنوی؟",
    "پژوهشگران یافته‌های تازه را در اختیار دانشگاه گذاشتند.",
    "لطفاً پنجرهٔ آشپزخانه را باز بگذار تا هوا عوض شود.",
    "قرار بود چهارشنبه به بازار برویم، اما برنامه تغییر کرد.",
    "چترم را کنار در گذاشتم و یادم رفت آن را بردارم.",
    "کتابخانه امروز تا ساعت هشت شب باز است.",
    "مادربزرگم دربارهٔ روزهای کودکی‌اش برایمان قصه گفت.",
    "برای رسیدن به ایستگاه، از کدام مسیر باید برویم؟",
    "گلدان کوچک را از روی میز بردار و کنار پنجره بگذار.",
    "نانوا اولین نان تازه را به مشتری داد.",
    "پیش از آنکه چراغ خاموش شود، یادداشت را روی میز گذاشتم.",
    "اگر عجله داری، کلید را بردار و مستقیم به پارکینگ برو.",
    "زنگ تلفن به صدا درآمد، ولی کسی جواب نداد.",
    "در قطار کتاب خواندم و رسیدن به مقصد را حس نکردم.",
    "ژاله گفت که گزارش آزمایش هنوز کامل نشده است.",
    "قوری چای را از روی شعله برداشتم و روی سینی گذاشتم.",
    "می‌دانی چرا قطار امروز دیر رسید؟",
)

CHALLENGE = (
    "کلید اتاق را روی میز گذاشتم و پنجره را بستم.",
    "آیا بعد از ناهار به کتابخانه می‌روی؟",
    "چند دقیقه زیر درخت ایستادیم تا باران بند بیاید.",
    "به نانوایی رسیدم، اما نان تازه هنوز آماده نبود.",
    "پژوهشگر جوان گفت که نتیجهٔ آزمایش فردا مشخص می‌شود.",
    "گربه از پشت پنجره به گنجشک‌ها نگاه می‌کرد.",
    "وقتی از ایستگاه بیرون آمدم، خیابان خلوت بود.",
    "فنجان چای را برداشتم و کنار مادربزرگم نشستم.",
    "قبل از بیرون رفتن کرم ضد آفتاب بزن.",
    "کرم خاکی زیر برگ‌های خیس پنهان شده بود.",
    "برای رسیدن به کلاس، باید از پل عابر بگذریم.",
    "اگر زود رسیدی، همین‌جا منتظر من بمان.",
)

VOICE_HOLDOUT = (
    "بعد از یک شب بارانی، بوی خاک خیس همه جا پیچیده بود.",
    "پنجره را باز کردم و دیدم نور آفتاب روی گلدان افتاده است.",
    "از خودم پرسیدم چرا تا امروز به این منظره دقت نکرده بودم؟",
    "شیر را از یخچال برداشتم، چای را دم کردم و کنار پنجره نشستم.",
    "خواهرم گفت که اولین قطار صبح کمی دیرتر می‌رسد.",
    "چترم را برداشتم و به طرف ایستگاه راه افتادم.",
    "جعبه کوچک بود، اما کتاب اول به‌راحتی در آن جا شد.",
    "پزشک گفت این آزمایش باید پیش از صبحانه انجام شود.",
    "چرا کلید انباری را کنار در آشپزخانه گذاشتی؟",
    "ساعت نه و ربع است؛ تا آغاز برنامه فقط چند دقیقه مانده است.",
    "در کتابخانه دربارهٔ سفر به شیراز پژوهش می‌کردم.",
    "هنوز کسی نمی‌داند آن پرنده از کدام طرف به باغ آمد.",
    "پژوهشگر نتیجه را توضیح داد و بعد به پرسش دانشجویان پاسخ گفت.",
    "چند درخت گردو و یک سرو بلند کنار رودخانه دیده می‌شد.",
    "اگر هوا خوب باشد، فردا با هم به بازار می‌رویم.",
    "وقتی به خانه برگشتم، صدای باران دوباره از پشت شیشه می‌آمد.",
)


def run(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    folder = OUT / f"evaluation-{args.label}"
    folder.mkdir(exist_ok=True)
    existing = json.loads((OUT / "full.json").read_text(encoding="utf-8"))
    fixed = [r for r in existing if r["split"] in {"test", "novel"} and "frontend_error" not in r]
    assert len(fixed) == 58
    if args.challenge or args.voice_holdout:
        fixed = []
    frontend = PersianFrontend(args.assets, args.device)
    texts = VOICE_HOLDOUT if args.voice_holdout else CHALLENGE if args.challenge else FRESH
    fresh = [dict(phonemize(frontend, text), text=text, id=f"fresh-{i:02}", split="fresh", pilot="")
             for i, text in enumerate(texts, 1)]
    pause_rows = {}
    if args.preserve_pauses:
        for row in [*fixed, *fresh]:
            if "،" in row["text"] or "؛" in row["text"]:
                pause_rows[row["id"]] = {**row, **phonemize_with_pauses(frontend, row["text"])}
    del frontend
    training = json.loads((OUT / "scale-expanded.json").read_text(encoding="utf-8"))
    assert {r["normalized"] for r in fresh}.isdisjoint(r["normalized"] for r in training if r["split"] == "train")
    del training
    recognizer = Recognizer(args.assets / "asr", args.device)
    mixes = {name: (float(acoustic), float(prosody)) for name, acoustic, prosody in args.mix}
    if len(mixes) != len(args.mix) or mixes.keys() - {v[0] for v in args.variant}:
        raise ValueError("each voice mix must refer to a unique evaluation variant")
    voice_files = {name: Path(path) for name, path in args.voice_file}
    if len(voice_files) != len(args.voice_file) or voice_files.keys() - mixes.keys():
        raise ValueError("each voice file must refer to a unique voice mix")
    rates = {name: float(rate) for name, rate in args.rate}
    if (len(rates) != len(args.rate) or rates.keys() - {v[0] for v in args.variant}
            or any(not 0.5 <= rate <= 2.0 for rate in rates.values())):
        raise ValueError("invalid per-variant playback rate")
    if set(args.preserve_pauses) - {v[0] for v in args.variant}:
        raise ValueError("pause preservation requires an evaluation variant")
    groups = {}
    for name, source, checkpoint in args.variant:
        if name in groups or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"invalid or duplicate variant name: {name}")
        directory = folder / name
        directory.mkdir(exist_ok=True)
        model, voice, identity = load_start(args.assets, args.device, source)
        if checkpoint != "none":
            apply_weights(model, Path(checkpoint), identity)
        mix = mixes.get(name, (0.0, 0.0))
        voice = mix_voice(voice, args.assets, *mix, voice_files.get(name))
        speed = rates.get(name, args.speed)
        records = []
        for row in [*fixed, *fresh]:
            if name in args.preserve_pauses:
                row = pause_rows.get(row["id"], row)
            audio, runtime = render(model, voice, row, speed=speed)
            file = directory / f"{row['id']}.wav"
            decoded = write_wav(file, audio, SR)
            records.append(row_result(recognizer, row, name, decoded, runtime, file))
        del model, voice
        groups[name] = dict(source=source, checkpoint=checkpoint, speed=speed, voice_mix=mix,
                            preserve_pauses=name in args.preserve_pauses,
                            voice_file=str(voice_files[name]) if name in voice_files else None,
                            fresh=summarize([row for row in records if row["split"] == "fresh"], set())[name]["all"])
        if fixed:
            groups[name]["fixed"] = summarize([row for row in records if row["split"] != "fresh"], set())[name]["all"]
        save_json(directory / "recognition.json", records)
        save_json(folder / "metrics.json", groups)
        print(name, json.dumps(groups[name], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--label", required=True)
    parser.add_argument("--speed", type=float, default=1.0)
    text_set = parser.add_mutually_exclusive_group()
    text_set.add_argument("--challenge", action="store_true", help="use only the listening acceptance set")
    text_set.add_argument("--voice-holdout", action="store_true", help="use the separate voice confirmation set")
    parser.add_argument("--variant", action="append", nargs=3, required=True, metavar=("NAME", "SOURCE", "CHECKPOINT"))
    parser.add_argument("--mix", action="append", nargs=3, default=[], metavar=("NAME", "ACOUSTIC", "PROSODY"))
    parser.add_argument("--voice-file", action="append", nargs=2, default=[], metavar=("NAME", "PATH"))
    parser.add_argument("--rate", action="append", nargs=2, default=[], metavar=("NAME", "SPEED"))
    parser.add_argument("--preserve-pauses", action="append", default=[], metavar="NAME")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.label):
        parser.error("invalid evaluation label")
    if not 0.5 <= args.speed <= 2.0:
        parser.error("--speed must be between 0.5 and 2.0")
    run(args)
