import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import find_peaks, resample_poly

from audio_io import playback_gain, write_wav
from evaluate import Recognizer, row_result, summarize
from learned_delivery import load_accent
from learned_timing import load_timing
from persian_runtime import apply_weights, load_start, mix_voice
from prepare import OUT, PersianFrontend, SR, save_json
from prosody import join_utterances, render_expressive
from synthesize import phonemize_for_delivery


CALIBRATION = (
    ("question", "قرار فردا هنوز سر جایش است؟"),
    ("wh-question", "چرا امروز قطار دیر رسید؟"),
    ("surprise", "وای، بالاخره برگشتی!"),
    ("anger", "این بار خیلی روشن می‌گویم، بدون اجازه وارد اتاق نشو!"),
    ("joy", "خبر خوبی دارم، بالاخره در آزمون قبول شدم!"),
    ("sadness", "دلم برای آن روزها تنگ شده است."),
    ("calm", "عجله نکن، وقت داریم که از اول شروع کنیم."),
    ("fear", "صبر کن، دوباره صدای قدم می‌آید."),
    ("emphasis", "این بخش را تا آخر با دقت گوش کن!"),
    ("hesitation", "راستش، نمی‌دانم همین حالا بگویم یا کمی صبر کنم."),
    ("conversational", "دیروز رفتم کتابخانه و دو کتاب تازه گرفتم."),
)

HOLDOUT = (
    ("question", "بسته تا قبل از ظهر به دست ما می‌رسد؟"),
    ("wh-question", "کدام پنجره را پیش از رفتن باید ببندم؟"),
    ("surprise", "باورم نمی‌شود، این را خودت ساخته‌ای؟!"),
    ("anger", "گفتم این پرونده را از روی میز من برندار!"),
    ("joy", "چه عالی، امسال هم می‌توانیم با هم سفر کنیم!"),
    ("sadness", "فکر نمی‌کردم این آخرین دیدارمان باشد."),
    ("calm", "آرام باش، من همین‌جا کنارت می‌مانم."),
    ("fear", "چراغ را خاموش نکن، انگار کسی پشت در ایستاده است."),
    ("emphasis", "این بار قبل از حرکت، حتماً در را قفل کن!"),
    ("hesitation", "شاید بهتر باشد اول حرف او را بشنویم."),
    ("conversational", "وقتی به خانه رسیدم، چای هنوز روی میز بود."),
    ("neutral", "درخت کنار خانه امسال زودتر از همیشه شکوفه داد."),
)

SPOKEN = (
    ("question", "یعنی فردا هم میای دنبالم؟"),
    ("wh-question", "چرا زودتر بهم نگفتی؟"),
    ("surprise", "وای، جدی میگی؟ خودت پیداش کردی؟!"),
    ("anger", "گفتم دست نزن! چرا دوباره بازش کردی؟"),
    ("joy", "چه خوب شد اومدی! کلی حرف دارم برات."),
    ("sadness", "کاش یه بار دیگه می‌دیدمش."),
    ("calm", "اشکالی نداره، با هم درستش می‌کنیم."),
    ("fear", "چراغ رو روشن کن، از پشت در یه صدایی اومد."),
    ("emphasis", "قبل از رفتن حتماً کلید رو بردار."),
    ("hesitation", "نمی‌دونم، شاید بهتر باشه یه کم صبر کنیم."),
    ("conversational", "راستی، برات یه چای هم ریختم."),
)

RHYTHM_HOLDOUT = (
    ("conversational", "کوله‌ام رو گذاشتم کنار در و رفتم برای خودم چای بریزم."),
    ("question", "می‌تونی تا عصر این کتاب رو بهم برسونی؟"),
    ("surprise", "جدی؟ فکر نمی‌کردم به این زودی برگردی!"),
    ("anger", "گفتم چراغ رو خاموش نکن، هنوز دارم می‌خونم!"),
    ("calm", "باشه، اول آروم بشین تا با هم حرف بزنیم."),
    ("joy", "باورت میشه؟ بالاخره کارمون تموم شد!"),
    ("hesitation", "راستش، هنوز نمی‌دونم چه جوابی بهش بدم."),
    ("wh-question", "چرا این کلید رو گذاشتی پشت گلدون؟"),
    ("sadness", "کاش چند دقیقه بیشتر همون‌جا پیشش می‌موندم."),
    ("conversational", "از کنار حیاط رد شدم، صدای آب می‌اومد."),
    ("emphasis", "قبل از اینکه راه بیفتی، حتماً آدرس رو دوباره نگاه کن."),
    ("conversational", "روزای تعطیل معمولاً دیرتر صبحونه می‌خوریم."),
)

BOUNDARY_HOLDOUT = (
    ("hesitation", "راستش، یادم نیست آخرین بار کجا دیدمش."),
    ("calm", "باشه، یه کم صبر می‌کنم تا کارت تموم بشه."),
    ("surprise", "وای، تو هم این عکس قدیمی رو داری؟"),
    ("conversational", "ببین، می‌تونی اون دفتر روی میز رو بهم بدی؟"),
    ("question", "جدی، می‌خوای فردا با ما بیای بیرون؟"),
    ("calm", "آرام باش، دوباره از اول امتحان می‌کنیم."),
    ("hesitation", "نمی‌دونم، فکر کنم اتوبوس هنوز نرسیده."),
    ("conversational", "از توی حیاط یه صدایی می‌اومد ولی کسی اونجا نبود."),
    ("anger", "خواهش کردم برگه‌ها رو روی همین میز بذاری!"),
    ("emphasis", "اول کتاب رو بردار، بعد چراغ اتاق رو خاموش کن."),
)


def pitch_summary(audio):
    signal = resample_poly(audio, 1, 2)
    rate = SR // 2
    frame = round(rate * .04)
    hop = round(rate * .0125)
    lo, hi = round(rate / 420), round(rate / 65)
    ffts = next_fast_len(2 * frame - 1)
    pitches = []
    threshold = max(.008, float(np.max(np.abs(signal))) * .045)
    for start in range(0, len(signal) - frame, hop):
        sample = signal[start:start + frame].astype(np.float64)
        sample -= sample.mean()
        if np.sqrt(np.mean(sample**2)) < threshold:
            continue
        corr = irfft(np.abs(rfft(sample, ffts))**2, ffts)[:hi+1]
        energy = np.r_[0., np.cumsum(sample**2)]
        lags = np.arange(hi+1)
        norm = np.sqrt(energy[frame-lags] * (energy[frame] - energy[lags])).clip(1e-8)
        curve = corr / norm
        peaks = find_peaks(curve[lo:])[0] + lo
        if not len(peaks) or curve[peaks].max() < .68:
            continue
        good = peaks[curve[peaks] >= .90 * curve[peaks].max()]
        pitches.append(rate / int(good[0]))
    if len(pitches) < 8:
        return {"voiced_frames": len(pitches)}
    x = np.asarray(pitches)
    tail = max(3, len(x) // 5)
    return dict(voiced_frames=len(x), median_hz=float(np.median(x)),
                range_st=float(12 * np.log2(np.percentile(x, 90)/np.percentile(x, 10))),
                end_to_middle_st=float(12 * np.log2(np.median(x[-tail:])/np.median(x[len(x)//3:2*len(x)//3]))))


def run(args):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    model, voice, identity = load_start(args.assets, args.device, profile["source"])
    apply_weights(model, Path(profile["checkpoint"]), identity)
    voice = mix_voice(voice, args.assets, *profile["voice_mix"], voice_file=profile.get("voice_file"))
    accent = load_accent(args.accent_model, args.device) if args.accent_model else None
    timing = load_timing(args.timing_model, args.device) if args.timing_model else None
    frontend = PersianFrontend(args.assets, args.device)
    cases = HOLDOUT if args.holdout else CALIBRATION
    if args.spoken_lines:
        cases = SPOKEN
    if args.rhythm_holdout:
        cases = RHYTHM_HOLDOUT
    if args.boundary_holdout:
        cases = BOUNDARY_HOLDOUT
    if args.same_text:
        cases = tuple((style, args.same_text) for style in
                      ("neutral", "question", "surprise", "anger", "joy", "sadness", "calm"))
    rows = [dict(phonemize_for_delivery(frontend, text, preserve_pauses=True, register=args.register), text=text, style=style,
                 id=f"line-{i:02}", split="fresh", pilot="") for i, (style, text) in enumerate(cases, 1)]
    del frontend
    recognizer = Recognizer(args.assets / "asr", args.device)
    folder = OUT / f"evaluation-{args.label}"
    folder.mkdir(exist_ok=True)
    results = {}
    for intensity in args.intensities:
        group = f"intensity-{intensity:g}"
        output = folder / group
        output.mkdir(exist_ok=True)
        records = []
        parts = []
        for row in rows:
            audio, stats = render_expressive(model, voice, row, style=row["style"], speed=profile["speed"],
                                             intensity=intensity, delivery=args.delivery, accent=accent,
                                             accent_strength=args.accent_strength, timing=timing,
                                             timing_strength=args.timing_strength, register=args.register)
            path = output / f"{row['id']}.wav"
            decoded = write_wav(path, audio * playback_gain(audio), SR)
            result = row_result(recognizer, row, group, decoded, stats, path)
            result.update(style=row["style"], acoustic_pitch=pitch_summary(decoded))
            records.append(result)
            parts.append((decoded, row["style"] if intensity else "neutral"))
        write_wav(output / "sequence.wav", join_utterances(parts, delivery=args.delivery), SR)
        results[group] = summarize(records, set())[group]["all"]
        save_json(output / "recognition.json", records)
        save_json(folder / "metrics.json", results)
        print(group, results[group], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--device", default="cuda")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--holdout", action="store_true")
    inputs.add_argument("--same-text", help="compare multiple styles with identical wording")
    inputs.add_argument("--spoken-lines", action="store_true", help="use a separate set of informal utterances")
    inputs.add_argument("--rhythm-holdout", action="store_true", help="use the unseen timing confirmation set")
    inputs.add_argument("--boundary-holdout", action="store_true", help="use the held-out short-phrase boundary set")
    parser.add_argument("--delivery", choices=("classic", "dialogue"), default="classic")
    parser.add_argument("--register", choices=("verbatim", "colloquial", "colloquial-clear"), default="verbatim")
    parser.add_argument("--accent-model", type=Path)
    parser.add_argument("--accent-strength", type=float, default=.5)
    parser.add_argument("--timing-model", type=Path)
    parser.add_argument("--timing-strength", type=float, default=.7)
    parser.add_argument("--intensities", nargs="+", type=float, required=True)
    options = parser.parse_args()
    if not all(0 <= strength <= 1.5 for strength in options.intensities):
        parser.error("intensities must be in the range 0 to 1.5")
    if not 0 <= options.accent_strength <= 1:
        parser.error("accent strength must be between zero and one")
    if not 0 <= options.timing_strength <= 1:
        parser.error("timing strength must be between zero and one")
    run(options)
