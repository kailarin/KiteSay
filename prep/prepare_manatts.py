"""Turn ManaTTS parquet parts into a training-ready folder of 24 kHz WAV files plus a metadata table.

Steps per segment: filter by alignment quality and length, normalize the Persian text, trim edge silence,
resample 44.1 kHz -> 24 kHz, normalize loudness, write WAV. Audio is read in bounded row batches.

    python prepare_manatts.py --quality high            # strict transcripts (default)
    python prepare_manatts.py --quality high middle     # also keep MIDDLE alignment quality
"""

import argparse
import csv
import ctypes
import fcntl
import math
import os
import random
import re
import shutil
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pyarrow.parquet as pq
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
TARGET_SR = 24000
TARGET_RMS_DBFS = -23.0
PEAK_LIMIT = 0.97
MIN_SEC, MAX_SEC = 1.0, 12.0
DURATION_TOLERANCE = 0.015
AUDIO_BATCH_ROWS = 32

ARABIC_TO_PERSIAN = str.maketrans({"ي": "ی", "ك": "ک", "ۀ": "هٔ", "ة": "ه", "ؤ": "و"})
DIACRITICS = re.compile("[ً-ْٰـ]")  # tashkeel and tatweel
EASTERN_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩0123456789", "۰۱۲۳۴۵۶۷۸۹۰۱۲۳۴۵۶۷۸۹")


def normalize_text(text: str | None) -> str:
    if text is None:
        return ""
    text = text.translate(ARABIC_TO_PERSIAN)
    text = DIACRITICS.sub("", text)
    text = text.translate(EASTERN_DIGITS)
    text = re.sub(r"[‌]{2,}", "‌", text)
    return re.sub(r"\s+", " ", text).strip()


def trim_silence(x: np.ndarray, sr: int, pad_s: float = 0.12, floor_db: float = -45.0) -> np.ndarray:
    """Cut leading/trailing audio below floor_db (relative to peak), keeping a short pad."""
    frame = int(0.01 * sr)
    n = len(x) // frame
    if n < 3:
        return x
    env = np.sqrt((x[: n * frame].reshape(n, frame) ** 2).mean(axis=1)) + 1e-9
    db = 20 * np.log10(env / env.max())
    active = np.where(db > floor_db)[0]
    if len(active) == 0:
        return x
    start = max(0, (active[0] * frame) - int(pad_s * sr))
    end = min(len(x), ((active[-1] + 1) * frame) + int(pad_s * sr))
    return x[start:end]


def process(audio: np.ndarray, sr: int) -> np.ndarray | None:
    if sr < 100 or audio.ndim != 1 or audio.size == 0 or not np.isfinite(audio).all():
        return None
    if np.std(audio) < 1e-4:
        return None
    x = trim_silence(audio, sr)
    if sr != TARGET_SR:
        g = np.gcd(sr, TARGET_SR)
        x = resample_poly(x, TARGET_SR // g, sr // g)
    rms = float(np.sqrt(np.mean(x**2)))
    if rms < 1e-4:
        return None
    x = x * (10 ** (TARGET_RMS_DBFS / 20) / rms)
    peak = float(np.abs(x).max())
    if peak > PEAK_LIMIT:
        x = x * (PEAK_LIMIT / peak)
    return x


def write_wav(path: Path, x: np.ndarray) -> None:
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TARGET_SR)
        w.writeframes(pcm.tobytes())


META_COLUMNS = ["file name", "transcript", "duration", "match quality", "samplerate"]


def valid_duration(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and MIN_SEC <= value <= MAX_SEC


def valid_rate(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 100 and value % 1 == 0


def sample_candidates(parts, quality, excluded_articles, hours, seed):
    candidates = []
    for part in parts:
        meta = pq.read_table(part, columns=META_COLUMNS).to_pydict()
        for i, (name, text, duration, label, rate) in enumerate(zip(*(meta[key] for key in META_COLUMNS))):
            if not name:
                continue
            article, _, segment = Path(name).stem.partition("-")
            if not (article.isdecimal() and segment.isdecimal()) or article in excluded_articles:
                continue
            if label in quality and valid_duration(duration) and valid_rate(rate) and len(normalize_text(text)) >= 3:
                candidates.append((part, i, duration))
    random.Random(seed).shuffle(candidates)
    selection = {}
    seconds = 0.0
    for part, index, duration in candidates:
        selection.setdefault(part, set()).add(index)
        seconds += duration
        if seconds >= hours * 3600:
            return selection
    raise ValueError(f"only {seconds / 3600:.2f} eligible hours available")


def selected_audio(part, indices):
    wanted = iter(indices)
    index = next(wanted, None)
    start = 0
    with pq.ParquetFile(part) as parquet:
        for batch in parquet.iter_batches(batch_size=AUDIO_BATCH_ROWS, columns=["audio"]):
            end = start + batch.num_rows
            if index < end:
                audio = batch.column(0)
                offsets = audio.offsets.to_numpy()
                values = audio.values.to_numpy(zero_copy_only=False)
                while index < end:
                    offset, stop = offsets[index - start:index - start + 2]
                    yield index, values[offset:stop]
                    index = next(wanted, None)
                    if index is None:
                        return
            start = end


def exchange_paths(left, right):
    renameat2 = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if renameat2 is None:
        raise ValueError("atomic migration of an existing dataset needs Linux renameat2 support")
    renameat2.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    at_fdcwd, rename_exchange = -100, 2
    if renameat2(at_fdcwd, os.fsencode(left), at_fdcwd, os.fsencode(right), rename_exchange):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), right)


def publish_dataset(output, staged):
    if output.exists():
        if not output.is_dir():
            raise ValueError(f"dataset output is not a directory: {output}")
        for entry in output.iterdir():
            if entry.name in {"metadata.csv", "wavs", ".prepare.lock"}:
                continue
            destination = staged / entry.name
            if entry.is_dir() and not entry.is_symlink():
                shutil.copytree(entry, destination, symlinks=True, copy_function=os.link)
            else:
                os.link(entry, destination, follow_symlinks=False)

    token = uuid4().hex
    generation = output.with_name(f".{output.name}.generation-{token}")
    link = output.with_name(f".{output.name}.previous-{token}")
    try:
        staged.rename(generation)
        link.symlink_to(generation.name, target_is_directory=True)
        if not output.is_symlink() and output.is_dir():
            # On migration, the same switch keeps the previous directory at the link's old name.
            exchange_paths(link, output)
        else:
            link.replace(output)
    finally:
        if not output.is_symlink() or os.readlink(output) != generation.name:
            link.unlink(missing_ok=True)
            if generation.is_dir():
                shutil.rmtree(generation)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "data/persian/manatts/dataset")
    ap.add_argument("--out", type=Path, default=ROOT / "data/prepared/manatts-24k")
    ap.add_argument("--quality", nargs="+", default=["high"], choices=["high", "middle"])
    ap.add_argument("--limit", type=int, default=0, help="stop after N kept segments (testing)")
    ap.add_argument("--candidate-hours", type=float, help="sample this many hours before trimming, across all shards")
    ap.add_argument("--exclude-articles", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    if args.limit < 0:
        ap.error("--limit cannot be negative")
    parts = sorted(args.src.glob("*.parquet"))
    if not parts:
        ap.error(f"no Parquet files found in {args.src}")
    keep_quality = {q.upper() for q in args.quality}
    selection = None
    if args.candidate_hours is not None:
        if not np.isfinite(args.candidate_hours) or args.candidate_hours <= 0 or args.limit:
            ap.error("--candidate-hours must be positive and cannot be used with --limit")
        selection = sample_candidates(parts, keep_quality, set(args.exclude_articles), args.candidate_hours, args.seed)
    elif args.exclude_articles:
        ap.error("--exclude-articles requires --candidate-hours")
    output = args.out.absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.with_name(f".{output.name}.prepare.lock")
    with lock_path.open("a") as lock, TemporaryDirectory(dir=output.parent) as pending:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            prepare(parts, selection, keep_quality, args.limit, output, Path(pending))
        except ValueError as error:
            ap.error(str(error))


def prepare(parts, selection, keep_quality, limit, output, pending):
    dataset = pending / "dataset"
    wavs = dataset / "wavs"
    wavs.mkdir(parents=True)
    stats = dict.fromkeys(("seen", "kept", "reason_quality", "reason_length", "reason_text",
                           "reason_metadata", "reason_silent", "reason_audio_duration"), 0)
    kept_seconds = 0.0
    rows = []
    seen = set()
    for part in parts:
        if selection is not None and part not in selection:
            continue
        meta = pq.read_table(part, columns=META_COLUMNS).to_pydict()
        want = []
        for i in range(len(meta["duration"])):
            if selection is not None and i not in selection[part]:
                continue
            stats["seen"] += 1
            if meta["match quality"][i] not in keep_quality:
                stats["reason_quality"] += 1
            elif not valid_duration(meta["duration"][i]):
                stats["reason_length"] += 1
            elif len(normalize_text(meta["transcript"][i])) < 3:
                stats["reason_text"] += 1
            elif not meta["file name"][i] or not valid_rate(meta["samplerate"][i]):
                stats["reason_metadata"] += 1
            else:
                want.append(i)
        if not want:
            continue
        part_id = part.stem.split("_")[-1]
        for i, samples in selected_audio(part, want):
            rate = int(meta["samplerate"][i])
            if abs(len(samples) / rate - meta["duration"][i]) > DURATION_TOLERANCE:
                stats["reason_audio_duration"] += 1
                continue
            y = process(np.asarray(samples, dtype=np.float64), rate)
            if y is None:
                stats["reason_silent"] += 1
                continue
            utt = f"mana_{part_id}_{Path(meta['file name'][i]).stem}"
            if utt in seen:
                raise ValueError(f"duplicate utterance id: {utt}")
            seen.add(utt)
            write_wav(wavs / f"{utt}.wav", y)
            sec = len(y) / TARGET_SR
            kept_seconds += sec
            stats["kept"] += 1
            rows.append((utt, normalize_text(meta["transcript"][i]), round(sec, 3), meta["match quality"][i]))
            if limit and stats["kept"] >= limit:
                break
        if limit and stats["kept"] >= limit:
            break

    if not rows:
        raise ValueError(f"no audio passed validation: {stats}")
    manifest = dataset / "metadata.csv"
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="|")
        w.writerow(["id", "text", "seconds", "quality"])
        w.writerows(rows)
    publish_dataset(output, dataset)
    print({**stats, "hours_kept": round(kept_seconds / 3600, 2), "sample_rate": TARGET_SR})


if __name__ == "__main__":
    main()
