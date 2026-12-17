"""Create a loudness-matched listening pack from audited local recordings."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from audio_io import read_audio, write_wav
from prepare import SR, save_json
from train import digest


def build(destination, folders, *, versions=None):
    import pyloudnorm
    meter = pyloudnorm.Meter(SR)
    versions = versions or {"current":"صدای پیش‌فرض", "before":"قبل، بازنمونه‌برداری قبلی",
                "after":"بعد، آموزش با ضبط انسانی"}
    if tuple(versions) != ("current","before","after") or len(folders) != 3:
        raise ValueError("expected default, before and after in order")
    texts = json.loads((destination/"texts.json").read_text())
    sources = [json.loads((folder/"report.json").read_text()) for folder in folders]
    for field in ("profile_sha256", "cases_sha256", "references_sha256"):
        if len({item[field] for item in sources}) != 1:
            raise ValueError("mismatched "+field)
    if any([r["text"] for r in item["records"]] != texts for item in sources):
        raise ValueError("different listening texts")
    output = destination/"listen"
    output.mkdir()
    data = []
    for i, text in enumerate(texts):
        originals, levels, limits = [], [], []
        for folder, report in zip(folders, sources, strict=True):
            ref = report["records"][i]["audio"]
            path = folder/ref["wav"]
            if digest(path) != ref["wav_sha256"]:
                raise ValueError(path)
            audio = read_audio(path, SR).astype(float)
            level = meter.integrated_loudness(audio)
            peak = np.max(abs(resample_poly(audio, 4, 1)))
            originals.append(audio)
            levels.append(level)
            limits.append(level + 20*np.log10(.92/peak))
        target = min(-17., *limits)
        group = {}
        for key, audio, level in zip(versions, originals, levels, strict=True):
            path = output/f"{i+1:02d}-{key}.wav"
            gain_db = target-level
            # Absolute loudness gating can change the selected windows after gain.
            for _ in range(5):
                stored = write_wav(path, audio*10**(gain_db/20), SR)
                actual = meter.integrated_loudness(stored)
                if abs(target-actual) <= .01:
                    break
                gain_db += target-actual
            peak = np.max(abs(resample_poly(stored, 4, 1)))
            if not np.isfinite(actual) or abs(target-actual) > .01 or peak > .93 or sf.info(path).subtype != "PCM_16":
                raise ValueError(path)
            group[key] = dict(source_lufs=level, lufs=float(actual), peak=float(peak), sha256=digest(path))
        if len({r["sha256"] for r in group.values()}) != len(versions):
            raise ValueError("identical files")
        data.append(dict(text=text, files=group))
    save_json(destination/"versions.json", versions)
    save_json(destination/"levels.json", data)
    with ZipFile(destination/"listen.zip", "x", ZIP_DEFLATED) as bundle:
        for path in sorted(output.glob("*.wav")):
            bundle.write(path, path.relative_to(destination))
        for name in ("versions.json","texts.json"):
            bundle.write(destination/name, name)
    with ZipFile(destination/"listen.zip") as bundle:
        if bundle.testzip() or len(bundle.namelist()) != len(texts)*len(versions)+2:
            raise ValueError("invalid listening archive")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("folders", type=Path, nargs=3, metavar="REPORT_DIR")
    args = parser.parse_args()
    build(args.destination, args.folders)
