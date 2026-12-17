"""Audit 25 ms repetition at native and paired playback levels, retaining all raw flags."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt

SR = 24000
WINDOW = 1440
HOP = 240
MID = butter(4, [900, 2400], fs=SR, btype="bandpass", output="sos")
LOW = butter(4, 900, fs=SR, output="sos")


def harmonic_evidence(low, mid):
    # The speaking pitch can complete several cycles in 25 ms. Report a shorter
    # period independently; do not delete a flag based on this heuristic.
    spectrum = np.abs(np.fft.rfft(low*np.hanning(len(low)), SR))
    pitch = int(np.argmax(spectrum[85:361])) + 85
    lag = round(SR/pitch)
    left, right = mid[:-lag], mid[lag:]
    rho = float(left @ right / max(1e-12, np.linalg.norm(left)*np.linalg.norm(right)))
    return dict(pitch_hz=pitch, pitch_period_correlation=rho,
                near_integer_cycles=abs(pitch/40-round(pitch/40)) <= .10)


def periodicity(x):
    if x.ndim != 1 or len(x) < WINDOW or not np.isfinite(x).all():
        raise ValueError("expected mono speech covering at least 60 ms")
    x = x.astype(np.float64)
    mid = sosfiltfilt(MID, x)
    low = sosfiltfilt(LOW, x)
    starts = np.arange(0, len(x)-WINDOW+1, HOP)

    def sums(x, count):
        total = np.r_[0., np.cumsum(x)]
        return total[starts+count]-total[starts]

    def correlation(delay):
        left, right = mid[:-delay], mid[delay:]
        n = WINDOW-delay
        norm = np.sqrt(np.maximum(0, sums(left*left, n)*sums(right*right, n)))
        return sums(left*right, n)/np.maximum(1e-12, norm)

    rho = correlation(600)
    nearby = np.maximum(correlation(576), correlation(624))
    power = 10*np.log10(np.maximum(sums(mid*mid, WINDOW)/WINDOW, 1e-16))
    bass = 10*np.log10(np.maximum(sums(uniform_filter1d(low*low, HOP), WINDOW)/WINDOW, 1e-16))
    flagged = (power > -50) & (rho > .6) & (rho > nearby+.25) & (bass < power+6)
    windows = []
    for i in np.flatnonzero(flagged):
        start = int(starts[i])
        region = slice(start, start+WINDOW)
        windows.append(dict(start_ms=start//24, grid_correlation=float(rho[i]),
                            **harmonic_evidence(low[region], mid[region])))
    return dict(windows=len(starts), hits=len(windows), flagged=windows)


def compare(before, after):
    import pyloudnorm
    meter = pyloudnorm.Meter(SR)
    reports = [json.loads((folder/"report.json").read_text()) for folder in (before, after)]
    for name in ("cases_sha256", "references_sha256", "profile_sha256", "asr", "scoring_version"):
        if reports[0][name] != reports[1][name]:
            raise ValueError(name)
    result = {}
    for old, new in zip(*(r["records"] for r in reports), strict=True):
        if any(old[k] != new[k] for k in ("key", "ipa", "text")):
            raise ValueError("different realizations")
        audios, levels = [], []
        for row, folder in ((old,before), (new,after)):
            path = folder/row["audio"]["wav"]
            if sha256(path.read_bytes()).hexdigest() != row["audio"]["wav_sha256"]:
                raise ValueError(path)
            x, sr = sf.read(path)
            if sr != SR or x.ndim != 1 or not np.isfinite(x).all() or np.std(x) < 1e-5:
                raise ValueError(path)
            audios.append(x)
            levels.append(meter.integrated_loudness(x))
        target = min(-23., *(level+20*np.log10(.93/np.max(abs(x))) for level,x in zip(levels,audios)))
        pair = {}
        for key, x, level in zip(("before","after"),audios,levels):
            adjusted = x
            for _ in range(5):
                adjusted = adjusted*10**((target-meter.integrated_loudness(adjusted))/20)
                if abs(meter.integrated_loudness(adjusted)-target) < .01:
                    break
            if abs(meter.integrated_loudness(adjusted)-target) >= .01 or abs(adjusted).max() >= 1:
                raise ValueError("cannot match playback level")
            pair[key] = dict(original=periodicity(x), matched=periodicity(adjusted),
                             lufs=float(level), seconds=len(x)/SR, peak=float(abs(x).max()))
        result[old["key"]] = pair
    summary = {}
    for key in ("before", "after"):
        for mode in ("original", "matched"):
            cases = [pair[key][mode] for pair in result.values()]
            summary[key+"_"+mode] = dict(flagged=sum(c["hits"] > 0 for c in cases),
                                          hits=sum(c["hits"] for c in cases),
                                          windows=sum(c["windows"] for c in cases))
    return dict(summary=summary, records=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = compare(args.before, args.after)
    print(result["summary"])
    args.out.write_text(json.dumps(result, indent=2))
