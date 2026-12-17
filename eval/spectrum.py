"""Compare stationary lines at the duration-frame rate with their local surroundings."""
from pathlib import Path
import json
import sys

import numpy as np
import soundfile as sf
from scipy.signal import welch


def grid_excess(paths):
    spectra = []
    for path in paths:
        audio, rate = sf.read(path)
        if rate != 24000 or len(audio) < 12000:
            raise ValueError(path)
        _, power = welch(audio, rate, nperseg=12000)
        spectra.append(power)
    # 2 Hz bins, compare each 40 Hz line with offsets of +/- 6 Hz.
    db = 10*np.log10(np.maximum(np.mean(spectra, axis=0), 1e-16))
    grid = np.arange(1500, 5401, 20)
    return float(np.mean(db[grid] - (db[grid-3]+db[grid+3])/2))


def report(folder):
    rows = json.loads((folder/"scores.json").read_text())
    for seed in sorted({row["seed"] for row in rows}):
        group = [r for r in rows if r["seed"] == seed]
        if folder.parent.name == "dev":
            group = [r for r in group if r["id"].startswith("mana_")]
        paths = [folder/f"{r['id']}-{seed}.wav" if seed else
                 Path(__file__).resolve().parents[1]/f"data/prepared/manatts-24k/wavs/{r['id']}.wav"
                 for r in group]
        print(folder.name, seed, len(paths), round(grid_excess(paths), 3))


if __name__ == "__main__":
    for argument in sys.argv[1:]:
        report(Path(argument))
