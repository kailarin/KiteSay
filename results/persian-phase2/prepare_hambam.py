"""Build a local reference from the HamBam v3 ELAN utterances and EZ glosses."""
import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from math import gcd
from pathlib import Path
import unicodedata
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from audio_io import write_wav
from prepare import SR, save_json
from train import digest

SOURCE = "Haig & Rasekh-Mahand (eds.), HamBam 3.0, https://doi.org/10.48564/unibafd-v80bg-h0243"
LETTERS = dict(zip("aâgyqjčšžrɁʕ", "æɒɡjɣʤʧʃʒɾʔʔ", strict=True))
ALPHABET = set("aeoiubdfhklmnpstvxzʔ ") | LETTERS.keys()


def normalize(text):
    return unicodedata.normalize("NFC", text or "").strip()


def ezafe(spoken, words):
    """Require a unique exact surface token and a matching suffix in both tiers."""
    tokens = spoken.split()
    positions = {}
    for word, gloss in words:
        if not gloss.endswith("=EZ") or not word.endswith(("=e", "=ye")):
            continue
        token = word.replace("=", "").replace("-", "")
        if tokens.count(token) != 1:
            continue
        end = sum(map(len, tokens[:tokens.index(token)+1]))
        positions[end-1] = word.rsplit("=", 1)[1]
    return sorted(positions.items())


def annotations(data):
    root = ElementTree.fromstring(data)
    times = {n.get("TIME_SLOT_ID"): int(n.get("TIME_VALUE")) for n in root.findall("TIME_ORDER/TIME_SLOT")}

    def tier(name):
        return root.findall(f'TIER[@TIER_ID="{name}"]/ANNOTATION/*')

    def text(n):
        return normalize(n.findtext("ANNOTATION_VALUE"))

    gloss = {n.get("ANNOTATION_REF"): text(n) for n in tier("gloss")}
    words = defaultdict(list)
    for n in tier("grammatical_words"):
        words[n.get("ANNOTATION_REF")].append((text(n), gloss.get(n.get("ANNOTATION_ID"), "")))
    actual = {n.get("ANNOTATION_REF"): n for n in tier("utterance")}
    for n in tier("utterance_id"):
        ref = actual.get(n.get("ANNOTATION_ID"))
        spoken = text(ref) if ref is not None else ""
        tags = words[ref.get("ANNOTATION_ID")] if ref is not None else []
        yield dict(id=text(n), start=times[n.get("TIME_SLOT_REF1")], end=times[n.get("TIME_SLOT_REF2")],
                   spoken=spoken, ezafe=ezafe(spoken, tags), tagged=sum(g.endswith("=EZ") for _, g in tags))


def build(folder, out):
    source = json.loads((folder / "sources.json").read_text())
    for entry in source["files"]:
        if digest(folder / entry["path"]) != entry["sha256"]:
            raise ValueError(entry["path"])
    metadata = list(csv.DictReader((folder / "metadata/hambam_metadata.tsv").read_text().splitlines(),
                                   delimiter="\t"))
    out.mkdir(parents=True, exist_ok=False)
    rows, rejected, texts, waves = [], [], set(), set()
    with ZipFile(folder / "annotations/hambam_annotations.zip") as labels, ZipFile(folder / "raw/hambam_wav.zip") as audio:
        for part in metadata:
            key = part["file_name"]
            name = "hambam_" + key
            signal, rate = sf.read(BytesIO(audio.read(name + ".wav")), dtype="float32", always_2d=True)
            signal = signal.mean(axis=1)
            g = gcd(SR, rate)
            for r in annotations(labels.read("eaf/" + name + ".eaf")):
                s = r["spoken"].rstrip("?").strip()
                a, b = [round(r[k] * rate / 1000) for k in ("start", "end")]
                compact = s.replace(" ", "")
                reason = None
                if key.startswith(("acd_", "ohd_")):
                    reason = "dialogue"
                elif not 0 <= a < b <= len(signal):
                    reason = "time"
                elif not 1 <= (b-a)/rate <= 7 or len(compact) < 8:
                    reason = "length"
                elif set(s) - ALPHABET:
                    reason = "unclear_transcription"
                elif compact in texts:
                    reason = "duplicate_text"
                elif np.std(signal[a:b]) < .001 or np.mean(np.abs(signal[a:b]) >= .9999) > .001:
                    reason = "quiet_or_clipped"
                if reason:
                    rejected.append([r["id"], reason])
                    continue
                pcm = resample_poly(signal[a:b], SR//g, rate//g)
                pcm *= min(1., .98/np.max(np.abs(pcm)))
                fingerprint = sha256(np.rint(pcm*32768).astype("<i2").tobytes()).hexdigest()
                if fingerprint in waves:
                    rejected.append([r["id"], "duplicate_wave"])
                    continue
                texts.add(compact)
                waves.add(fingerprint)
                path = Path("audio") / f"{len(rows):05}.wav"
                write_wav(out / path, pcm, SR)
                rows.append(dict(**r, ipa=s.translate(str.maketrans(LETTERS)), recording=key,
                                 split={"female": "development", "male": "test"}[part["speaker_gender"].strip()],
                                 wav=str(path), sha256=digest(out / path), samples=len(pcm)))
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate utterance")
    stats = dict(accepted=len(rows), rejected=Counter(v for _, v in rejected),
                 recordings=len({r["recording"] for r in rows}), seconds=sum(r["samples"] for r in rows)/SR,
                 split=Counter(r["split"] for r in rows), tagged=sum(r["tagged"] for r in rows),
                 mapped=Counter(t for r in rows for _, t in r["ezafe"]))
    save_json(out / "reference.json", dict(source=SOURCE, license="https://creativecommons.org/licenses/by/4.0/",
              changes="Selected monologues, mono 24 kHz excerpts, transliteration, matched EZ suffixes",
              files=source["files"], stats=stats, rejected=rejected, rows=rows))
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    build(**vars(parser.parse_args()))
