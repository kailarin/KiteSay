#!/usr/bin/env python3
"""Download and inventory the Persian Pertsch and HamBam source archives."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import wave
import zipfile


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "data/external/spoken-persian"
PERTSCH = "https://sadar.uni-halle.de/bitstream/1914118/25"
HAMBAM = "https://fd-repo.uni-bamberg.de/api/records/v80bg-h0243/files"


@dataclass(frozen=True)
class Asset:
    path: str
    url: str
    size: int
    md5: str = ""


def hambam_file(directory, name, size, md5):
    return Asset(f"{directory}/{name}", f"{HAMBAM}/{name}/content", size, md5)


DATASETS = {
    "pertsch-persian": {
        "source": "https://sadar.uni-halle.de/handle/1914118/25",
        "raw_audio": "raw/persian.zip",
        "files": (
            Asset("raw/persian.zip", f"{PERTSCH}/2/persian.zip", 1_708_209_384),
            Asset("metadata/Pertsch-Corpus.pdf", f"{PERTSCH}/3/Pertsch%20Corpus.pdf", 93_117),
            Asset("metadata/README_SADAR.txt", f"{PERTSCH}/6/README_SADAR.txt", 44_075),
        ),
    },
    "hambam-v3": {
        "source": "https://fd-repo.uni-bamberg.de/records/v80bg-h0243",
        "raw_audio": "raw/hambam_wav.zip",
        "files": (
            hambam_file("raw", "hambam_wav.zip", 974_010_381, "e27dc68e868d66decae8b8d7385f39ae"),
            hambam_file("annotations", "hambam_annotations.zip", 2_566_053, "99609df7e0fdda95ce42be4909b6b39c"),
            hambam_file("metadata", "hambam_metadata.tsv", 4_553, "9d2b1597742fb822dba53d3fb007955c"),
            hambam_file("metadata", "hambam_corpus-description.pdf", 197_766, "f3cfae6ed48d1f5f76b306cb59f60ae2"),
            hambam_file("metadata", "LICENCE.txt", 321, "09a3f24abbe1894f6131917b8bf53b49"),
            hambam_file("metadata", "TABLE_OF_CONTENTS.txt", 1_221, "ec4f01f6059cb5b84f359732b579a489"),
        ),
    },
}

PERTSCH_TASKS = {
    "con": "spontaneous_conversation",
    "m(i)": "informal_voice_message",
    "m(f)": "formal_voice_message",
    "r(i)": "informal_reading",
    "r(f)": "formal_reading",
    "str": "autobiographical_storytelling",
    "pic": "picture_description",
}

HAMBAM_GENRES = {
    "oh": "oral_history",
    "ohd": "oral_history_dialogue",
    "ac": "academic_discourse",
    "acd": "academic_dialogue",
}


def verify(path, asset):
    size = path.stat().st_size
    if size != asset.size:
        raise ValueError(f"{path}: expected {asset.size:,} bytes, found {size:,}")
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False) if asset.md5 else None
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(block)
            if md5 is not None:
                md5.update(block)
    if md5 is not None and md5.hexdigest() != asset.md5:
        raise ValueError(f"{path}: publisher checksum mismatch")
    if asset.path.endswith(".zip") and not asset.md5:
        with zipfile.ZipFile(path) as archive:
            broken = archive.testzip()
        if broken is not None:
            raise ValueError(f"{path}: corrupt ZIP member {broken}")
    return sha256.hexdigest()


def download(folder, asset):
    final = folder / asset.path
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists():
        try:
            return verify(final, asset)
        except (ValueError, zipfile.BadZipFile):
            print(f"{asset.path}: replacing a damaged local copy after verification", flush=True)
    partial = final.with_name(final.name + ".part")
    command = [
        "curl", "--fail", "--location", "--show-error", "--progress-bar", "--proto", "=https",
        "--connect-timeout", "20", "--retry", "3", "--output", str(partial),
    ]
    size = partial.stat().st_size if partial.exists() else 0
    if 0 < size < asset.size:
        attempt = subprocess.run([*command, "--continue-at", "-", asset.url])
        if attempt.returncode in (33, 36):
            print(f"{asset.path}: server requires restarting this download", flush=True)
            subprocess.run([*command, asset.url], check=True)
        else:
            attempt.check_returncode()
    elif size != asset.size:
        subprocess.run([*command, asset.url], check=True)
    try:
        digest = verify(partial, asset)
    except (ValueError, zipfile.BadZipFile):
        if partial.stat().st_size >= asset.size:
            partial.unlink()
        raise
    partial.replace(final)
    return digest


def audio_inventory(path, dataset):
    totals = defaultdict(lambda: {"recordings": 0, "seconds": 0.0})
    for_review = []
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            member = Path(item.filename)
            if member.suffix.lower() != ".wav" or member.name.startswith("._"):
                continue
            if dataset == "pertsch-persian":
                task = member.stem.lower().rsplit("_", 1)[-1]
                group = PERTSCH_TASKS.get(task, "unclassified")
            else:
                name = member.stem.lower().removeprefix("hambam_")
                group = HAMBAM_GENRES.get(name.split("_", 1)[0], "unclassified")
            try:
                with archive.open(item) as audio, wave.open(audio, "rb") as wav:
                    seconds = wav.getnframes() / wav.getframerate()
            except (wave.Error, EOFError) as error:
                for_review.append({"file": item.filename, "reason": str(error)})
                continue
            totals[group]["recordings"] += 1
            totals[group]["seconds"] += seconds
    if not totals:
        raise ValueError(f"{path}: no readable WAV recordings")
    for group in totals.values():
        group["seconds"] = round(group["seconds"], 3)
    return {"recordings_by_publisher_category": dict(sorted(totals.items())), "wav_headers_to_review": for_review}


def write_source_manifest(folder, manifest):
    path = folder / "sources.json"
    pending = path.with_suffix(".json.part")
    pending.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="show the file list and sizes without downloading")
    args = parser.parse_args()
    if args.plan:
        total = 0
        for name, dataset in DATASETS.items():
            for asset in dataset["files"]:
                print(f"{DESTINATION / name / asset.path}  {asset.size:,} bytes")
                total += asset.size
        print(f"Total: {total:,} bytes")
        return 0
    if shutil.which("curl") is None:
        parser.error("curl is required")
    DESTINATION.mkdir(parents=True, exist_ok=True)
    try:
        with (DESTINATION / ".spoken-persian-download.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for name, dataset in DATASETS.items():
                folder = DESTINATION / name
                assets = []
                for asset in dataset["files"]:
                    print(f"{name}/{asset.path}", flush=True)
                    digest = download(folder, asset)
                    assets.append({"path": asset.path, "url": asset.url, "bytes": asset.size,
                                   "publisher_md5": asset.md5 or None, "sha256": digest})
                overview = audio_inventory(folder / dataset["raw_audio"], name)
                write_source_manifest(folder, {"source": dataset["source"], "license": "CC-BY-4.0",
                                               "files": assets, "inventory": overview})
                for group, info in overview["recordings_by_publisher_category"].items():
                    print(f"  {group}: {info['recordings']} recordings, {info['seconds'] / 60:.1f} minutes")
                if overview["wav_headers_to_review"]:
                    print(f"  WAV headers to review: {len(overview['wav_headers_to_review'])}")
    except BlockingIOError:
        parser.exit(1, "Another spoken Persian download is running.\n")
    except (OSError, ValueError, zipfile.BadZipFile, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Download failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
