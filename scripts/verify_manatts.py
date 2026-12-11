"""Check every downloaded ManaTTS parquet file against the SHA-256 published by Hugging Face.

    python verify_manatts.py            # verify what is present, list what is missing
    python verify_manatts.py --links    # also (re)write missing-links.txt with the URLs still needed
"""

import argparse
import hashlib
import json
import re
import urllib.request
from urllib.parse import quote
from pathlib import Path

REPO = "MahtaFetrat/Mana-TTS"
REVISION = "698f7f7bfe7a8fc665e9c4c0ca9eea7e0d49f64f"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/persian/manatts"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--links", action="store_true")
    ap.add_argument("--repair-list", type=Path, help="write paths of missing or corrupt dataset files")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--revision", default=REVISION)
    args = ap.parse_args()
    revision = quote(args.revision, safe="")
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{revision}/dataset"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "verify"}), timeout=60) as stream:
        tree = json.load(stream)
    files = {Path(entry["path"]).name: entry for entry in tree
             if entry["type"] == "file" and Path(entry["path"]).suffix == ".parquet"}
    if not files:
        ap.error("the dataset revision did not list any Parquet files")
    good, bad, missing = 0, [], []
    for name, e in sorted(files.items()):
        path = args.data / "dataset" / name
        expected = e.get("lfs", {}).get("oid", "")
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            ap.error(f"no SHA-256 was published for {name}")
        if not path.is_file():
            missing.append(name)
        elif path.stat().st_size != e["size"] or sha256(path) != expected:
            bad.append(name)
        else:
            good += 1
    print(f"expected {len(files)} | verified OK {good} | corrupt {len(bad)} | missing {len(missing)}")
    for name in bad:
        print("CORRUPT:", name)
    for name in missing:
        print("MISSING:", name)
    if args.repair_list:
        args.repair_list.write_text("".join(f"dataset/{name}\n" for name in sorted(set(bad + missing))),
                                    encoding="utf-8")
    if args.links:
        todo = sorted(set(missing) | set(bad))
        links = [f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/dataset/{quote(name)}" for name in todo]
        args.data.mkdir(parents=True, exist_ok=True)
        path = args.data / "missing-links.txt"
        path.write_text("".join(f"{link}\n" for link in links), encoding="utf-8")
        print(f"wrote {len(links)} links to {path}")
    return int(bool(bad or missing))


if __name__ == "__main__":
    raise SystemExit(main())
