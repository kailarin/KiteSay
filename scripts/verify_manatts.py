"""Check every downloaded ManaTTS parquet file against the SHA-256 published by Hugging Face.

    python verify_manatts.py            # verify what is present, list what is missing
    python verify_manatts.py --links    # also (re)write missing-links.txt with the URLs still needed
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

REPO = "MahtaFetrat/Mana-TTS"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/persian/manatts"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--links", action="store_true")
    args = ap.parse_args()
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/main/dataset?recursive=true"
    tree = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "verify"}), timeout=60))
    files = {Path(e["path"]).name: e for e in tree if e["type"] == "file"}
    good, bad, missing = 0, [], []
    for name, e in sorted(files.items()):
        path = DATA / "dataset" / name
        if not path.is_file():
            missing.append(name)
        elif path.stat().st_size != e["size"] or sha256(path) != e["lfs"]["oid"]:
            bad.append(name)
        else:
            good += 1
    print(f"expected {len(files)} | verified OK {good} | corrupt {len(bad)} | missing {len(missing)}")
    for name in bad:
        print("CORRUPT (delete and download again):", name)
    if args.links:
        todo = sorted(set(missing) | set(bad))
        links = [f"https://huggingface.co/datasets/{REPO}/resolve/main/dataset/{n}" for n in todo]
        (DATA / "missing-links.txt").write_text("\n".join(links) + "\n")
        print(f"wrote {len(links)} links to {DATA / 'missing-links.txt'}")


if __name__ == "__main__":
    main()
