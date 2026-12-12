"""Package the pinned model files required by the public KiteSay narrator."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path("models/kitesay-open")
REFERENCE = Path("models/persian-reference/v0.2")
G2P_REVISION = "9587f1e7966e41eaa0c514453cff7fb89db3473e"
G2P_DESTINATION = ASSETS / "ava/cache/homo-ge2pe" / G2P_REVISION
WHEEL = "ava_tts-0.2.0-py3-none-any.whl"
G2P_FILES = (
    "added_tokens.json",
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer_config.json",
)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def copy_members(archive, members, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for name in members:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(name) as source, target.open("xb") as output:
            shutil.copyfileobj(source, output)


def archive_metadata(entry):
    entry.uid = entry.gid = entry.mtime = 0
    entry.uname = entry.gname = ""
    entry.mode = 0o644
    return entry


def package(args):
    lock = json.loads((ROOT / "bench/public-narrator-assets.json").read_text(encoding="utf-8"))
    profile = json.loads((ROOT / "bench/public-narrator.json").read_text(encoding="utf-8"))
    model_files = tuple(profile[key] for key in ("checkpoint", "voice_file", "accent_model", "timing_model"))
    if args.out.exists():
        raise ValueError(f"archive already exists: {args.out}")
    with TemporaryDirectory() as temporary:
        stage = Path(temporary)
        for collection, base in (("ava", args.ava), ("ge2pe", args.ge2pe), ("kitesay", args.project)):
            for name, checksum in lock[collection].items():
                if digest(base / name) != checksum:
                    raise ValueError(f"unexpected {collection} file: {name}")
        staged = {
            REFERENCE / name: args.ava / name for name in ("config.json", "model.pth", "voice.pt")
        }
        staged[ASSETS / "base/config.json"] = args.ava / "config.json"
        staged[ASSETS / "ava/pronunciations.json"] = args.ava / "pronunciations.json"
        staged.update({Path(name): args.project / name for name in model_files})
        staged[ASSETS / "licenses/KiteSay-LICENSE"] = ROOT / "LICENSE"
        for name in ("LICENSE", "NOTICE.md", "CITATIONS.md"):
            staged[ASSETS / "licenses/Ava-82M" / name] = args.ava / name
        for name in ("LICENSES/LICENSE.txt", "LICENSES/apache-2.0.md", "NOTICE.md"):
            staged[ASSETS / "licenses/Homo-GE2PE" / name] = args.ge2pe / name
        with ZipFile(args.ava / WHEEL) as wheel:
            members = sorted(name for name in wheel.namelist()
                             if name.startswith("ava_tts/") and name.endswith(".py"))
            if not members:
                raise ValueError("the Ava wheel contains no Python package")
            copy_members(wheel, members, stage / ASSETS / "ava/package")
        with ZipFile(args.ge2pe / "homo-ge2pe.zip") as archive:
            copy_members(archive, G2P_FILES, stage / G2P_DESTINATION)
        (stage / G2P_DESTINATION / ".complete").write_text(".\n", encoding="utf-8")
        staged.update({path.relative_to(stage): path for path in stage.rglob("*") if path.is_file()})
        manifest = stage / "SHA256SUMS"
        manifest.write_text("".join(f"{digest(path)}  {name.as_posix()}\n" for name, path in sorted(staged.items())),
                            encoding="utf-8")
        staged[ASSETS / "SHA256SUMS"] = manifest
        output = args.out.resolve()
        archive_path = stage / output.name
        with tarfile.open(archive_path, "x:gz", compresslevel=3) as archive:
            for name, path in sorted(staged.items()):
                archive.add(path.resolve(), arcname=name.as_posix(), filter=archive_metadata)
        with output.open("xb") as destination, archive_path.open("rb") as source:
            shutil.copyfileobj(source, destination)
    return digest(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="project with the trained narrator files")
    parser.add_argument("--ava", type=Path, required=True, help="pinned Ava model, wheel and license files")
    parser.add_argument("--ge2pe", type=Path, required=True, help="pinned Homo-GE2PE model archive and license files")
    parser.add_argument("--out", type=Path, required=True, help="new .tar.gz archive")
    args = parser.parse_args()
    try:
        print(f"{package(args)}  {args.out.name}")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
