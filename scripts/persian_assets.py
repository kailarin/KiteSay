"""Transfer and verify the local assets for the selected Persian narrator."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile, TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
PROFILE = "results/persian-phase2/evaluation-selected-voice-confirmation/voice-one.json"
PROFILE_FILES = ("checkpoint", "voice_file", "accent_model", "timing_model")
ASSET_DIRS = ("base", "ava", "align", "asr")
PROJECT_DIRS = (
    "models/persian-reference/v0.2",
    "models/multilingual",
    "models/piper/vits-piper-en_US-lessac-medium/espeak-ng-data",
)
MANIFEST = "manifest.json"
REQUIREMENTS = "bench/persian-assets-required.json"
PHASE1_ASSETS = "bench/persian-phase1-assets.json"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require_assets(repo, profile, files):
    required = set(json.loads((repo / REQUIREMENTS).read_text(encoding="utf-8")))
    required.update(phase1_assets(repo))
    required.update(f"project/{profile[key]}" for key in (*PROFILE_FILES, "foreign_voices"))
    required.update(("assets/base/kokoro-v1_0.pth", "assets/base/af_heart.pt", "assets/base/config.json",
                     "assets/ava/pronunciations.json"))
    missing = sorted(required.difference(files))
    if missing:
        raise ValueError(f"bundle is missing {len(missing)} required narrator assets: {', '.join(missing[:8])}")
    return required


def phase1_assets(repo):
    return json.loads((repo / PHASE1_ASSETS).read_text(encoding="utf-8"))


def verify_phase1_assets(repo, fingerprints):
    for name, expected in phase1_assets(repo).items():
        if fingerprints.get(name) != expected:
            raise ValueError(f"frozen phase-one content differs: {name}")


def entries(repo, assets):
    profile = json.loads((repo / PROFILE).read_text(encoding="utf-8"))
    for prefix, directory, names in (
        ("assets", assets, ASSET_DIRS),
        ("project", repo, (*PROJECT_DIRS, *(profile[key] for key in PROFILE_FILES))),
    ):
        for name in names:
            path = directory / name
            if path.is_file():
                yield f"{prefix}/{name}", path
                continue
            files = sorted(file for file in path.rglob("*") if file.is_file() and "__pycache__" not in file.parts)
            if not files:
                raise ValueError(f"missing narrator assets: {path}")
            for file in files:
                yield f"{prefix}/{file.relative_to(directory).as_posix()}", file
    for path in phase1_assets(repo):
        yield path, repo / Path(path).relative_to("project")


def export_bundle(repo, assets, bundle):
    if bundle.exists():
        raise ValueError(f"bundle already exists: {bundle}")
    profile_path = repo / PROFILE
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    if digest(repo / profile["checkpoint"]) != profile["checkpoint_sha256"]:
        raise ValueError("narrator checkpoint differs from the selected profile")
    sources = dict(entries(repo, assets))
    require_assets(repo, profile, sources)
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=bundle.parent) as temporary:
        payload = Path(temporary) / "bundle"
        files = {}
        for relative, source in sources.items():
            target = payload / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, target)
            files[relative] = digest(target)
        verify_phase1_assets(repo, files)
        manifest = payload / MANIFEST
        manifest.write_text(json.dumps({"profile": digest(profile_path), "files": files}, indent=2) + "\n",
                            encoding="utf-8")
        checksum = digest(manifest)
        payload.rename(bundle)
    return checksum


def install_bundle(repo, assets, bundle, checksum):
    manifest = bundle / MANIFEST
    if digest(manifest) != checksum:
        raise ValueError("bundle manifest SHA-256 mismatch")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if payload["profile"] != digest(repo / PROFILE):
        raise ValueError("bundle was prepared for a different narrator profile")
    profile = json.loads((repo / PROFILE).read_text(encoding="utf-8"))
    required = require_assets(repo, profile, payload["files"])
    verify_phase1_assets(repo, payload["files"])
    copies = []
    for name, expected in payload["files"].items():
        relative = Path(name)
        if relative.is_absolute() or len(relative.parts) < 2 or ".." in relative.parts:
            raise ValueError(f"invalid asset path: {name}")
        category, *parts = relative.parts
        if category == "assets" and parts[0] in ASSET_DIRS:
            root = assets
        elif category == "project" and (
            any(relative.is_relative_to(Path("project") / directory) for directory in PROJECT_DIRS)
            or name in required
        ):
            root = repo
        else:
            raise ValueError(f"unexpected asset path: {name}")
        source, target = bundle / relative, root.joinpath(*parts)
        if not source.resolve().is_relative_to(bundle) or not target.resolve().is_relative_to(root):
            raise ValueError(f"asset path leaves its directory: {name}")
        if digest(source) != expected:
            raise ValueError(f"invalid asset content: {name}")
        if target.exists():
            if digest(target) != expected:
                raise ValueError(f"conflicting local asset: {target}")
        else:
            copies.append((source, target))
    if payload["files"][f"project/{profile['checkpoint']}"] != profile["checkpoint_sha256"]:
        raise ValueError("bundle checkpoint differs from the selected profile")
    for source, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
            pending = Path(temporary.name)
        try:
            copyfile(source, pending)
            if digest(pending) != payload["files"][source.relative_to(bundle).as_posix()]:
                raise ValueError(f"asset changed during installation: {source}")
            target.hardlink_to(pending)
        finally:
            pending.unlink(missing_ok=True)
    return len(copies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "install"))
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--manifest-sha256")
    args = parser.parse_args()
    try:
        if args.action == "export":
            print(export_bundle(ROOT, args.assets.resolve(), args.bundle.resolve()))
        elif not args.manifest_sha256:
            parser.error("install requires --manifest-sha256 from the export")
        else:
            print(f"installed {install_bundle(ROOT, args.assets.resolve(), args.bundle.resolve(), args.manifest_sha256)} files")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
