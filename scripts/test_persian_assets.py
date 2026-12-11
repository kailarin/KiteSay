from pathlib import Path
import json
from tempfile import TemporaryDirectory
import unittest

import persian_assets as tools


class PersianAssetTests(unittest.TestCase):
    def make_bundle(self, root, *, complete):
        repo, assets, bundle = (root/name for name in ("repo","assets","bundle"))
        for path in (repo, assets, bundle):
            path.mkdir()
        profile=dict.fromkeys(tools.PROFILE_FILES)
        for key in profile:
            profile[key]=f"models/multilingual/{key}"
        profile["foreign_voices"]="models/multilingual/voices.json"
        alignment="assets/align/pytorch_model.bin"
        paths={*(f"project/{profile[key]}" for key in tools.PROFILE_FILES),
               f"project/{profile['foreign_voices']}", "assets/base/kokoro-v1_0.pth", "assets/base/af_heart.pt",
               "assets/base/config.json", "assets/ava/pronunciations.json"}
        if complete:
            paths.add(alignment)
        files={}
        for name in paths:
            holder=bundle/name
            holder.parent.mkdir(parents=True,exist_ok=True)
            holder.write_bytes(name.encode())
            files[name]=tools.digest(holder)
        profile["checkpoint_sha256"]=files[f"project/{profile['checkpoint']}"]
        file=repo/tools.PROFILE
        file.parent.mkdir(parents=True)
        file.write_text(json.dumps(profile),encoding="utf8")
        required=repo/"bench/persian-assets-required.json"
        required.parent.mkdir()
        required.write_text(json.dumps([alignment]),encoding="utf8")
        (required.parent / "persian-phase1-assets.json").write_text("{}", encoding="utf8")
        manifest=bundle/tools.MANIFEST
        manifest.write_text(json.dumps(dict(profile=tools.digest(file),files=files)),encoding="utf8")
        return repo,assets,bundle,tools.digest(manifest)

    def test_complete_bundle_is_usable(self):
        with TemporaryDirectory() as folder:
            args=self.make_bundle(Path(folder),complete=True)
            tools.install_bundle(*args)
            self.assertTrue((args[1]/"align/pytorch_model.bin").is_file())

    def test_integrity_verified_bundle_still_has_to_include_alignment_weights(self):
        with TemporaryDirectory() as folder:
            args=self.make_bundle(Path(folder),complete=False)
            with self.assertRaisesRegex(ValueError,"assets/align/pytorch_model.bin"):
                tools.install_bundle(*args)
            self.assertFalse((args[1]/"base/config.json").exists())

    def test_bundle_requires_the_frozen_phase_one_recordings(self):
        with TemporaryDirectory() as folder:
            args = self.make_bundle(Path(folder), complete=True)
            inventory = args[0] / "bench/persian-phase1-assets.json"
            historical = "project/data/prepared/manatts-24k/wavs/frozen.wav"
            inventory.write_text(json.dumps({historical: "0" * 64}), encoding="utf8")
            with self.assertRaisesRegex(ValueError, historical):
                tools.install_bundle(*args)
