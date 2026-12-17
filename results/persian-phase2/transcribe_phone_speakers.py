"""Generate sequence-only training labels for the additional recordings."""
import argparse
import json
from pathlib import Path

from assess_phone_evidence import infer_phones
from prepare import PersianFrontend, save_json
from train import digest


def label(folder, assets, device):
    inputs = folder/"speakers.json"
    data = json.loads(inputs.read_text())
    frontend = PersianFrontend(assets, device)
    phones = infer_phones(frontend, [row["text"] for row in data["rows"]])
    save_json(folder/"inferred.json", dict(source=digest(inputs), labels=phones))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    label(**vars(parser.parse_args()))
