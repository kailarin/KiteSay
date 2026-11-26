import argparse
import csv
import hashlib
from pathlib import Path

import soundfile
import torch
from kokoro import KModel

RESULTS = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize with the Kokoro Persian pilot weights.")
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=RESULTS / "pytorch-cpu/train-24.pth")
    parser.add_argument("--out", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--example")
    inputs.add_argument("--phonemes")
    args = parser.parse_args()

    phonemes = args.phonemes
    if args.example:
        with (RESULTS / "evaluation.csv").open(encoding="utf-8", newline="") as stream:
            cases = {row["id"]: row["kokoro_ipa"] for row in csv.DictReader(stream)}
        if args.example not in cases:
            parser.error(f"choose an example from {', '.join(cases)}")
        phonemes = cases[args.example]

    torch.set_num_threads(4)
    base = args.base_dir / "kokoro-v1_0.pth"
    voice = args.base_dir / "af_heart.pt"
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if sha256(base) != checkpoint["base_sha256"] or sha256(voice) != checkpoint["voice_sha256"]:
        parser.error("the checkpoint requires its original Kokoro weights and voice table")

    model = KModel(
        repo_id="hexgrad/Kokoro-82M",
        config=str(args.base_dir / "config.json"),
        model=str(base),
    ).eval()
    for layer, state in checkpoint["layers"].items():
        model.get_submodule(layer).load_state_dict(state, strict=True)

    unsupported = set(phonemes) - model.vocab.keys()
    if unsupported or not 1 <= len(phonemes) <= 510:
        parser.error(f"expected 1 to 510 supported phonemes, unknown symbols: {sorted(unsupported)}")

    voice_pack = torch.load(voice, map_location="cpu", weights_only=True)
    torch.manual_seed(27)
    with torch.inference_mode():
        audio = model(phonemes, voice_pack[len(phonemes) - 1]).numpy()
    soundfile.write(args.out, audio, 24000, subtype="PCM_16")


if __name__ == "__main__":
    main()
