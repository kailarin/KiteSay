from io import BytesIO

import torch
from kokoro import KModel

from prepare import ROOT
from train import BASE_HASH, digest, load_base

REFERENCE = ROOT / "models/persian-reference/v0.2"
REFERENCE_HASHES = {
    "config.json": "5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f",
    "voice.pt": "7bde05da3a099ba393fdfcff4dd39e47afb75dfda13ff727b2d278e2514ef76f",
    "model.pth": "5d882cf0a340d412040fb18339e6afc5963ba0b6fbf20ca3121f06b5b824b3ac",
}


def load_start(assets, device, source):
    if source == "base":
        base = assets / "base"
        model, voice = load_base(base, device)
        return model, voice, (BASE_HASH, digest(base / "af_heart.pt"))
    if source != "reference":
        raise ValueError(f"unknown initialization: {source}")
    for name, expected in REFERENCE_HASHES.items():
        if digest(REFERENCE / name) != expected:
            raise ValueError(f"unexpected reference artifact: {name}")

    checkpoint = REFERENCE / "model.pth"
    # Let Kokoro construct the network, then load and verify the reference key format below.
    empty_weights = BytesIO()
    torch.save({}, empty_weights)
    empty_weights.seek(0)
    model = KModel(repo_id="hexgrad/Kokoro-82M", config=str(REFERENCE / "config.json"), model=empty_weights)
    groups = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if set(groups) != {"bert", "bert_encoder", "predictor", "text_encoder", "decoder"}:
        raise ValueError("reference checkpoint did not provide all inference modules")
    for name, group in groups.items():
        module = model.get_submodule(name)
        state = {
            key.removeprefix("module.").replace("parametrizations.weight.original0", "weight_g")
            .replace("parametrizations.weight.original1", "weight_v"): value
            for key, value in group.items()
        }
        missing, unexpected = module.load_state_dict(state, strict=False)
        if unexpected:
            raise ValueError(f"unexpected {name} parameters: {unexpected}")
        loaded = module.state_dict()
        for key in missing:
            if key.endswith(".norm.weight"):
                target = 1
            elif key.endswith(".norm.bias"):
                target = 0
            else:
                raise ValueError(f"missing reference parameter: {name}.{key}")
            if not torch.all(loaded[key] == target):
                raise ValueError(f"nonidentity normalization: {name}.{key}")
        if any(not torch.equal(loaded[key], value) for key, value in state.items()):
            raise ValueError(f"{name} weights differ from the reference checkpoint")

    voice = torch.load(REFERENCE / "voice.pt", map_location=device, weights_only=True)
    if voice.shape != (510, 1, 256) or not torch.isfinite(voice).all():
        raise ValueError("invalid reference voice table")
    identity = REFERENCE_HASHES["model.pth"], REFERENCE_HASHES["voice.pt"]
    return model.requires_grad_(False).to(device).eval(), voice, identity


def apply_weights(model, path, identity):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["base_sha256"], checkpoint["voice_sha256"]) != identity:
        raise ValueError("checkpoint does not belong to the supplied base model and voice")
    for name, state in checkpoint["layers"].items():
        model.get_submodule(name).load_state_dict(state, strict=True)


def mix_voice(voice, assets, acoustic, prosody, voice_file=None):
    if not (0 <= acoustic <= 1 and 0 <= prosody <= 1):
        raise ValueError("voice mix values must be between zero and one")
    if acoustic == prosody == 0:
        return voice
    alternate = torch.load(voice_file or assets / "base/af_heart.pt", map_location=voice.device, weights_only=True)
    if alternate.shape != voice.shape or not torch.isfinite(alternate).all():
        raise ValueError("incompatible voice tables")
    acoustic_style = torch.lerp(voice[..., :128], alternate[..., :128], acoustic)
    prosody_style = torch.lerp(voice[..., 128:], alternate[..., 128:], prosody)
    return torch.cat((acoustic_style, prosody_style), dim=-1)
