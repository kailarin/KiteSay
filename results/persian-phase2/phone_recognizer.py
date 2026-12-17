"""Independent acoustic features and sequence recognizer for Persian phones."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
from torch import nn
import torch.nn.functional as F
import torchaudio

PHONES = "_æeoɒiubdfhjklmnpstvxzɡɣɾʃʒʔʧʤ"
LAYERS = (4, 7, 10)
ENCODER = Path(__file__).resolve().parents[2] / "models/quality/utmos_state_dict.pt"


def checksum(path):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
        return h.hexdigest()


def acoustic_encoder(device):
    from torchaudio.models.wav2vec2.utils.import_fairseq import _map_key
    source = torch.load(ENCODER, map_location="cpu", weights_only=True)
    network = torchaudio.models.wav2vec2_base()
    prefix = "feature_extractors.0.ssl_model."
    weights = {}
    for key, value in source.items():
        if key.startswith(prefix):
            name = _map_key(key[len(prefix):])
            if name:
                weights[name] = value
    network.load_state_dict(weights, strict=True)
    return network.to(device).eval().requires_grad_(False)


@torch.no_grad()
def extract(encoder, path):
    pcm, rate = sf.read(path, dtype="float32")
    if rate not in (16000, 24000) or pcm.ndim != 1 or not np.isfinite(pcm).all() or pcm.std() < 1e-5:
        raise ValueError(path)
    if rate == 24000:
        pcm = resample_poly(pcm, 2, 3)
    signal = torch.from_numpy(pcm).to(next(encoder.parameters()).device)
    layers, _ = encoder.extract_features(F.layer_norm(signal, signal.shape)[None], num_layers=max(LAYERS))
    return torch.stack([F.layer_norm(layers[i-1][0], (768,)) for i in LAYERS], 1)


def cache_features(corpus, extra, cache, device):
    cache.mkdir(parents=True, exist_ok=False)
    encoder = acoustic_encoder(device)
    for folder, filename in [(corpus, "reference.json"), (extra, "speakers.json")]:
        rows = json.loads((folder/filename).read_text())["rows"]
        for i, row in enumerate(rows):
            path = folder/row["wav"]
            if checksum(path) != row["sha256"]:
                raise ValueError(path)
            data = extract(encoder, path)
            np.save(cache/(row["sha256"]+".npy"), data.half().cpu().numpy())
            if i % 400 == 0:
                print(filename, i, flush=True)
    (cache/"encoder.json").write_text(json.dumps(dict(encoder=checksum(ENCODER), layers=LAYERS)))


def normalized(ipa):
    phones = "".join(x for x in ipa if x not in ' ;:,.!?—…“”"()ˈˌː')
    if not phones or not set(phones) <= set(PHONES[1:]):
        raise ValueError(ipa)
    return phones


class Recognizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Parameter(torch.zeros(len(LAYERS)))
        self.projection = nn.Sequential(nn.Linear(768, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(.20))
        self.local = nn.Conv1d(256, 256, 5, padding=2)
        self.context = nn.GRU(256, 160, batch_first=True, bidirectional=True)
        self.readout = nn.Sequential(nn.LayerNorm(320), nn.Dropout(.25), nn.Linear(320, len(PHONES)))
        self.vowels = nn.Linear(320, 7)

    def forward(self, x, lengths):
        mask = torch.arange(x.size(1), device=x.device)[None, :] < lengths[:, None]
        z = (x * self.mix.softmax(0)[None, None, :, None]).sum(2)
        if self.training:
            z = F.dropout1d(z.transpose(1, 2), .15).transpose(1, 2)
            z = z.masked_fill(torch.rand_like(z[:, :, :1]) < .05, 0.)
        z = self.projection(z) * mask[:, :, None]
        z = z + F.gelu(self.local(z.transpose(1, 2)).transpose(1, 2))
        packed = nn.utils.rnn.pack_padded_sequence(z, lengths.cpu(), batch_first=True, enforce_sorted=False)
        seq, _ = self.context(packed)
        z, _ = nn.utils.rnn.pad_packed_sequence(seq, batch_first=True)
        return self.readout(z).log_softmax(-1), self.vowels(z).log_softmax(-1)


def decode(scores):
    return "".join(PHONES[i] for i in torch.unique_consecutive(scores.argmax(-1)).tolist() if i)


def load_recognizer(path, device):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (data["encoder"] != checksum(ENCODER) or data["phones"] != PHONES or data["layers"] != LAYERS):
        raise ValueError("incompatible feature extractor or phone alphabet")
    net = Recognizer()
    net.load_state_dict(data["state"])
    return net.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def recognize(net, features):
    device = next(net.parameters()).device
    values = features.to(device).float()
    return net(values[None], torch.tensor([len(values)], device=device))[0][0].cpu()


class SequenceEvidence:
    """Score whole candidate strings independently of any reference alignment."""

    def __init__(self, scores):
        self.scores = scores
        self.transcript = decode(scores)
        self.cache = {}
        self.nonblank = scores.exp().cpu().numpy()[:, 1:]

    def center(self, index, posterior, alphabet):
        """Compare phone identity at an existing 20 ms grid point, for reporting only."""
        if alphabet != PHONES[1:] or not 0 <= index < len(self.nonblank):
            raise ValueError("incompatible phone labels or frame grid")
        support = self.nonblank[max(index-1, 0):index+2].sum(axis=0)
        support = support / max(float(support.sum()), 1e-10)
        return dict(previous=alphabet[posterior.argmax()], independent=alphabet[support.argmax()],
                    combined=alphabet[(posterior + support).argmax()])

    def score(self, text):
        if text not in self.cache:
            target = torch.tensor([PHONES.index(ch) for ch in text])
            loss = F.ctc_loss(self.scores[:, None], target, [len(self.scores)], [len(text)], reduction="sum")
            self.cache[text] = -float(loss)
        return self.cache[text]

    def compare(self, reference, alternative):
        from asr_scoring import edit_count
        a, b = normalized(reference), normalized(alternative)
        gap = self.score(a) - self.score(b)
        if not np.isfinite(gap):
            return None
        distance = min(edit_count(self.transcript, text) / len(text) for text in (a, b))
        return dict(gap=round(gap, 4), usable=distance <= .55)


def combine(result, contrast):
    """A new decision needs acoustic corroboration. Hold strong conflicts for review."""
    if not contrast or "best_gap" not in result:
        return
    result["independent"] = contrast
    if not contrast["usable"] or result.get("reason") in {"weak_alignment", "long_span"}:
        return
    old = result["verdict"]
    gap = contrast["gap"]
    # Vowel contrasts have held-out calibration. Keep other edits separate.
    vowel_case = "vowel" in result or "link" in result
    required, conflict = (6, 3) if vowel_case else (3, 6)
    if (old == "reference" and gap <= -conflict) or (old == "alternative" and gap >= conflict):
        result.update(verdict="uncertain", reason="sequence_conflict", before_sequence=old)
        return
    if old != "uncertain" or result.get("reason") or abs(gap) < required:
        return
    sign = 1 if gap > 0 else -1
    vowel = result.get("vowel", {})
    same = vowel.get("expected_support" if sign == 1 else "rival_support", 0.)
    opposed = vowel.get("rival_support" if sign == 1 else "expected_support", 0.)
    prior = min(sign*result["best_gap"], sign*result["forward_gap"])
    if opposed >= .90 or not (prior > 0 or (same >= .9 and prior > -2)):
        return
    result.update(verdict="reference" if sign == 1 else "alternative",
                  method="independent_ctc", before_sequence=old)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("wav", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = load_recognizer(args.checkpoint, args.device)
    encoder = acoustic_encoder(args.device)
    for path in args.wav:
        scores = recognize(model, extract(encoder, path))
        print(json.dumps(dict(file=str(path), phones=decode(scores)), ensure_ascii=False))
