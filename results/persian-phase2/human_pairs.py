"""Build synchronized timing and real waveform targets from acoustic evidence."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
import torch

from audio_io import read_audio
from decoder_pairs import MANIFEST, PROFILE, context
from persian_runtime import apply_weights, load_start, mix_voice
from prepare import ROOT, SR, FRAME, pin_recordings, save_json
from speech_boundaries import SUB, speech_targets
from train import features, digest


def measured_pitch(x, count):
    import parselmouth
    track = parselmouth.Sound(x, SR).to_pitch(time_step=.005, pitch_floor=90, pitch_ceiling=430)
    times = (np.arange(count)+.5)/80
    indexes = np.rint((times-track.x1)/track.dx).astype(int)
    freq = track.selected_array['frequency']
    return np.where((indexes >= 0) & (indexes < len(freq)), freq[indexes.clip(0,len(freq)-1)], 0.)


@torch.no_grad()
def build(folder, device):
    torch.set_num_threads(4)
    torch.manual_seed(371)
    source = json.loads((folder / "evidence.json").read_text())
    if source["profile"] != digest(PROFILE) or source["manifest"] != digest(MANIFEST):
        raise ValueError("evidence mismatch")
    pairs = folder/"pairs"
    pairs.mkdir()
    config = json.loads(PROFILE.read_text())
    model, pack, identity = load_start(Path(os.environ["PERSIAN_TTS_ASSETS"]), device, config["source"])
    if digest(ROOT/config["checkpoint"]) != config["checkpoint_sha256"]:
        raise ValueError("wrong weights")
    apply_weights(model, ROOT/config["checkpoint"], identity)
    voice = mix_voice(pack, None, *config["voice_mix"], ROOT/config["voice_file"])
    rows, timing = [], []
    exclusions = Counter(source["exclusions"])
    for r in pin_recordings(source["rows"]):
        path = ROOT/r["wav"]
        if digest(path) != r["sha256"]:
            raise ValueError(r["id"])
        x = read_audio(path, SR)
        ipa = r["ipa"]
        try:
            units, levels, airy, quiet = speech_targets(x, ipa, r["hits"], r["positions"])
        except ValueError:
            exclusions["invalid_bounds"] += 1
            continue
        frames = (len(x)+FRAME-1)//FRAME
        x = np.pad(x, (0, frames*FRAME-len(x)))
        pitch = measured_pitch(x, frames*2)
        if (pitch > 0).mean() < .20:
            exclusions["insufficient_voicing"] += 1
            continue
        gain = min(.065/np.std(x), .88/np.max(abs(x)))
        y = torch.from_numpy((x*gain).astype('float32'))
        d = torch.tensor(units/SUB, device=device, dtype=torch.float32)
        hidden, encoded, _, noise, style = features(model, ipa, voice, d)
        f = torch.tensor(pitch, dtype=torch.float32, device=device)[None]
        h = context(model.decoder, encoded, f, noise, style)
        # Preserve the measured pitch for the excitation and the human PCM for the loss.
        duration = model.predictor.duration_proj(model.predictor.lstm(hidden)[0]).sigmoid().sum(-1)[0]
        if h.shape[-1] != frames or not torch.isfinite(h.half()).all():
            raise ValueError(r["id"])
        timing.append((hidden[0].half().cpu(), duration.cpu(),
                       torch.tensor(np.stack([units,levels,airy,quiet],-1), dtype=torch.float32)))
        row = {k:r[k] for k in ("id","text","ipa","split","seconds","article","sha256")}
        row.update(frames=frames, gain=float(gain), units=units.tolist(),
                   quiet_steps=int(quiet.sum()), airy_steps=int(airy.sum()))
        torch.save((h[0].half().cpu(), f.flatten().cpu(), y), pairs/f"{len(rows)}.pt")
        rows.append(row)
        if len(rows)%250 == 0:
            print(len(rows), flush=True)
    torch.save(timing, pairs/"prosody.pt")
    save_json(pairs/"split.json", dict(profile=digest(PROFILE), evidence=digest(folder/"evidence.json"),
              voice=digest(ROOT/config["voice_file"]), waveform="recording", exclusions=dict(exclusions),
              rows=rows, counts=dict(Counter(r["split"] for r in rows))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    build(args.folder, args.device)
