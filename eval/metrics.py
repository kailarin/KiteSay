"""Measurements on the actual encoded mono waveform."""
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort
import parselmouth
import pyloudnorm
import soundfile as sf
import torch
from utmos_pytorch import UTMOSScoreTorch
from scipy.signal import resample_poly, welch

SR = 24000
METER = pyloudnorm.Meter(SR)


def measure(path, words, joins):
    audio, rate = sf.read(path)
    if rate != SR or audio.ndim != 1 or not np.isfinite(audio).all() or not audio.std():
        raise ValueError(f"invalid waveform: {path}")
    pitch = parselmouth.Sound(audio, rate).to_pitch(
        time_step=.01, pitch_floor=75, pitch_ceiling=450).selected_array['frequency']
    voiced = pitch[pitch > 0]
    steps = np.diff(pitch)[(pitch[1:] > 0) & (pitch[:-1] > 0)]
    frames = audio[:len(audio)//240*240].reshape(-1, 240)
    db = 10*np.log10(np.maximum(1e-12, (frames**2).mean(axis=1)))
    active = np.flatnonzero(db >= -45)
    if not active.size:
        raise ValueError(f"no activity: {path}")
    pauses = (np.diff(active)-1)*10
    freq, power = welch(audio, rate, nperseg=1024)
    power /= power.sum()
    centroid = freq @ power
    subtype = sf.info(path).subtype
    bits = {"PCM_16": 16, "PCM_24": 24, "FLOAT": 32}[subtype]
    return dict(seconds=len(audio)/rate, lufs=METER.integrated_loudness(np.pad(audio, (0,max(0,9600-len(audio))))),
                clipped=int(np.sum((audio >= 32767/32768) | (audio <= -1))), dc=audio.mean(),
                peak=abs(audio).max(), codec=subtype, kbps=bits*rate/1000, sample_rate=rate,
                lead_ms=int(active[0])*10, tail_ms=(len(db)-1-int(active[-1]))*10,
                pauses_ms=pauses[pauses >= 100].tolist(), energy_std=db[active].std(),
                join_steps=[abs(audio[i]-audio[i-1]) for i in joins],
                wps=words*rate/len(audio), bandwidth_hz=np.sqrt(((freq-centroid)**2) @ power),
                rolloff99_hz=freq[np.searchsorted(power.cumsum(), .99)],
                high_db=10*np.log10(max(1e-12,power[freq>=10000].sum())),
                f0_mean=voiced.mean() if voiced.size else None, f0_std=voiced.std() if voiced.size else None,
                f0_range=np.ptp(voiced) if voiced.size else None, delta_var=steps.var() if steps.size else None)


class Quality:
    """Local non-personalized P.835 and P.808, mono 16 kHz."""
    def __init__(self, folder: Path, device):
        self.device = device
        self.predictor = UTMOSScoreTorch(str(folder/"utmos_state_dict.pt"), device=device, verbose=True)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.sig, self.mel = [ort.InferenceSession(str(folder/name), opts, providers=["CPUExecutionProvider"])
                              for name in ("sig_bak_ovr.onnx", "model_v8.onnx")]

    @torch.inference_mode()
    def naturalness(self, audio):
        pcm = resample_poly(audio, 2, 3).astype(np.float32)
        return self.predictor(torch.from_numpy(pcm).to(self.device)).item()

    def __call__(self, audio):
        pcm = resample_poly(audio, 2, 3).astype(np.float32)
        size = 144160
        if not len(pcm):
            raise ValueError("empty audio")
        # Repeat short recordings, without adding an extra rating for every copy.
        if len(pcm) < size:
            pcm = np.resize(pcm, size)
        starts = set(range(0, len(pcm)-size+1, 16000)) | {len(pcm)-size}
        values = []
        for start in sorted(starts):
            clip = pcm[start:start+size]
            sig, _, overall = self.sig.run(None, {"input_1": clip[None]})[0][0]
            mel = librosa.feature.melspectrogram(y=clip[:-160], sr=16000, n_fft=321, hop_length=160, n_mels=120)
            features = (librosa.power_to_db(mel, ref=np.max).T + 40)/40
            mos = self.mel.run(None, {"input_1": features[None]})[0].item()
            values.append([np.polyval([-.08397278, 1.22083953, .0052439], sig),
                           np.polyval([-.06766283, 1.11546468, .04602535], overall), mos])
        return dict(zip(("signal", "overall", "p808"), np.mean(values, axis=0), strict=True),
                    utmos=self.naturalness(audio))


def summarize(rows):
    def total(name):
        return sum(r[name] for r in rows)

    pauses = [p for r in rows for p in r['pauses_ms']]
    steps = [v for r in rows for v in r["join_steps"]]
    stats = dict(n=len(rows), clipped=total('clipped'), seconds=total('seconds'),
                 pauses=len(pauses), pause_ms=np.percentile(pauses, [10, 50, 90]).tolist() if pauses else [],
                 edges=len(steps), max_step=max(steps, default=None), elapsed=total('elapsed'),
                 rtf=total('elapsed')/total('seconds'), max_dc=max(abs(r['dc']) for r in rows))
    for prefix in ("", "normalized_"):
        for metric, unit in (("wer","word"), ("cer","char")):
            stats[prefix+metric] = total(prefix+unit+"_edits")/total(prefix+unit+"s")
    for name in ("utmos signal overall p808 f0_mean f0_std f0_range delta_var wps energy_std lead_ms tail_ms "
                 "bandwidth_hz rolloff99_hz high_db lufs").split():
        valid = [r[name] for r in rows if r[name] is not None]
        stats[name] = np.mean(valid) if valid else None
    return stats
