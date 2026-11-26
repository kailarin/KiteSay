"""Benchmark sherpa-onnx TTS packages: latency, real-time factor, memory, WAV output.

Run with the interpreter that matches the provider (CPU or CUDA build):
    python run_bench.py --provider cpu  --threads 4
    python run_bench.py --provider cuda
"""

import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx as so

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS = ROOT / "models"

# name -> (family, folder under the models root, model file, language, speaker id)
CANDIDATES = {
    "kokoro-en": ("kokoro", "kokoro/kokoro-multi-lang-v1_0", "model.onnx", "en", 3),
    "kitten-en": ("kitten", "kitten/kitten-nano-en-v0_8-int8", "model.int8.onnx", "en", 0),
    "kitten-en-v02-fp16": ("kitten", "kitten/kitten-nano-en-v0_2-fp16", "model.fp16.onnx", "en", 0),
    "piper-en-lessac": ("vits", "piper/vits-piper-en_US-lessac-medium", "en_US-lessac-medium.onnx", "en", 0),
    "piper-fa-amir": ("vits", "piper/vits-piper-fa_IR-amir-medium", "fa_IR-amir-medium.onnx", "fa", 0),
    "piper-fa-ganji": ("vits", "piper/vits-piper-fa_IR-ganji-medium", "fa_IR-ganji-medium.onnx", "fa", 0),
    "piper-fa-ganji-adabi": ("vits", "piper/vits-piper-fa_IR-ganji_adabi-medium", "fa_IR-ganji_adabi-medium.onnx", "fa", 0),
    "piper-fa-reza": ("vits", "piper/vits-piper-fa_IR-reza_ibrahim-medium", "fa_IR-reza_ibrahim-medium.onnx", "fa", 0),
}


def rss_mb() -> float:
    """Resident memory of this process, in MB."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return 0.0


def build(family: str, folder: Path, model_file: str, provider: str, threads: int) -> so.OfflineTts:
    common = {
        "model": str(folder / model_file),
        "tokens": str(folder / "tokens.txt"),
        "data_dir": str(folder / "espeak-ng-data"),
    }
    if family == "kokoro":
        lexicons = ",".join(str(p) for p in sorted(folder.glob("lexicon*.txt")))
        cfg = so.OfflineTtsKokoroModelConfig(voices=str(folder / "voices.bin"), lexicon=lexicons, **common)
        kw = {"kokoro": cfg}
    elif family == "kitten":
        kw = {"kitten": so.OfflineTtsKittenModelConfig(voices=str(folder / "voices.bin"), **common)}
    else:
        kw = {"vits": so.OfflineTtsVitsModelConfig(**common)}
    config = so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(**kw, provider=provider, num_threads=threads))
    if not config.validate():
        raise RuntimeError("invalid TTS config")
    return so.OfflineTts(config)


def write_wav(path: Path, samples, rate: int) -> None:
    audio = np.asarray(samples, dtype=np.float32)
    if rate <= 0 or audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError(f"invalid mono waveform or sample rate: {path}")
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    if pcm.min() == pcm.max():
        raise ValueError(f"silent or constant PCM waveform: {path}")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def bench_one(name: str, args, prompts: dict) -> dict:
    family, rel, model_file, lang, sid = CANDIDATES[name]
    folder = args.models / rel
    rss0 = rss_mb()
    t0 = time.perf_counter()
    tts = build(family, folder, model_file, args.provider, args.threads)
    load_s = time.perf_counter() - t0
    out_dir = args.out / f"{args.provider}-t{args.threads}" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for i, text in enumerate(prompts[lang]):
        tts.generate(text=text, sid=sid, speed=1.0) if i == 0 else None  # warm-up, not measured
        times, audio = [], None
        for _ in range(args.repeats):
            t = time.perf_counter()
            audio = tts.generate(text=text, sid=sid, speed=1.0)
            times.append(time.perf_counter() - t)
        write_wav(out_dir / f"p{i}.wav", audio.samples, audio.sample_rate)
        dur = len(audio.samples) / audio.sample_rate
        best = min(times)
        runs.append({"prompt": i, "chars": len(text), "audio_s": round(dur, 2),
                     "gen_s": round(best, 3), "rtf": round(best / dur, 4) if dur else None})
    return {"model": name, "provider": args.provider, "threads": args.threads,
            "sample_rate": audio.sample_rate, "load_s": round(load_s, 2),
            "rss_delta_mb": round(rss_mb() - rss0), "runs": runs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--only", nargs="+", choices=list(CANDIDATES), default=list(CANDIDATES))
    args = ap.parse_args()
    if args.repeats < 1 or args.threads < 1:
        ap.error("--repeats and --threads must be positive")
    prompts = json.loads((Path(__file__).parent / "prompts.json").read_text(encoding="utf-8"))
    results = []
    for name in args.only:
        try:
            res = bench_one(name, args, prompts)
        except Exception as exc:  # keep going; report the failure
            res = {"model": name, "provider": args.provider, "error": f"{type(exc).__name__}: {exc}"[:300]}
        print(json.dumps(res, ensure_ascii=False))
        results.append(res)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"bench-{args.provider}-t{args.threads}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return int(any("error" in result for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
