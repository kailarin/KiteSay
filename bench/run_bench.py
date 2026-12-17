"""Benchmark sherpa-onnx TTS packages: latency, real-time factor, memory, WAV output.

Run with the interpreter that matches the provider (CPU or CUDA build):
    python run_bench.py --provider cpu  --threads 4
    python run_bench.py --provider cuda
"""

import argparse
import ctypes
import fcntl
from hashlib import file_digest, sha256
import json
import os
import resource
import re
import subprocess
import sys
import tarfile
import time
from uuid import uuid4
import wave
from shutil import copyfile, copyfileobj, copytree, rmtree
from statistics import median
from tempfile import NamedTemporaryFile, TemporaryDirectory
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import sherpa_onnx as so

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS = ROOT / "models"
MODEL_RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models"
MODEL_DIGESTS = Path(__file__).with_name("model-sha256.json")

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
COMMERCIAL_CANDIDATES = ("kokoro-en", "kitten-en", "kitten-en-v02-fp16")


def peak_rss_mib() -> float:
    """Peak resident memory of this Linux process in MiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def rss_mb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return 0.0


def model_fingerprint(folder, family, model_file):
    names = [model_file, "tokens.txt"]
    if family in {"kokoro", "kitten"}:
        names.append("voices.bin")
    if family == "kokoro":
        names.append("lexicon-us-en.txt")
    speech_data = folder / "espeak-ng-data"
    if not all((folder / name).is_file() for name in names) or not speech_data.is_dir():
        return None
    names.extend(path.relative_to(folder).as_posix() for path in speech_data.rglob("*") if path.is_file())
    digest = sha256()
    for name in sorted(names):
        digest.update(name.encode() + b"\0")
        with (folder / name).open("rb") as stream:
            digest.update(file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def fetch_model(models, name):
    family, relative, model_file, _, _ = CANDIDATES[name]
    folder = models / relative
    expected = json.loads(MODEL_DIGESTS.read_text(encoding="utf-8"))[name]
    folder.parent.mkdir(parents=True, exist_ok=True)
    with (folder.parent / f".{folder.name}.lock").open("a") as lock, TemporaryDirectory(dir=folder.parent) as staging:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if model_fingerprint(folder, family, model_file) == expected:
            return
        target = Path(staging)
        archive = target / "package.tar.bz2"
        with urlopen(f"{MODEL_RELEASE}/{folder.name}.tar.bz2", timeout=60) as response, archive.open("wb") as stream:
            copyfileobj(response, stream)
        with tarfile.open(archive) as package:
            package.extractall(target / "unpacked", filter="data")
        local = target / "unpacked" / folder.name
        if model_fingerprint(local, family, model_file) != expected:
            raise ValueError(f"model archive differs from the verified package: {name}")
        backup = None
        if folder.exists() or folder.is_symlink():
            backup = folder.with_name(f".{folder.name}.previous-{uuid4().hex}")
            folder.rename(backup)
        try:
            local.rename(folder)
        except OSError:
            if backup is not None:
                backup.rename(folder)
            raise
        if backup is not None:
            print(f"previous model copy retained at {backup}", file=sys.stderr)


def require_cuda():
    version = so.__version__.partition("+")[2]
    if not version.startswith("cuda"):
        raise RuntimeError("CUDA requires the project's CUDA-enabled sherpa-onnx wheel")
    provider = Path(so.__file__).parent / "lib/libonnxruntime_providers_cuda.so"
    if not provider.is_file():
        raise RuntimeError("the CUDA execution provider library is missing")
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError as error:
        raise RuntimeError(f"CUDA runtime could not be loaded: {error}") from error
    devices = ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(devices)) or devices.value < 1:
        raise RuntimeError("CUDA is unavailable: no accessible device")


def build(family: str, folder: Path, model_file: str, provider: str, threads: int) -> so.OfflineTts:
    if provider == "cuda":
        require_cuda()
    common = {
        "model": str(folder / model_file),
        "tokens": str(folder / "tokens.txt"),
        "data_dir": str(folder / "espeak-ng-data"),
    }
    if family == "kokoro":
        cfg = so.OfflineTtsKokoroModelConfig(voices=str(folder / "voices.bin"),
                                            lexicon=str(folder / "lexicon-us-en.txt"), **common)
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
    with NamedTemporaryFile(dir=path.parent, suffix=".wav", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with wave.open(str(temporary), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(pcm.tobytes())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def bench_one(name: str, args, prompts: dict) -> dict:
    family, rel, model_file, lang, sid = CANDIDATES[name]
    folder = args.models / rel
    expected = json.loads(MODEL_DIGESTS.read_text(encoding="utf-8"))[name]
    if model_fingerprint(folder, family, model_file) != expected:
        raise ValueError(f"missing or modified model files in {folder}; repair with --fetch-models")
    rss0 = rss_mb()
    peak0 = peak_rss_mib()
    t0 = time.perf_counter()
    tts = build(family, folder, model_file, args.provider, args.threads)
    load_s = time.perf_counter() - t0
    out_dir = args.out / f"{args.provider}-t{args.threads}" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    if not prompts[lang]:
        raise ValueError(f"no benchmark prompts for {lang}")
    with TemporaryDirectory(dir=out_dir, prefix=".wav-") as folder:
        staging = Path(folder)
        for i, text in enumerate(prompts[lang]):
            if i == 0:
                tts.generate(text=text, sid=sid, speed=1.0)
            times = []
            for _ in range(args.repeats):
                t = time.perf_counter()
                audio = tts.generate(text=text, sid=sid, speed=1.0)
                times.append(time.perf_counter() - t)
            write_wav(staging / f"p{i}.wav", audio.samples, audio.sample_rate)
            dur = len(audio.samples) / audio.sample_rate
            best = min(times)
            typical = median(times)
            runs.append({"prompt": i, "chars": len(text), "audio_s": round(dur, 2),
                         "gen_s": round(best, 3), "rtf": round(best / dur, 4),
                         "median_gen_s": round(typical, 3), "median_rtf": round(typical / dur, 4)})
        with (out_dir / ".publish.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            published = {path.name for path in staging.iterdir()}
            for path in staging.iterdir():
                path.replace(out_dir / path.name)
            for path in out_dir.iterdir():
                if re.fullmatch(r"p[0-9]+\.wav", path.name) and path.name not in published:
                    path.unlink()
    return {"model": name, "provider": args.provider, "threads": args.threads,
            "sample_rate": audio.sample_rate, "load_s": round(load_s, 2),
            "rss_delta_mb": round(rss_mb() - rss0), "peak_rss_delta_mib": round(peak_rss_mib() - peak0), "runs": runs}


def isolated_result(name, args):
    command = [sys.executable, "-I", __file__, "--provider", args.provider, "--threads", str(args.threads),
               "--repeats", str(args.repeats), "--models", str(args.models), "--out", str(args.out),
               "--no-report", "--only", name]
    process = subprocess.run(command, stdout=subprocess.PIPE, text=True, encoding="utf-8")
    try:
        result = json.loads(process.stdout)
    except ValueError:
        raise RuntimeError(f"benchmark subprocess produced no result (exit {process.returncode})") from None
    if process.returncode and "error" not in result:
        raise RuntimeError(f"benchmark subprocess exited with status {process.returncode}")
    return result


def run_selected(names, args, prompts):
    results = []
    for name in names:
        try:
            res = bench_one(name, args, prompts) if len(names) == 1 else isolated_result(name, args)
        except Exception as exc:  # keep going; report the failure
            res = {"model": name, "provider": args.provider, "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(res, ensure_ascii=False))
        results.append(res)
    return results


def publish_run(staged, current, report):
    token = uuid4().hex
    generation = current.with_name(f".{current.name}.generation-{token}")
    link = current.with_name(f".{current.name}.previous-{token}")
    alias = staged.parent / report.name
    if current.exists() and not current.is_dir():
        raise ValueError(f"benchmark output is not a directory: {current}")
    if report.is_dir() and not report.is_symlink():
        raise ValueError(f"benchmark report path is a directory: {report}")
    alias.symlink_to(Path(current.name) / "benchmark.json")
    staged.rename(generation)
    try:
        link.symlink_to(generation.name, target_is_directory=True)
        if current.is_dir() and not current.is_symlink():
            if report.is_file() and not (current / "benchmark.json").exists():
                previous_report = alias.with_suffix(".previous")
                copyfile(report, previous_report)
                previous_report.replace(current / "benchmark.json")
            renameat2 = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
            if renameat2 is None:
                raise ValueError("atomic migration of benchmark results needs Linux renameat2 support")
            if report.is_file():
                alias.replace(report)
            at_fdcwd, rename_exchange = -100, 2
            if renameat2(at_fdcwd, os.fsencode(link), at_fdcwd, os.fsencode(current), rename_exchange):
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error), current)
        else:
            link.replace(current)
        if alias.is_symlink():
            alias.replace(report)
    finally:
        if not current.is_symlink() or current.readlink() != Path(generation.name):
            link.unlink(missing_ok=True)
            rmtree(generation)


def benchmark(args, names, prompts):
    if args.no_report:
        return int(any("error" in result for result in run_selected(names, args, prompts)))
    output = args.out
    group = f"{args.provider}-t{args.threads}"
    current = output / group
    output.mkdir(parents=True, exist_ok=True)
    with (output / f".{group}.lock").open("a") as lock, TemporaryDirectory(dir=output) as pending:
        fcntl.flock(lock, fcntl.LOCK_EX)
        args.out = Path(pending)
        try:
            results = run_selected(names, args, prompts)
        finally:
            args.out = output
        if any("error" in result for result in results):
            return 1
        staged = Path(pending) / group
        for name in CANDIDATES.keys() - set(names):
            previous = current / name
            if previous.is_dir():
                copytree(previous, staged / name, copy_function=os.link)
        (staged / "benchmark.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        publish_run(staged, current, output / f"bench-{group}.json")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--no-report", action="store_true", help="emit JSON lines without a combined report")
    ap.add_argument("--fetch-models", action="store_true", help="install the selected model packages and exit")
    ap.add_argument("--commercial-only", action="store_true", help="limit the benchmark to permissively licensed packages")
    ap.add_argument("--only", nargs="+", choices=list(CANDIDATES))
    args = ap.parse_args()
    if args.repeats < 1 or args.threads < 1:
        ap.error("--repeats and --threads must be positive")
    names = tuple(dict.fromkeys(args.only or (COMMERCIAL_CANDIDATES if args.commercial_only else CANDIDATES)))
    if args.commercial_only and set(names) - set(COMMERCIAL_CANDIDATES):
        ap.error("a selected voice is outside the permissively licensed benchmark set")
    if args.fetch_models:
        try:
            for name in names:
                fetch_model(args.models, name)
        except (OSError, ValueError, tarfile.TarError) as error:
            print(error, file=sys.stderr)
            return 1
        return 0
    prompts = json.loads((Path(__file__).parent / "prompts.json").read_text(encoding="utf-8"))
    return benchmark(args, names, prompts)


if __name__ == "__main__":
    raise SystemExit(main())
