# TTS

Lightweight multilingual text-to-speech. Phase 1: Persian and English, commercial-friendly licenses only.

## Layout

- `models/` - local model packages (kokoro, kitten, piper), copied from earlier work; fully self-contained.
- `bench/` - benchmark harness (`run_bench.py`) and test sentences (`prompts.json`).
- `scripts/` - `run_all.sh` (full CPU + GPU benchmark), `gpu-python.sh` (runs Python with the bundled CUDA libraries).
- `third_party/wheels/` - pinned sherpa-onnx CUDA 13 wheel with `SHA256SUMS`.
- `results/` - `summary/` (JSON lines per model and device) and `audio/` (WAV samples).

## Setup

CPU environment:

    python3 -m venv .venv && .venv/bin/python -m pip install -r requirements-cpu.txt

GPU environment (NVIDIA driver with CUDA 13 support required):

    python3 -m venv .venv-gpu && .venv-gpu/bin/python -m pip install -r requirements-gpu.txt

## Run

    scripts/run_all.sh

## Notes

- sherpa-onnx is pinned to 1.13.8. Version 2.x dropped the built-in espeak-ng frontend: Piper models fail
  and digits are skipped in Kokoro. Moving to 2.x requires our own text frontend first.
- The CUDA wheel comes from the sherpa-onnx author's wheel repository on Hugging Face; its SHA-256 matches the hash published there.

## Local CPU run with Docker Desktop

From this directory, build the local image and run the Persian Piper benchmark:

    docker --context desktop-linux compose up --build -d
    docker --context desktop-linux compose logs benchmark

The job exits after writing the WAV files and its report to the `results`
volume. Start it again from Docker Desktop to repeat the benchmark. To select
a different voice, replace the model name in `compose.yaml`. A rerun with the
same model and thread count replaces the corresponding results in that volume.
