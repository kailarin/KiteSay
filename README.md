# KiteSay

**English** · [فارسی](README.fa.md)

KiteSay is Kailarin's text-to-speech project. It includes benchmarks for lightweight Persian and English models, experiments in Persian and multilingual narration, and tools for data preparation and speech evaluation.

The engineering notes describe the problems we encountered, the approaches we tested, and what shipped. [English](docs/ENGINEERING-NOTES.md) · [فارسی](docs/ENGINEERING-NOTES.fa.md)

[Known speech and listening-evaluation issues (Persian)](docs/KNOWN-ISSUES.md) lists reproduction cases and acceptance criteria.

## Run the public narrator on Linux

KiteSay's weights generate Persian and mixed Persian–English speech. The public profile uses eSpeak NG for other languages. [Download weights, install, and run an example](docs/PUBLIC-NARRATOR.md)

## Benchmark on Linux

Use Python 3.14 for the benchmark. The download command installs packaged Sherpa models under `models/` and reuses complete local packages. The `--commercial-only` option selects the Kokoro and Kitten packages, which have permissive licenses.

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.txt
.venv/bin/python -I bench/run_bench.py --fetch-models --commercial-only
.venv/bin/python -I bench/run_bench.py --commercial-only --out results/audio
```

For research benchmarks covering all models on CPU, download the packages with `--fetch-models` and then run `scripts/run_all.sh cpu`. The runner checks the files against the recorded checksums and keeps an incomplete local package separately after installing a verified replacement. Each model runs in a separate process. Audio and reports are published together under `results/benchmark` once all selected models finish. To read multiple files from a single run, resolve that directory once and use the `audio/` and `summary/` entries in the same resolved directory.

When running `bench/run_bench.py` directly, each device and thread-count combination is published after all selected models pass. Resolve its directory, such as `cpu-t2`, once to read the audio and `benchmark.json` from the same run.

GPU benchmarks require x86-64 Linux and a CUDA 13-compatible driver. Download the Sherpa binary wheel from the official index and verify its recorded checksum before installing it. [Sherpa ONNX CUDA wheels](https://k2-fsa.github.io/sherpa/onnx/cuda.html)

```bash
read -r checksum wheel < third_party/wheels/SHA256SUMS
wheel_name=${wheel##*/}
wheel_url="https://huggingface.co/csukuangfj2/sherpa-onnx-wheels/resolve/main/cuda/1.13.8/${wheel_name//+/%2B}"
curl --fail --location --retry 3 "$wheel_url" --output "$wheel.part" &&
  printf '%s  %s\n' "$checksum" "$wheel.part" | sha256sum -c - &&
  mv -- "$wheel.part" "$wheel"
sha256sum -c third_party/wheels/SHA256SUMS &&
  python3.14 -m venv .venv-gpu &&
  .venv-gpu/bin/python -m pip install -r requirements-gpu.txt
scripts/run_all.sh cuda
```

## Run the benchmark with Docker

After downloading the Kitten model using the setup commands above, start the CPU benchmark. Docker mounts the local model files as read-only. Set `TTS_MODELS_DIR` to use a different model directory. Audio and reports go to the `results` volume. [Docker Compose configuration](compose.yaml)

```bash
docker compose up --build -d
docker compose logs benchmark
```

To benchmark a Persian research model in Docker, download its package and select it explicitly.

```bash
.venv/bin/python -I bench/run_bench.py --fetch-models --only piper-fa-amir
docker compose run --rm benchmark --threads 2 --repeats 1 --only piper-fa-amir
```

## Persian narration research and evaluation

Install the research dependencies in a separate Python 3.10 environment. Run `python3 scripts/serve-listening.py` to listen to benchmark samples independently of the model environment. The research guide covers model files, speech generation, and evaluation. [Persian narration and evaluation guide (Persian)](docs/PERSIAN-EVALUATION.md)

Open the local listening comparison with:

```bash
python3 scripts/serve-listening.py --pack
```

The page can play samples through the system audio output and remembers the selected pack. See the [comparison pack and playback guide (Persian)](docs/PERSIAN-EVALUATION.md#listening-comparison).

## Prepare training data

ManaTTS is stored locally. The complete dataset requires space for both the raw and prepared files. The downloader uses a pinned revision and reports missing or corrupt files.

```bash
python3.14 -m venv .venv-tools
.venv-tools/bin/python -m pip install -r requirements-data.txt
scripts/download_manatts.sh
.venv-tools/bin/python prep/prepare_manatts.py --quality high
```

The preparation script reads audio in batches and publishes `metadata.csv` and `wavs/` together. Resolve the `--out` path once when reading files from the same run. New runs preserve earlier versions in hidden directories alongside `--out`. Migrating an older output directory requires filesystem support for atomic path exchange on Linux.

## Run the tests

Run `bash scripts/check_all.sh` for the benchmark, data preparation, tools, speech quality evaluation, and Persian text, phoneme, and audio checks. The default environments are `.venv`, `.venv-tools`, and `.venv-persian`, with dependencies in `requirements-cpu.txt`, `requirements-data.txt`, and `requirements-persian.txt` respectively. Install `eval/requirements.txt` in the Persian environment or set `TTS_EVAL_PYTHON` to a separate interpreter with those dependencies. Override interpreter paths with `TTS_BENCH_PYTHON`, `TTS_DATA_PYTHON`, and `TTS_PERSIAN_PYTHON`. Set `PERSIAN_TTS_ASSETS` to point to the narrator assets. An optional argument sets the Persian report directory. [Research environment setup (Persian)](docs/PERSIAN-EVALUATION.md)

### Continuous integration

GitHub Actions runs asset-independent benchmark, tooling, data preparation, and Persian synthesis tests on pushes and pull requests. [Workflow definition](.github/workflows/checks.yml)

To run the complete asset-backed suite, manually dispatch the workflow on `main` with the `narrator` option. The self-hosted Linux runner labeled `tts-assets` must have the three Python environments installed. Set repository variables `TTS_BENCH_PYTHON`, `TTS_DATA_PYTHON`, and `TTS_PERSIAN_PYTHON` to their absolute interpreter paths. Set `TTS_CI_BUNDLE` to the bundle path on the runner and `TTS_CI_BUNDLE_SHA256` to the manifest checksum printed at export. The workflow verifies the bundle before running `scripts/check_all.sh`. [Research narrator bundle export (Persian)](docs/PERSIAN-EVALUATION.md)

## [Contributors](https://github.com/kailarin/KiteSay/graphs/contributors)

- [Ali Motaghi](https://github.com/alimotaghi)

## License

Kailarin's source code is distributed under the [Apache License 2.0](LICENSE). Third-party weights, voice packages, and datasets are subject to their respective publishers' terms.

## Commercial use of research assets

The Berfin–Renas Kurdish voice and OmniVoice weights carry noncommercial terms. Lessac training data is available for research under the publisher's agreement. The Amir, Ganji, Ganji Adabi, and Reza Ibrahim model cards trace their fine-tuning to Lessac. Confirm the rights of the derived weights before commercial redistribution. [Kurdish voice model card](https://huggingface.co/rhasspy/piper-voices/blob/main/ku/ku_TR/berfin_renas/medium/MODEL_CARD) · [OmniVoice license](https://huggingface.co/k2-fsa/OmniVoice#license) · [Lessac data agreement](https://www.cstr.ed.ac.uk/projects/blizzard/2013/lessac_blizzard2013/license.html)
