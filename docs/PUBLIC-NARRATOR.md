# KiteSay public narrator

**English** · [فارسی](PUBLIC-NARRATOR.fa.md)

The public narrator runs on a Linux CPU and can generate speech offline after setup. It uses the same Persian weights and reading settings as the selected research profile. For other languages it uses eSpeak NG. These voices sound more synthetic and may use a broader dialect in place of a regional accent. English within Persian sentences can use the same narrator voice.

KiteSay 0.2.0 uses the same weights as 0.1.0. Its public profile enables the latest Persian narrator settings for frame-period noise, breathy onsets, quiet tones, and pause edges.

## Download and set up

You need Python 3.10 and eSpeak NG 1.52 or later. The following commands use Ubuntu and run from the repository root.

```bash
sudo apt install espeak-ng
python3.10 -m venv .venv-kitesay
.venv-kitesay/bin/python -m pip install torch==2.10.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cpu
.venv-kitesay/bin/python -m pip install -r requirements-persian.txt

curl -fLO https://github.com/kailarin/KiteSay/releases/download/v0.2.0/KiteSay-0.2.0-weights.tar.gz
curl -fLO https://github.com/kailarin/KiteSay/releases/download/v0.2.0/KiteSay-0.2.0-weights.tar.gz.sha256
sha256sum -c KiteSay-0.2.0-weights.tar.gz.sha256 &&
  tar -xzf KiteSay-0.2.0-weights.tar.gz &&
  sha256sum -c models/kitesay-open/SHA256SUMS
```

## Generate speech

Use an inline tag such as `[[fr-FR:Bonjour]]` to select a language for part of the text. [Supported locales](../bench/public-voices.json)

```bash
.venv-kitesay/bin/python results/persian-phase2/synthesize.py \
  --profile bench/public-narrator.json \
  --assets models/kitesay-open \
  --foreign-python .venv-kitesay/bin/python \
  --text 'سلام، به کایت‌سِی خوش آمدید. [[fr-FR:Bonjour]]' \
  --out kitesay.wav
```

## Model sources and licenses

The KiteSay fine-tuned weights, narrator voice table, timing model, and pitch-accent model are distributed under the [Apache License 2.0](../LICENSE). The bundle also includes the upstream Ava weights and the Persian grapheme-to-phoneme model. Their license notices are included under `models/kitesay-open/licenses/`. eSpeak NG is a system dependency licensed under GPL version 3 or later. [Ava 82M](https://huggingface.co/xmanii/Ava-82M/tree/24160e40cf970dc1b3dc245184e45d48e0fe89a9) · [Homo-GE2PE Persian](https://huggingface.co/MahtaFetrat/Homo-GE2PE-Persian/tree/9587f1e7966e41eaa0c514453cff7fb89db3473e) · [eSpeak NG](https://github.com/espeak-ng/espeak-ng)

The Persian fine-tuning data comes from ManaTTS. The downloader pins the dataset revision, and the preparation script filters samples by quality and duration before resampling to 24 kHz. See the [data preparation instructions](../README.md#prepare-training-data). Acoustic fine-tuning used the settings in the experiment report. The final weights blend the base model's decoder with a decoder checkpoint from fine-tuning. The timing and pitch-accent models have their own training scripts. [ManaTTS data](https://huggingface.co/datasets/MahtaFetrat/Mana-TTS/tree/698f7f7bfe7a8fc665e9c4c0ca9eea7e0d49f64f) · [Preparation script](../prep/prepare_manatts.py) · [Acoustic fine-tuning report](../results/persian-phase2/mana-acoustic-comparison.json) · [Timing training](../results/persian-phase2/learned_timing.py) · [Pitch-accent training](../results/persian-phase2/learned_delivery.py)

This repository provides the code and settings for preparing data and fine-tuning KiteSay. Training the base models from scratch depends on upstream resources. [Research guide (Persian)](PERSIAN-EVALUATION.md)

The [input checksums](../bench/public-narrator-assets.json) and [packaging script](../scripts/build_public_narrator.py) let you verify or rebuild the bundle from the same weights.
