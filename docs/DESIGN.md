# Persian voice: training approach and open decisions

Status: research note, 2026-11-20. Facts below come from the cited pages or from local measurements;
items marked (unverified) are recollections or inferences that still need a check.

## Chosen data

ManaTTS narrator (single female voice, CC0 per the dataset card, 44.1 kHz). Sample of 3 parts measured locally:
2,737 segments, 3.95 h; 1,574 segments (2.21 h, 57%) have alignment quality HIGH. Extrapolated to the full set
(about 114 h per the card) this suggests roughly 65 h of HIGH segments (unverified until the full download).

## Data preparation (done, tested on the sample)

`prep/prepare_manatts.py` filters by alignment quality and length, normalizes Persian text (Arabic letter forms,
diacritics, digit forms), trims edge silence, resamples to 24 kHz, normalizes loudness to -23 dBFS RMS, and writes
`data/prepared/manatts-24k/{wavs,metadata.csv}`. On the sample: 1,574 clips, no length mismatches, all clips at the
target level, 51 distinct characters, no Latin letters or digits in the HIGH subset.

## Model options

| Option | Strength | Cost / risk |
| --- | --- | --- |
| StyleTTS2 trained on ManaTTS (Kokoro's architecture family; MIT code) | Style control, best quality target | Heavy training. A community report used 300 H100-hours; Kokoro cards report about 1,000 A100-hours in total. No figure for a 16 GB RTX 5060 Ti; must be measured |
| VITS-family model (Piper-like) | Cheap, fast to train | Weaker prosody control; license of the current Piper training code must be checked (unverified) |
| Fine-tune Kokoro for Persian | Reuses Kokoro quality | Kokoro training code is not published (no evidence found); community reimplementations unvetted |

Recommendation: run a short StyleTTS2 pilot on the HIGH subset and measure time per epoch and VRAM on the local GPU
before committing to a full run. Fall back to a VITS-family model if the pilot shows StyleTTS2 is out of reach.

## Persian text frontend (the main blocker)

- No ready tool fits. `PersianG2p` (MIT) failed to build on Python 3.14 here because it pulls in an old `hazm` and
  `gensim`, and it depends on `num2fawords`, which is GPL-3. `espeak-ng` is GPL-3.
- Plan: own number/date/unit expansion (no GPL code), and an own G2P. Possible bootstrap: train a small neural G2P on
  espeak-generated phoneme labels so that nothing GPL ships at runtime (the legal reading of this needs confirmation).
- A dictionary named Kaamel-Dict is reported to be GNU-licensed (copyleft); check before using.
- Pretrained text encoders: `papercup-ai/multilingual-pl-bert` (MIT) lists Persian among 14 languages; its training
  data `multilingual-phonemes-10k-alpha` is CC-BY-SA-3.0, so check what that implies for a derived model.
  `SadeghK/FaPLBERT` is a Persian-only alternative with no license stated.

The pronunciation frontend also supports [domain-specific Persian readings](SPECIALTY-LEXICON.md).

## Open decisions

1. Commercial license of the ManaTTS audio (magazine source); contact the authors/publisher before release.
2. StyleTTS2 pilot feasibility on 16 GB VRAM.
3. Persian G2P design and its license posture.
4. Whether to use MIDDLE-quality segments (about +43% data, noisier transcripts).
