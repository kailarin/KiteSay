# KiteSay engineering notes

**English** · [فارسی](ENGINEERING-NOTES.fa.md)

KiteSay is a Persian text-to-speech project. These notes explain how we diagnosed problems, what we tried, and what made it into the implementation. The examples and figures belong to the experiments described alongside them. The [v0.2.0 public narrator guide](https://github.com/kailarin/KiteSay/blob/v0.2.0/docs/PUBLIC-NARRATOR.md) covers installation and open weights.

## Training data and text

### Choosing a narrator model

The initial design considered training StyleTTS2 from scratch, using a lighter VITS-family model, and adapting Kokoro for Persian. Training from scratch depended on a hardware and training-time pilot. The design records trade-offs for these options, with no head-to-head trial recorded for that choice.

The implemented path started from the Ava reference and adapted its speaker representation and decoder with ManaTTS recordings. On 12 held-out recordings, the speaker embedding for the selected adaptation step scored 0.608 in cosine similarity, compared with 0.560 for the reference profile. That experiment measured speaker similarity. The selected narrator uses the blended step-60 acoustic checkpoint with separate speaker, pitch-accent and word-timing assets. [Initial design](DESIGN.md#model-options) · [Acoustic comparison](../results/persian-phase2/mana-acoustic-comparison.json) · [Selected profile](../results/persian-phase2/evaluation-selected-voice-confirmation/voice-one.json)

### Preparing ManaTTS without breaking old comparisons

Loading audio in bulk put pressure on memory. Writing files directly to the destination could leave a manifest from one run alongside audio from another. The preparation script reads Parquet batches in order and publishes the audio and manifest together as a completed generation.

A newer duration check also exposed three exceptions in the historical 1,574-clip corpus. Their recorded and decoded durations differed by 25.01 to 210.00 ms. The original audio and manifest were reproduced and preserved by checksum. Fresh preparations reject a difference greater than 15 ms. Keeping the original corpus gives historical scores a stable reference while applying the stricter check to new data. [Historical corpus](DESIGN.md#حفظ-مجموعهٔ-تاریخی-مانا) · [Preparation script](../prep/prepare_manatts.py)

### Preserving meaning through normalization

An early Persian grapheme-to-phoneme tool failed to build in the project's Python 3.14 environment because of older dependencies. The implemented Persian pipeline runs on Python 3.10 and uses the Ava frontend, a Persian pronunciation model and local rules. Rules use context to read dates, identifiers, units, amounts and technical terms. For document input, the pipeline marks structured expressions before splitting long passages so it can choose a boundary outside a formula, code fragment or amount.

The same distinction matters in tests. A clean-looking normalized string can lose a quantity or operator. Compare the intended reading with the spoken text and phonemes before inspecting the waveform. The remaining examples include attached fractions, two-part versions and ezafe at a language boundary. [Persian evaluation guide](PERSIAN-EVALUATION.md) · [Structured reading rules](../results/persian-phase2/spoken_text.py) · [Specialty lexicon](SPECIALTY-LEXICON.md)

## Narrator quality and decoder experiments

### Pauses, accent and timing

Uniformly trimming single-utterance edges reduced silence but worsened character error from 4.86% to 5.35% in that trial, including recognition of a year. The trial was reversed for ordinary synthesis. Disabling learned timing reduced word errors in a separate comparison while leaving the periodic lines in the spectrum. Removing learned accent increased pitch variation and recognition errors. Switching all utterances to narration shortened median pauses from 465 to 250 ms but increased recognition errors in that comparison. The selected profile retained dialogue delivery with learned accent and timing. Narration remains a separate delivery mode.

Quotation pauses had a different cause. Normalization removed the quotes before the shared-speaker path decided where to pause. We restored the original quotation marks for boundary decisions. In one matched example, digital silence around the quotation changed from 274 and 350 ms to 120 and 150 ms, with the spoken portion unchanged. A separate comma-pause comparison still has a recognition discrepancy under review. [Experiment log](tts-quality/EXPERIMENT_LOG.md) · [Prosody tests](../results/persian-phase2/test_prosody.py) · [Comma-pause investigation](KNOWN-ISSUES.md#issue-17)

### Tracking down periodic roughness

Listeners reported roughness during speech and near pauses. The tested clips had no clipped samples, and spectral lines appeared at multiples of 40 Hz, corresponding to 600 samples at 24 kHz. The lines were already present in the decoder's raw output. At sentence joins, the inserted pause was digital silence and the repetition came from the low-level waveform next to it.

| What we tried | What happened |
| --- | --- |
| Subtracting an average repeating pattern | Some peaks became stronger and 1.93 dB of line prominence remained. This approach was dropped. |
| Slightly varying the delay in the high band | The lines weakened, but the measured bandwidth narrowed on the selected weights. The filter stayed experimental. |
| Using the step-480 weights with that filter and the quotation fix | The candidate improved results on 12 held-out texts and failed the strict comparison on a separate 197-case set. The selected weights stayed at step 60. |
| Targeting the correlated components of adjacent frames and protecting pause boundaries | Later trials targeted quiet regions, breathy h-onsets and pause edges. The selected profile now enables adaptive frame-tone suppression, enhanced h-onset softening, quiet-tone reduction and pause-edge cleanup. |

In one 197-case comparison with the earlier default, mean 40 Hz line prominence fell from 2.70 to −0.18 dB. The recorded listening review supported enabling the four targeted treatments. The strict comparison with the trial profile before edge cleanup still flagged regressions on 14 texts. Those comparisons use different baselines, so both results matter when assessing the change. [Measurements and listening evidence](KNOWN-ISSUES.md#issue-1) · [Noise-processing implementation](../results/persian-phase2/decoder_noise.py)

### Trying new waveform decoders

To test whether a different waveform generator could help, we built two compact candidates on the same aligned narrator features. One used finite impulse response (FIR) resampling and the other used complex time-frequency processing. On 197 audio cases, the reference, FIR and time-frequency versions had 742, 731 and 750 word edits. The two candidates had at least one worse metric on 51 and 61 cases respectively. The aggregate improvement from FIR was insufficient for promotion. Later trials explored human-derived timing and a two-band decoder. These remain experimental evaluation paths.

We also isolated timing from recognition when testing phrases such as *ru-ye barge do khat nevesht* (“wrote two lines on the sheet”). The boundary tool inserts a fixed silence and compares alignment evidence before and after recomputation. A rule for counted phrases is available as an opt-in synthesis option. Its 197-case text and phoneme check and its 30-case audio experiment measured different aspects of the change. [Decoder evaluation](../results/persian-phase2/assess_trial_vocoders.py) · [Two-band decoder](../results/persian-phase2/voiced_decoder.py) · [Boundary experiment](../results/persian-phase2/check_boundaries.py)

## Multilingual speech

Switching voices midway through a Persian–English sentence disrupted continuity. The shared-speaker path sends Persian and English phonemes to the same narrator within a supported span. The public profile uses eSpeak NG for other languages. Explicit language tags help where a short name or foreign word is ambiguous.

We evaluated OmniVoice as a separate research path with the same text and a fixed synthetic voice reference. It scored better on recognition and had weaker periodic spectral lines on the 30 development texts. Its recorded weight usage terms and dependence on a reference voice kept it out of the public narrator. [Multilingual reading guide](PERSIAN-EVALUATION.md#خواندن-متن-چندزبانه) · [Research comparison](tts-quality/EXPERIMENT_LOG.md)

## Evaluation and listening tests

### Separating speech errors from recognizer errors

On 12 matched texts, two automatic quality scores ranked synthetic audio above human recordings. A third score detected added noise and still ranked the synthetic speech higher. These scores were set aside as criteria for selecting the more natural voice. The project approved independent spoken references for 197 cases, records recognizer settings, and reports raw word edits, character edits and spacing-tolerant word edits separately.

For short vowels and ezafe, the pipeline compares two text recognizers with alignments of competing readings on the same waveform. A frame-level classifier adds evidence, and the Hambam recordings provide human phonetic labels for calibration and validation. An independent phoneme recognizer can decode without the text or preassigned phone boundaries. In matched 197-file reports, adding it moved three samples out of the review category and into suspected recognizer error. The two cases flagged as potential speech errors stayed the same. These labels guide review and still require listening where evidence is uncertain. [Spoken references](../bench/spoken-references.json) · [Phonetic evaluation guide](PERSIAN-EVALUATION.md#تشخیص-منشأ-اختلاف-آوایی) · [Independent recognizer](../results/persian-phase2/phone_recognizer.py)

### Making preference tests interpretable

We chose the candidate before inspecting the final cases, balanced the order of A and B, matched loudness, and tied each ballot to its test identifier. In the default-comparison pack, 33 of 36 pairs were byte-identical and the three different pairs all drew ties. Putting three seeds for each of 12 texts on one ballot also repeated the same sentences. Random ordering kept the repeats in the ballot. The count of distinct texts and distinct audio pairs is therefore essential when interpreting preferences.

The test builder verifies waveforms when building a pack, and the scorer checks the ballot identifier. Verifying the served waveform, checking both sides played and recovering incomplete ballots remain separate issues. [Pack builder](../eval/blind.py) · [Scorer](../eval/score_votes.py) · [Listening evidence](KNOWN-ISSUES.md#issue-8)

## Reproducibility and performance

| Problem | Decision and evidence |
| --- | --- |
| French speech varied between runs | The persistent VITS worker now supplies seeded noise explicitly. A test compares repeated synthesis within one worker and after a restart. |
| A cached or archived file could change in place | Preparation caches use content hashes. A resumed evaluation checks archived waveform hashes and regenerates missing or mismatched audio. |
| A result or asset bundle could be incomplete | Benchmark outputs are published as one completed generation. The narrator bundle checks required files and checksums. CI can run portable checks separately from the full asset-backed suite. |
| Repeated recognition and scoring consumed time and memory | Reuse is keyed by the full recognizer configuration. On six baseline clips it reduced calls from six to four. A rolling edit-distance buffer preserved scores for 1,643 transcript pairs. |
| Large evaluations repeatedly loaded weights or cached too much audio | Reference weights are loaded once and large inputs are hashed incrementally. Segment and multilingual caches have byte budgets and spill exact sample values to disk. |
| Reverse phoneme alignment computed an unused path | The reverse calculation now returns the score alone. Scores and acceptance decisions matched on two corpora, with a recorded replay time of 27.79 seconds compared with 42.45 seconds before the change. |

[Evaluation checklist and measurements](EVALUATION-IMPROVEMENT-CHECKLIST.md) · [Asset checks](../scripts/persian_assets.py) · [French worker test](../scripts/test_french_worker.py) · [CI workflow](../.github/workflows/checks.yml)

## Known issues

Issue numbers match the source register. Each entry gives the strongest recorded observation and the resulting status or acceptance condition. [Detailed issue register (Persian)](KNOWN-ISSUES.md)

| Issue | Evidence and status |
| --- | --- |
| [1. Periodic roughness](KNOWN-ISSUES.md#issue-1) | Four targeted treatments are active. The strict recognition discrepancy remains recorded. |
| [2. Missing ezafe](KNOWN-ISSUES.md#issue-2) | An explicit vowel helped in *qarâr-e mâ*. Some spellings before English still lost the link. Both implicit ezafe and written forms at language boundaries need coverage. |
| [3. Ambiguous colloquial “behet”](KNOWN-ISSUES.md#issue-3) | Adding vowel marks recovered “to you.” The same spelling can mean “astonishment,” so a blanket substitution would break a valid reading. Contextual disambiguation is open. |
| [4. Unclear initialisms](KNOWN-ISSUES.md#issue-4) | The SMS example had separate letter names but no ezafe, and two recognizers and a listener struggled. The contribution of linking and timing is unresolved. |
| [5. Weak consonant in “cherâgh-hâ”](KNOWN-ISSUES.md#issue-5) | The planned consonant was present and the larger recognizer recovered the phrase. Its audible clarity still needs a listening check. |
| [6. Roughness on “hanuz”](KNOWN-ISSUES.md#issue-6) | Both sides contained the same word waveform. Test it independently at the beginning and middle of an utterance. |
| [7. Repeated scenarios](KNOWN-ISSUES.md#issue-7) | Three seeds repeated each text. Balance seeds across ballots and count distinct texts. |
| [8. Identical pairs](KNOWN-ISSUES.md#issue-8) | The default comparison had 33 identical pairs out of 36. Treat identical pairs as controls or account for them separately in the preference denominator. |
| [9. Hyphen between numbers](KNOWN-ISSUES.md#issue-9) | Some ranges and phone numbers before a period caused synthesis to stop. Classify ranges, subtraction and phone numbers before phonemization. |
| [10. Attached fraction](KNOWN-ISSUES.md#issue-10) | A value with an attached half and the corresponding integer produced identical audio. Test that the full value is recoverable from speech. |
| [11. Phone numbers and codes](KNOWN-ISSUES.md#issue-11) | Small changes to the surrounding wording changed the reading mode. Preserve digit order and leading zeros in code and phone contexts. |
| [12. Letter names in email addresses](KNOWN-ISSUES.md#issue-12) | A and E mapped to the same phonemes in addresses but were distinct in some codes. Verify the difference with minimal address pairs. |
| [13. Period without a space](KNOWN-ISSUES.md#issue-13) | Adjacent sentences merged. Add coverage for sentence breaks while preserving decimals, addresses and abbreviations. |
| [14. The month Mehr](KNOWN-ISSUES.md#issue-14) | A year or explicit month name made the reading correct. Distinguish calendar contexts without a year from the noun meaning “stamp.” |
| [15. Two-part versions](KNOWN-ISSUES.md#issue-15) | A Latin prefix split away from a two-part version. Use “point” in version contexts while preserving decimal readings. |
| [16. Formula scoring](KNOWN-ISSUES.md#issue-16) | Punctuation and unsupported operators made different expressions score as equal. A correction needs score versioning and symmetric rescoring. |
| [17. Comma pauses](KNOWN-ISSUES.md#issue-17) | The smaller recognizer reported more edits on two cases. The larger recognizer did not reproduce the difference. The strict check and listening review are still open. |
| [18. Silence around a single utterance](KNOWN-ISSUES.md#issue-18) | Uniform trimming degraded recognition. A future treatment needs to preserve quiet consonants, final syllables and question intonation. |
| [19. Modified listening pack](KNOWN-ISSUES.md#issue-19) | After a file was replaced or removed, the page still accepted the pack under its old identifier. Verification at playback remains open. |
| [20. Previous pair keeps playing](KNOWN-ISSUES.md#issue-20) | Simulated navigation in the blind form left system playback on the previous pair. The sample-comparison page has separate stop behavior. |
| [21. Ballot saves without both sides playing](KNOWN-ISSUES.md#issue-21) | Selecting every answer enabled saving even after one requested playback. Record response, playback status and uncertainty separately. |
| [22. Local page stops responding](KNOWN-ISSUES.md#issue-22) | Restarting the local server restored the page and audio. The earlier cause and persistence across sessions remain open. |
| [23. Unfinished ballots are lost](KNOWN-ISSUES.md#issue-23) | Pair navigation preserved answers in memory, but reloading cleared them. A recoverable draft needs to be bound to the test identifier. |

## Reproducing a change

Start with one failing input and a nearby input that works. Compare the spoken text, phoneme sequence, timings and waveform in that order. Keep the voice, seed, device, recognizer and playback loudness fixed when comparing two changes. For a performance change intended to preserve behavior, verify waveform hashes and scores against the baseline. Use fresh examples and matched-loudness listening when the claim concerns clarity or naturalness. [Reproduction commands](KNOWN-ISSUES.md#بازتولید-و-کنترل-پس-از-تغییر) · [Full test entry point](../scripts/check_all.sh)
