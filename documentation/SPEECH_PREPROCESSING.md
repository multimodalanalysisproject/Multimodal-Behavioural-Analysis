# Speech Preprocessing: Audio I/O, Resampling, VAD, Denoising

Phase 5, Task 1 (2026-12-26). This covers the first Phase 5 row of [DEVELOPMENT_ROADMAP.md](DEVELOPMENT_ROADMAP.md): "Audio I/O, resampling, VAD, optional denoising". It implements SPCH-1, SPCH-2 and SPCH-3 of [REQUIREMENTS.md](REQUIREMENTS.md). No features are computed and no model is trained.

**Status:** implemented and tested on synthetic audio. **Not yet run on RAVDESS or on microphone recordings**, because neither was available on the machine used. All thresholds are starting values (§6).

## 1. Pipeline

```
file → decode and validate → mono → resample to 16 kHz → VAD → denoise (optional) → feature stage
```

| Module in `ml/src/mba_ml/features/speech/` | Purpose | Main functions |
|---|---|---|
| `audio_io.py` | Decode, validate, downmix, resample | `load_audio`, `prepare_samples`, `to_mono`, `resample` |
| `vad.py` | Find speech segments | `detect_speech` |
| `denoise.py` | Spectral gating | `denoise` |
| `preprocess.py` | Runs the steps; configuration; command line | `preprocess_file`, `preprocess_samples` |

Settings: `ml/configs/speech_preprocessing.yaml`. They equal the built-in defaults, which a test checks. Unknown settings are errors.

```bash
uv run python -m mba_ml.features.speech.preprocess recording.wav
uv run python -m mba_ml.features.speech.preprocess --denoise recording.wav
uv run python -m mba_ml.features.speech.preprocess --config ml/configs/speech_preprocessing.yaml --output report.json folder/
```

The JSON report holds the source format, levels, segments and warnings, and no audio. The exit code is 1 if any file was rejected.

## 2. Loading and resampling

- **Formats:** WAV, FLAC, OGG and MP3, through `soundfile`. WebM and MP4 must be converted with ffmpeg first, which is the backend worker's job (SYSTEM_ARCHITECTURE.md).
- **Sample rate and channels** are read from each file, never assumed.
- **Stereo** is averaged to mono. If the channels cancel (the downmix is more than 9 dB below the louder channel), the result carries the warning `channels_cancel`.
- **Resampling:** `soxr` at HQ quality, the engine librosa uses by default. The output has ceil(n × target / source) samples and no delay.
- **Levels are not changed.** Trimming and the −23 dBFS normalisation (PREPROCESSING_STRATEGY.md §2, steps 4 and 5) are RAVDESS-specific and are left to Task 2.

Unusable audio raises `AudioError` with one of these codes:

| Code | Meaning |
|---|---|
| `not_found`, `empty`, `undecodable` | No file, no samples, or corrupt or unsupported data |
| `truncated` | The file is shorter than its header says. libsndfile alone would read a cut-off WAV without complaint. |
| `too_short`, `too_long` | Under 0.3 s, or over the optional limit |
| `sample_rate_too_low` | Below 8 kHz |
| `non_finite` | NaN or infinite samples |
| `silent` | Peak below −60 dBFS after removing DC |

Warnings do not stop processing: `clipping` (over 1% of samples), `channels_cancel`, `upsampled`, `no_speech`, `noise_profile_includes_speech`.

## 3. Voice activity detection

Energy-based, as PREPROCESSING_STRATEGY.md §3 specifies. The steps are listed at the top of `vad.py`. Main settings: 25 ms frames every 10 ms, 80 Hz high-pass, threshold 8 dB above the recording's 10th-percentile level. Gaps under 200 ms are merged (DATASET_ANALYSIS.md §5.1), runs under 100 ms are dropped, and 50 ms of padding is added at both ends.

- **Not causal.** The threshold uses the whole recording. That is valid for RAVDESS clips and finished app recordings. It is **not allowed** for Multi-TPC model inputs or the pause baseline, which need the separate causal track 5b (Phase 6, not implemented). The same applies to resampling, which looks a few milliseconds ahead.
- **Pauses** measured between segments are up to 100 ms shorter than the real ones because of the padding. Task 2 must allow for this in the pause features (SPCH-5), for example by setting `pad_ms: 0`.

## 4. Denoising

Stationary spectral gating with `noisereduce` (TD-15). **Off by default**; enable it with `denoise.enabled: true` or `--denoise`. Whether it was applied is logged and stored in the result, and the original audio is kept next to the denoised audio.

- **The noise profile** comes from the parts the VAD marks as non-speech. With less than 0.5 s of them, the whole recording is used and a warning is added.
- **VAD runs before denoising**, not after it as drawn in SYSTEM_ARCHITECTURE.md. The segments are then the same with denoising on or off, and artefacts of the gate cannot be mistaken for speech.
- **Smoothing over frequency is switched off.** It is on by default in `noisereduce` (500 Hz) and removed part of the voice. Measured on the synthetic voice of the unit tests, strength 0.8:

| SNR | Mask smoothing | Noise reduction | Change in speech level |
|---|---|---|---|
| 20 dB | 500 Hz, 50 ms (library default) | 13.2 dB | −2.0 dB |
| 20 dB | time only, 50 ms (**used**) | 12.7 dB | −0.1 dB |
| 10 dB | 500 Hz, 50 ms (library default) | 13.2 dB | −3.3 dB |
| 10 dB | time only, 50 ms (**used**) | 12.7 dB | −0.4 dB |

Denoising must be set the same way for training and inference. RAVDESS is studio audio, so the plan is to leave it off there.

## 5. Evidence

- **Unit tests:** `ml/tests/test_speech_preprocessing.py`, 89 tests on synthetic audio with known answers.
- **Informal check on synthesized speech** (Windows text-to-speech, two RAVDESS sentences with a pause, white noise added, one noise seed). This is not a dataset result:

| SNR | Samples labelled the same as in the clean version |
|---|---|
| 30, 20, 10, 5 dB | 99.5%, 97.7%, 95.8%, 95.0% |
| 0 dB | 52.1%: most of the speech is missed |

## 6. Limitations

1. **Thresholds are not validated on real data.** RAVDESS clips can be quiet, so the −60 dBFS silence limit and the −65 dBFS absolute VAD floor need checking on all 1,440 files before Task 2 relies on them.
2. The VAD detects level changes, not speech. Music, laughter, typing or other people's voices can count as speech. A steady sound does not.
3. Speech close to the noise level (about 0 dB SNR) is mostly missed. Noise that changes during a recording shifts the threshold for all of it.
4. Denoising handles steady noise only. Its effect on F0 and MFCCs has not been measured; do this in Task 2 before turning it on anywhere.
5. The whole file is held in memory. Set `max_duration_s` where uploads are not limited otherwise.
