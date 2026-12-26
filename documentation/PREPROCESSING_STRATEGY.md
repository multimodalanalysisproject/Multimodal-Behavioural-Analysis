# Preprocessing Strategy

Phase 3 plan (2026-12-16). The preprocessing itself is implemented in Phases 4–6. These rules apply to every dataset:

1. **Raw files are read-only.** Every output goes to `interim/` or `processed/` (see [§5](#5-storage-layout)).
2. **Identity is preserved.** Every record carries its dataset, person or slot, session and source file through every step.
3. **Everything is configured and logged.** Each step reads a YAML config. Its parameters, input checksums and code version are written next to its outputs in a `preprocess_meta.json`.
4. **Nothing is fitted on test data.** Normalisation statistics, PCA and similar steps are fitted on training folds only, inside the training code, not during preprocessing.
5. **Gaps are never filled silently.** Missing data is marked with masks. Any interpolation we add is recorded per sample.

---

## 1. MPIIFaceGaze

| Step | Action | Validation |
|---|---|---|
| 1. Load and validate | Parse `pXX.txt` (28 columns). Check numeric fields and that every listed image exists. | Verification report: zero missing images and correct column counts, or a documented exclusion list |
| 2. Gaze label | Gaze vector = gt − fc in camera coordinates (OFFICIAL definition) | Unit tests on geometry (already present). Confirm the sign convention on sample images. |
| 3. Data normalisation | Warp each face into a normalised virtual camera (fixed distance and focal length, roll removed) using the head pose and `Camera.mat` intrinsics. Rotate the gaze vector with the same rotation. This is the standard approach for this dataset (Zhang et al.). | Visual check of 20 random normalised crops per participant. The rotated gaze must still point at the target. |
| 4. Resize | Normalised face to 224×224 (ImageNet backbone). Keep 8-bit RGB. | Format check |
| 5. Pixel normalisation | ImageNet mean and standard deviation | — |
| 6. Pitch/yaw | Convert the normalised 3D gaze vector to (pitch, yaw) in degrees | Round-trip test (vector → angles → vector) |
| 7. Augmentation (training only) | Colour jitter, small blur. **No horizontal flip** unless the yaw sign is flipped too. | — |
| 8. Pupil annotations | Loaded only if their location is confirmed. Used for evaluation or analysis, not as a target. | Verification report (pupil files) |

Outputs: `processed/eye/mpiifacegaze/<pXX>.npz` (crops, labels, head pose, source path) plus `preprocess_meta.json`.

## 2. RAVDESS

| Step | Action | Validation |
|---|---|---|
| 1. Load and validate | Parse every file name (strict). Check the actor folder against the actor ID. | Verification report: 1,440 files, design counts match |
| 2. Sample rate | Verify 48 kHz, then resample to **16 kHz** (matches the app) with a high-quality resampler | Header check before, length check after |
| 3. Channels | Downmix to mono if any file is stereo (count reported) | Channels in the report |
| 4. Trim | Remove leading and trailing silence with an energy threshold (top_db = 30, recorded). Keep a minimum length. | Duration statistics before and after |
| 5. Loudness normalisation | Normalise each clip to −23 dBFS RMS. Peak-limit to avoid clipping. | Check for clipping |
| 6. Segmentation | One clip = one sample. For fixed-length models, pad or crop to 3.5 s (measured percentile; final value set from the data). | Share of cropped clips reported |
| 7. Features | Log-mel (64 bands, 25 ms window, 10 ms hop), MFCC (40), F0 (pYIN, 60–500 Hz, NaN when unvoiced plus a voicing mask), RMS, spectral centroid, bandwidth, roll-off and flatness, ZCR | Feature-shape tests. Pitch test on synthetic tones (already present). |
| 8. Label encoding | Fixed mapping emotion code → index 0–7 (01→0 … 08→7), stored in metadata. Intensity as a separate field. | Inverse-mapping test |
| 9. Augmentation (training only, after splitting) | Additive noise (SNR 10–30 dB), gain, mild reverberation, small pitch or tempo changes | — |

Outputs: `processed/speech/ravdess/features_<config>.npz` plus `labels.csv` (file, actor, sex, emotion, intensity, statement, repetition).

## 3. Multi-TPC

| Step | Action | Validation |
|---|---|---|
| 1. Session acceptance | Run the verification checks (gates C1, C2, C5) and mark each of the 23 archive sessions ACCEPT, ACCEPT WITH WARNING or EXCLUDE ([MULTITPC_VERIFICATION_PROTOCOL.md §3](MULTITPC_VERIFICATION_PROTOCOL.md#3-session-inventory-and-status)). The 02-11-2022 sessions start as EXCLUDE (I-1). 12-15-2021 is assessed separately (I-3). | List of all sessions with status and reasons |
| 2. Common timeline | Index frame *k* = time *k*/60 s for gaze, annotations and mocap. Audio sample *i* = time *i*/*rate* s, with *rate* read from the file's WAV header (48 kHz for most files, 16 kHz for 02-11-2022; never assumed). Cut every stream to the **verified common length**, using the frame and sample boundaries recorded by check A4, with no stretching or shifting. | Checks A1–A6 (protocol §5). Length spread above 1 s excludes the session unless A4 verified a common start ([AUDIO_ALIGNMENT_REPORT.md §4](AUDIO_ALIGNMENT_REPORT.md#4-verified-sessions-with-a-length-mismatch-trimming-boundaries)). |
| 3. Audio | Load each participant's WAV and read its sample rate and channel count from the header. Downmix stereo to mono. Resample to 16 kHz from the file's own rate (48 kHz → 16 kHz; the 02-11-2022 files are already 16 kHz mono). Estimate crosstalk (energy correlation between channels during single-speaker frames). | Crosstalk report |
| 4. Speech features | Same features as RAVDESS (10 ms hop). Then aggregate to the **30 Hz** model grid by averaging blocks of 10 ms frames into 33.3 ms bins. F0 is averaged over voiced frames only, with a voicing ratio. | Grid-alignment test |
| 5a. Voice activity, **offline labelling track** | Energy-based voice activity per channel, with the threshold set from the whole recording's energy distribution. **Used only for offline label generation and label validation**, never as a model input or in the pause baseline. | Compare with the caption-based speaking state and the manual sample (gate C3) |
| 5b. Voice activity, **causal track** | Energy-based voice activity per channel, with the threshold at each time set only from energy up to that time. **The only voice-activity track allowed in model inputs and the pause baseline.** Stored under a separate name from 5a. | Future-data leakage test (MODEL_EVALUATION_PLAN §6.1). Agreement with 5a is reported. |
| 6. Gaze | Read the column order (I-4) from an explicit setting, recorded as CONFIRMED or UNRESOLVED, with **no default**. It is confirmed only by the multi-evidence rule in protocol §4, never by value ranges alone. Treat `NaN` as missing (mask). Remove physiologically impossible samples (above 1000°/s) and mark them missing. **Don't re-interpolate.** Missing samples stay masked, and any gaps added for model input are filled by forward-fill with a mask channel. | Missing-sample percentage per participant. Processing stops if the order setting is absent. |
| 7. Gaze features | Task A2 features computed at 60 Hz, then aggregated to 30 Hz. **If the column order is UNRESOLVED, axis-invariant features only** (combined speed, total dispersion, fixations, distance from the running median). | Unit tests on synthetic gaze traces, including that swapping the columns leaves the axis-invariant features unchanged |
| 8. Annotations | Read `P{n} audio`, `P{n} Gaze` and the gesture columns. Check value sets. Downsample to 30 Hz by taking the label at the frame nearest each 30 Hz bin centre. | Value-set check. Label counts preserved within ±1%. |
| 9. Windows | Build prediction points with `turn_onset_windows` (and the Task D equivalent). For each point, store `session, date, slot, t0, label` and the slice indices of the 4 s context. **Features are not copied per window.** | Window counts per session |
| 10. Feature normalisation | No global normalisation in preprocessing. Training uses training-fold statistics. Per-recording z-scoring uses **only past data** (running statistics) to stay causal. | Two leakage tests: changing test-fold data doesn't change any training input, and changing audio or gaze after *t₀* doesn't change any input at or before *t₀* (MODEL_EVALUATION_PLAN §6.1) |

**Causality rule for Multi-TPC:** audio features, gaze features, voice activity, pause-baseline features and normalisation statistics for a prediction at *t₀* use only samples up to *t₀*. This also applies to analysis frames, filters, resampling, pitch tracking and 30 Hz bins, none of which may reach past *t₀*. Labels describe the future by design, so they may be built offline, but nothing from the labelling track may enter the inputs.

**RAVDESS is different:** it is an offline task on complete clips, so the whole-clip steps in §2 (trimming, loudness normalisation, pitch tracking) remain appropriate.

Outputs: `interim/combined/<session>/` (aligned 30 Hz arrays, masks, labels) and `processed/fusion/<task>_windows.parquet` (index of prediction points).

## 4. Parameters recorded per run

Dataset version and archive MD5; code commit; config file and its hash; sample rates; feature settings (window, hop, bands); voice-activity thresholds; gaze velocity thresholds; session status list with reasons; gaze column order, its status and evidence; random seeds (for augmentation only); counts before and after each step.

## 5. Storage layout

```
<data root>/              # $MBA_DATA_DIR (this project: ~/mba-data); <repo>/data if unset
  raw/
    mpiifacegaze/         # Data.zip, readme.txt, changelog.txt, extracted/  (read-only)
    ravdess/              # Audio_Speech_Actors_01-24.zip, extracted/        (read-only)
    multi_tpc/            # Dataset.zip, extracted/                          (read-only)
  interim/
    eye/  speech/  combined/
  processed/
    eye/  speech/  fusion/
<repo>/data/
  splits/{eye,speech,fusion}/      # committed: ID lists only
  metadata/dataset_manifest.json   # committed: official facts, checksums, licences
  metadata/verification/*.json     # aggregate verification results
```

`raw/`, `interim/` and `processed/` are git-ignored. Raw datasets are never committed or uploaded.

**Location:** the repository is at `~/Projects/Multimodal-Behavioural-Analysis`. Large data is kept outside it, in `~/mba-data`, which is set through `MBA_DATA_DIR` in the git-ignored `.env` file (template: `.env.example`). Allow about 13 GB for the archives and extracted files. Neither folder should be moved into a cloud-synced location, because the raw datasets would then be uploaded.
