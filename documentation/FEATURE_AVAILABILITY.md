# Feature Availability

Phase 3 (2026-12-16). The evidence labels are defined in [DATASET_INSPECTION_REPORT.md §1.1](DATASET_INSPECTION_REPORT.md#11-evidence-levels-used-in-every-phase-3-document).

**Status values:**
- **Provided**: present in the released files
- **Derivable**: can be computed from what is provided, with the stated caveat
- **Not available**: neither provided nor soundly derivable
- **PENDING**: depends on inspecting the downloaded files

---

## 1. MPIIFaceGaze

| Feature | Status | Evidence | Notes |
|---|---|---|---|
| Face images | Provided | OFFICIAL | Background blocked out. Format and resolution are PENDING. |
| Six 2D facial landmarks (4 eye corners, 2 mouth corners) | Provided | OFFICIAL | `pXX.txt` dims 4–15 |
| Dense eye landmarks or iris contour | Derivable | — | By running MediaPipe on the images. This is our own estimate, not ground truth. |
| Pupil-centre annotations | Provided for 37,667 images; **file location PENDING** | OFFICIAL / PENDING | Not among the 28 documented dims |
| 3D head pose (rotation, translation) | Provided | OFFICIAL | dims 16–21. Estimated from a 6-point face model, not measured. |
| 3D gaze target and face centre | Provided | OFFICIAL | dims 22–27 |
| **3D gaze direction (ground truth)** | Derivable (exactly) | OFFICIAL | gt − fc, then pitch/yaw angles. **This is the label for Task A.** |
| On-screen gaze point (pixels) | Provided | OFFICIAL | dims 2–3, with screen size and monitor pose in `Calibration/` |
| Camera intrinsics | Provided | OFFICIAL | `Camera.mat`. Needed for gaze data normalisation. |
| Fixations / saccades | **Not available** | — | Independent still images, no time series |
| Blink labels | Not available | — | Eye openness could be estimated from landmarks (our estimate, unlabelled) |
| Pupil diameter or dilation | **Not available** | — | Only pupil *centres* are annotated |
| Emotion, stress, workload labels | **Not available** | — | — |

## 2. RAVDESS (speech audio)

| Feature | Status | Evidence | Notes |
|---|---|---|---|
| Audio recordings | Provided | OFFICIAL | 1,440 WAV files, 16-bit, 48 kHz. Channel count PENDING. |
| Emotion labels (8 classes) | Provided | OFFICIAL | From file names. Neutral has 96 files, the others 192 each (DERIVED). |
| Emotional intensity (normal, strong) | Provided | OFFICIAL | Neutral has normal intensity only |
| Actor identifiers (01–24) and sex | Provided | OFFICIAL | Odd IDs are male, even IDs female. **Needed for actor-independent splits.** |
| Statement and repetition | Provided | OFFICIAL | Two fixed sentences, so lexical content carries no emotion information |
| MFCCs | Derivable | — | librosa (TD-14) |
| Pitch (F0) | Derivable | — | librosa YIN or pYIN. Undefined in unvoiced frames, so these must be masked rather than set to zero. |
| RMS energy | Derivable | — | — |
| Spectral features (centroid, bandwidth, roll-off, flatness, ZCR) | Derivable | — | — |
| Prosodic summaries (F0 mean, range and variability; energy variability; voiced ratio) | Derivable | — | Clips are only about 3–4 s (PENDING), so these summaries are coarse |
| Speaking rate or pauses | Derivable, with limited value | — | A single short sentence per clip |
| Arousal or valence scores | **Not available** | — | Only categorical emotion and intensity |
| Stress, deception, workload | **Not available** | — | — |

## 3. Multi-TPC

| Feature | Status | Evidence | Notes |
|---|---|---|---|
| Audio recordings, one per participant slot | Provided | OFFICIAL | 44.1 kHz WAV. Bit depth, channels and crosstalk are PENDING. **The 02-11-2022 audio is anomalous** (inspection report I-1). |
| Eye-tracking gaze angles (2 columns, degrees, 60 Hz) | Provided | OFFICIAL + AUTHOR-CODE | **Head-relative** angles derived from the scene-camera pixel gaze point (assumed 92°×67° FOV). Column order: see I-4. |
| Raw (not gap-filled) gaze | Provided for 12-15-2021 only | OFFICIAL | Format PENDING |
| Proportion of gaze that was interpolated | **Not available** for gap-filled sessions | AUTHOR-CODE | Interpolated samples are not flagged. It could only be estimated for 12-15-2021 from the raw files. |
| Pupil diameter or dilation | **Not available** | — | Not in the release |
| Blink events | **Not available** | — | Not in the release. Gaps were spline-filled, so blink-related losses are hidden. |
| **Fixations / saccades** | **Derivable, approximately** | — | By velocity thresholding (I-VT) on 60 Hz head-relative angles. Limits: 60 Hz is coarse for saccades; spline filling smooths them; the angles come from an assumed-FOV conversion. Fixation duration and dispersion are usable; saccade peak velocity and amplitude are not reliable. |
| Gaze direction relative to the conversation (left listener, right listener, neither) | Provided | AUTHOR-CODE | `P{n} Gaze` labels, computed from gaze plus mocap |
| Dwell time per target | Derivable | AUTHOR-CODE | Run lengths of the `P{n} Gaze` labels |
| Timestamps | Implicit (row ÷ 60 Hz) for frame files; explicit `HH:MM:SS.fff` for words | AUTHOR-CODE | No absolute clock. Alignment assumes a common start. |
| **Speaking activity** (0 silent, 1 speaking, 2 verbal backchannel) | Provided | AUTHOR-CODE | From auto-caption sentence timings (I-5). Turn onsets and offsets are derivable. |
| Word-level transcripts with times | Provided | OFFICIAL + AUTHOR-CODE | **Automatic captions, not verified transcripts.** May contain recognition errors. |
| Prosody (F0, intensity) | Provided | AUTHOR-CODE | Praat, 10 ms step. The columns and rate in the released file are PENDING. We can also recompute it from the WAVs. |
| MFCC and spectral features | Derivable | — | From the WAVs |
| Head nods / head shakes | Provided, **algorithmic** | AUTHOR-CODE | Derived from mocap head angles (I-6). These are pseudo-labels, not manual annotations. |
| Full-body motion (joint angles) | Provided | OFFICIAL | Not used as a model input: our app has no motion capture |
| "Conversational state labels" | Provided, as the speaking-state columns above | AUTHOR-CODE | No other state taxonomy (such as dialogue acts or turn types) is released |
| Video | **Not available** | OFFICIAL | No camera footage is released |
| Emotion, stress, deception, cognitive workload, clinical labels | **Not available** | — | — |

## 4. Summary: features the project must not claim

| Claim | Why not |
|---|---|
| Pupil dilation or pupillometry | No dataset provides pupil size |
| Cognitive workload, stress, deception, diagnosis | No dataset provides these labels |
| Accurate saccade dynamics | MPIIFaceGaze has no time series. Multi-TPC is 60 Hz and spline-filled. Webcam input is about 30 fps and noisy. |
| Emotion of conversational speech | Emotion labels exist only for acted RAVDESS clips. Multi-TPC has none. |
| Blink-based measures validated against ground truth | No blink labels in any dataset |
