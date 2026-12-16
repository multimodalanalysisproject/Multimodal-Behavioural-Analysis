# Dataset Inspection Report

Phase 3, first pass (2026-12-16). This report records what is known about each dataset, where each fact comes from, and what still has to be checked in the downloaded files.

> **Status:** no dataset has been downloaded yet. Scripted downloads are not possible (see §1.2), so the team must download the archives manually. Once they are in place, `uv run python -m mba_ml.data.verify` measures most items marked **PENDING** and writes the results to `data/metadata/verification/`. This report will then be updated with the measured values. The Multi-TPC authors cannot be contacted, so its open questions follow the local procedure in [MULTITPC_VERIFICATION_PROTOCOL.md](MULTITPC_VERIFICATION_PROTOCOL.md). Some of those checks are not implemented yet (see its §9).

---

## 1. Method

### 1.1 Evidence levels used in every Phase 3 document

| Label | Meaning |
|---|---|
| **OFFICIAL** | Stated on the dataset's official page, its metadata export, or its official archive listing |
| **AUTHOR-CODE** | Established from the dataset authors' own public processing code or README. This describes how the data was produced, and still has to be confirmed in the files. |
| **REPORTED** | Reported in the authors' paper or the wider literature, and not checked by us |
| **DERIVED** | Calculated by us from OFFICIAL facts (for example, counts implied by the design) |
| **PENDING** | Unknown until the downloaded files are inspected, by the verification tool or by a manual check |
| **UNRESOLVABLE** | Not expected to be answerable from the released files. Treated as a permanent limitation. |
| **VERIFIED-FILES** | Measured by our tool on the actual downloaded files. *There are none yet.* |

### 1.2 Sources consulted and access constraints

| Source | Result |
|---|---|
| Zenodo record pages and archive previews (Multi-TPC, RAVDESS) | Read. The Multi-TPC preview gave the **complete file tree, 322 files**. The RAVDESS preview refused with "Too many files inside the ZIP file." |
| Zenodo REST API and direct file URLs, requested by script from this machine | **HTTP 403, "restricted due to unusual traffic".** We did not try to get around this, so archives cannot be inspected remotely or downloaded by script. |
| DaRUS dataset page and metadata export (MPIIFaceGaze) | Read. The `readme.txt` content requires accepting the dataset terms, which we did not do on the team's behalf. |
| CVF open-access page of the MPIIFaceGaze paper | HTTP 403. Not read. |
| Multi-TPC authors' GitHub repository (`MCMartinLee/Multi-TPC`, MIT licence) | Read in full: README files, `Utils/data.py`, and the annotation, gaze, caption and prosody scripts, plus the code cells of `Analysis.ipynb`. **Not executed.** |

### 1.3 Local status

| Dataset | Archive in `raw/` | Extracted | Verification report |
|---|---|---|---|
| MPIIFaceGaze | No | No | `data/metadata/verification/mpiifacegaze.json` ("not present") |
| RAVDESS | No | No | `data/metadata/verification/ravdess.json` ("not present") |
| Multi-TPC | No | No | `data/metadata/verification/multi_tpc.json` ("not present") |

Free disk space: about 61 GB. The archives total about 6.6 GB, and extraction needs roughly another 7 GB.

---

## 2. MPIIFaceGaze

| Item | Finding | Evidence |
|---|---|---|
| Identity | MPIIFaceGaze v1.0, DOI 10.18419/DARUS-3240, published 2023-03-14. Author: Andreas Bulling. | OFFICIAL |
| Files | `Data.zip` 957,192,215 bytes (MD5 `dcd051b5…be51`), `readme.txt` 3,765 B, `changelog.txt` 134 B | OFFICIAL |
| Content | Full-face images with the background blocked out. Landmark and pupil-centre annotations were added for **37,667 face images**: landmarks semi-automatically, checked by two annotators; pupil centres "annotated by two human annotators from scratch". | OFFICIAL |
| Participants | **Not stated** in the metadata. The literature commonly reports 15 participants with about 3,000 images each. | REPORTED (unverified) / PENDING (count `pXX` folders) |
| Sessions | Images were collected over days of everyday laptop use. The folder layout (for example `pXX/dayYY/`) is not documented. | PENDING |
| Image format / resolution | Not stated | PENDING |
| Annotation file `pXX.txt` | One row per image, 28 dimensions: (1) image path; (2–3) on-screen gaze target in pixels; (4–15) six 2D landmarks: four eye corners, two mouth corners; (16–21) 3D head pose, rotation and translation; (22–24) face centre `fc`, camera coordinates; (25–27) 3D gaze target `gt`, camera coordinates. **Gaze direction = gt − fc.** (28) which eye is used in the Zhang et al. 2015 evaluation subset. | OFFICIAL |
| Pupil-centre annotations | **Where they are stored is not documented.** No pupil column appears among the 28 dimensions. | PENDING (the tool searches for files named "pupil") |
| Calibration | Per participant: `Camera.mat` (intrinsics, distortion), `monitorPose.mat`, and a screen-size file (pixels and mm; the name is printed as `creenSize.mat` on the page) | OFFICIAL / PENDING (actual file name) |
| Timestamps | None documented. Images are independent samples, not a video. | OFFICIAL (by omission) |
| Participant identifiers | Folder names `pXX` (pseudonymised) | OFFICIAL |
| Personal data | "yes, but pseudonymized", collected with explicit consent | OFFICIAL |
| Missing data | Unknown | PENDING (rows, listed images missing on disk, non-numeric values) |
| Licence | CC BY-NC-SA 4.0, "only to be used for non-commercial scientific purposes". The download requires accepting terms. | OFFICIAL |

---

## 3. RAVDESS (speech audio subset)

| Item | Finding | Evidence |
|---|---|---|
| Identity | RAVDESS v1.0.0, DOI 10.5281/zenodo.1188976 (2018). Livingstone & Russo. | OFFICIAL |
| File used | `Audio_Speech_Actors_01-24.zip`, 208.5 MB (MD5 `bc696df6…f8a`). The description says 215 MB; the MD5 is what we check. | OFFICIAL |
| Participants | **24 professional actors**, 12 female (even IDs) and 12 male (odd IDs) | OFFICIAL |
| Files | **1,440** speech files: 60 trials × 24 actors | OFFICIAL |
| Format | 16-bit, 48 kHz WAV | OFFICIAL / PENDING (channel count per file) |
| Duration | Not stated per file | PENDING |
| Labels | Encoded in the file name `MM-VC-EE-II-SS-RR-AA.wav`: modality; vocal channel; **emotion** (01 neutral, 02 calm, 03 happy, 04 sad, 05 angry, 06 fearful, 07 disgust, 08 surprised); intensity (normal or strong; neutral has no strong); statement (2 fixed sentences); repetition (2); actor (01–24) | OFFICIAL |
| Class distribution | neutral **96**; each other emotion **192** (24 actors × 2 statements × 2 repetitions × 2 intensities) | DERIVED / PENDING (counted from the files) |
| Sessions / timestamps | Not applicable (isolated clips) | OFFICIAL |
| Missing data | None documented | PENDING |
| Licence | CC BY-NC-SA 4.0. Commercial licences are sold separately. | OFFICIAL |

---

## 4. Multi-TPC (primary synchronized dataset)

### 4.1 Identity and inventory

| Item | Finding | Evidence |
|---|---|---|
| Identity | "Multi-TPC: A Multimodal Dataset for Three-Party Conversations with Speech, Motion, and Gaze", v1, DOI 10.5281/zenodo.17935560, published 2025-12-24. M.-C. Lee and Z. Deng, University of Houston. | OFFICIAL |
| Archive | One file, `Dataset.zip`, 5.5 GB (MD5 `e4493b9e…ad`) | OFFICIAL |
| Archive contents | **322 files**, all under `Data/`. **There is no README inside the archive**, although the record description says README files describe the columns. | OFFICIAL (preview) |
| Sessions | **23 sessions** over 7 recording dates (table below) | OFFICIAL (preview) |
| Participants per session | 3 seat slots, `PC_1`–`PC_3` (speakers A/B/C in the code). Every modality has all 3 slots in every session, and **no file is missing**. | OFFICIAL (preview) |
| Total distinct people | **Not stated.** `PC_n` identifies a seat or computer, **not a person**. The authors write that "almost all of our participants are native to the United States". | UNRESOLVABLE |
| Data paper | The README links a "data paper", but the link is empty | AUTHOR-CODE |

| Date | Sessions | Gaze file type |
|---|---|---|
| 12-15-2021 | 1, 2, 3, 4 | **raw** `EyeTracker_data.txt` only (no gap-filled version) |
| 01-28-2022 | 1–6 | `EyeTracker_data_gapfilled.txt` |
| 02-11-2022 | 2, 3 | gap-filled |
| 03-04-2022 | 1, 2, 3 | gap-filled |
| 03-05-2022 | 1, 2 | gap-filled |
| 03-11-2022 | 1, 2, 3 | gap-filled |
| 03-12-2022 | 1, 2, 3 | gap-filled |

### 4.2 Modalities and formats

| Modality | File(s) | Format | Evidence |
|---|---|---|---|
| Audio | `Data/Audio/<date>/Session_s_PC_n_audio.wav`, one per participant slot | WAV, **44.1 kHz**. Bit depth and channel count are not stated. The three slots' files in a session have **identical byte sizes**. | OFFICIAL / PENDING |
| Gaze | `Data/Gaze/<date>/Session_s_PC_n_EyeTracker_data[_gapfilled].txt` | Text, **two columns of angles in degrees**, 60 Hz, missing values written as `NaN` | OFFICIAL + AUTHOR-CODE |
| Motion capture | `Data/Mocap/<date>/Session_s_PC_n_mocap_data.txt` | Space-separated joint Euler angles (degrees) for 19 joints plus pelvis, thorax and head positions (Vicon) | OFFICIAL + AUTHOR-CODE |
| Words | `Data/Word/<date>/Session_s_PC_n_words.csv` | Columns `id, start, end, word, SID` (order not confirmed). Times are `HH:MM:SS.fff` strings. | AUTHOR-CODE / PENDING |
| Prosody | `Data/Prosody/<date>_Session_s_prosody.csv`, one per session | Praat pitch (75–600 Hz range) and intensity, computed every 10 ms. The code reads a column `p1_intensity`, so columns are probably per participant. The rate in the released file is not stated. | AUTHOR-CODE / PENDING |
| Annotation | `Data/AudioGazeGBack/<date>_Session_s_audio_gaze_gback.csv`, one per session | 12 label columns (§4.3). The exact header spelling is not confirmed. | AUTHOR-CODE / PENDING |

### 4.3 Annotation definitions (from `Processing/Annotation/README.md`)

| Columns | Values | How they were produced (from the authors' code) |
|---|---|---|
| `P1 audio`, `P2 audio`, `P3 audio` | **0 silent, 1 speaking, 2 verbal backchannel** | Derived from **YouTube auto-generated captions** of each participant's audio track, at **sentence level**. A sentence counts as a backchannel when every word is in {yeah, oh, um, okay, cool, right, uh}. `[Music]` sentences are ignored. **Sentences starting in the first 600 frames (10 s) are discarded.** Sentences are merged across short gaps (threshold value not shown). |
| `P1 Gaze`, `P2 Gaze`, `P3 Gaze` | **0 neither listener, 1 left participant, 2 right participant** | Computed by a separate C++ tool (`Conversation_Demo`) that combines **gaze with motion capture** |
| `p1_headshaking`, `p1_nodding`, … `p3_nodding` | **0 absent, 1 present** | **Detected by an algorithm** from the **mocap head yaw (shake) or pitch (nod)**. A "stable–extreme–stable" pattern over ±2-frame neighbourhoods is required. **The threshold is 2° in the code but 5° in the notebook text.** The text says erroneous detections were "manually fixed", but that process isn't documented. |

### 4.4 Timing and synchronization

| Item | Finding | Evidence |
|---|---|---|
| Frame rate | All frame-based modalities (gaze, mocap, annotations) are at **60 Hz** | OFFICIAL |
| Timestamps | **The frame-based files have no time column.** Time = row index ÷ 60. Words carry `HH:MM:SS.fff` strings, relative to the start of the audio track (they come from the captions). | AUTHOR-CODE / PENDING |
| Synchronization | A clapboard with mocap markers provides a shared reference. The authors' loader **trims all streams to the shortest one**, which assumes a common start frame. | OFFICIAL + AUTHOR-CODE |
| Recording duration | Not stated per session | PENDING (from WAV headers and row counts) |
| Gaze processing | D-Lab export → z-score outlier removal → **cubic-spline gap filling** (MATLAB) → pixel-to-angle conversion. The conversion assumes a **1920×1080 head-mounted scene camera with a 92°×67° field of view**. | AUTHOR-CODE |

### 4.5 Inconsistencies and risks found

"Protocol" refers to [MULTITPC_VERIFICATION_PROTOCOL.md](MULTITPC_VERIFICATION_PROTOCOL.md).

| # | Issue | Why it matters | Action |
|---|---|---|---|
| I-1 | **The 02-11-2022 audio is about 6× smaller than expected.** The ratio of audio size to mocap size is about **1.14** for both sessions, against **6.5–6.9** for most others. Yet these sessions have the largest word and annotation files. | Either a different audio format, or audio covering only part of the session. Either way, sync and labels are suspect. | Check headers, content, durations and sync (protocol §5). Exclude the two sessions unless this is explained and they pass. |
| I-2 | Smaller ratio deviations: 01-28-2022 S3 (4.5), S5 (5.7) and 12-15-2021 S2 (5.65) | Possibly different session lengths per modality | Compare stream lengths in frames. Accept with a warning at most until checked (protocol §3). |
| I-3 | **12-15-2021 has only raw gaze files** (not gap-filled), and the authors' analysis notebook **left out 12-15-2021** | The raw files may use a different format (pixels, timestamps) and contain gaps | Inspect the format. Treat this date separately or leave it out. |
| I-4 | Gaze column order: the README says "pitch and yaw", but the conversion code writes horizontal (alpha, i.e. yaw) **first**, then vertical (beta, i.e. pitch) | Swapping the axes would corrupt every gaze feature | No assumed order. Confirm it only if at least two kinds of evidence agree (value range, gaze-target behaviour, head motion). **Value ranges alone are not enough.** If still ambiguous, use axis-invariant features only (protocol §4). |
| I-5 | Speaking labels come from **auto-caption sentence timings**. Word end times are partly imputed as the next word's start or start + 200 ms. | Boundary errors of a few hundred ms are likely, which is critical for a 1 s prediction horizon | Cross-check against each participant's audio energy and a small manual sample. Report the timing uncertainty (protocol §6). |
| I-6 | Nod and shake labels are **algorithmic outputs from mocap**, with a threshold mismatch (2° vs 5°). The generation notebook was run in partial batches by date. | They are pseudo-labels, not human annotations. They may be inconsistent across dates. | Check that the columns are present and plausible for every date. Treat Task D as exploratory (protocol §7). |
| I-7 | No README files in the archive, and the data paper link is empty | Column semantics rest on code, not documentation | Confirm headers and values from the files. Anything that stays unresolved is documented as a limitation and not used. |
| I-8 | Distinct participant identities are unknown | **Participant-independent generalization cannot be claimed** | Leave-one-date-out as the primary split, session-grouped k-fold as a sensitivity analysis (protocol §2, MODEL_EVALUATION_PLAN §2) |

---

## 5. What the verification tool measures once the data is present

`ml/src/mba_ml/data/verify.py` (unit-tested on synthetic fixtures). It never modifies the archives, and extraction is optional and protected against unsafe paths.

| Dataset | Checks |
|---|---|
| All | MD5 and size against the official values; inventory against the official listing (Multi-TPC: all 322 expected paths) |
| MPIIFaceGaze | Participant folders, rows and columns per `pXX.txt` (expecting 28), non-numeric values, listed images missing on disk, day folders, image format, size and mode (sampled), calibration files, any pupil-annotation files |
| RAVDESS | File count, name parsing, actor-folder consistency, files per actor, emotion and intensity counts against the design, sample rate, channels, bit depth, duration statistics |
| Multi-TPC | Per session: annotation headers, rows, missing values, value counts; prosody headers; per participant: WAV sample rate, channels, bit depth and duration; gaze rows, columns, missing values, all-zero rows and value ranges; mocap rows; word headers and time range; **the length of every stream in 60 Hz frames, and how far they disagree**; speaking and backchannel fractions; turn-onset counts and provisional Task C window counts; nod and shake episode counts |

The reports contain aggregate numbers only: no audio, images, words or identities.
