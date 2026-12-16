# Dataset Analysis

> **Phase 3 update (2026-12-16).** The Phase 3 documents refine this analysis, and they take precedence where the two differ:
> - [DATASET_INSPECTION_REPORT.md](DATASET_INSPECTION_REPORT.md)
> - [FEATURE_AVAILABILITY.md](FEATURE_AVAILABILITY.md)
> - [DATASET_COMPATIBILITY.md](DATASET_COMPATIBILITY.md)
> - [RESEARCH_TASK_DEFINITION.md](RESEARCH_TASK_DEFINITION.md)
> - [PREPROCESSING_STRATEGY.md](PREPROCESSING_STRATEGY.md)
> - [MODEL_EVALUATION_PLAN.md](MODEL_EVALUATION_PLAN.md)
> - [DATASET_LICENSING_AND_ATTRIBUTION.md](DATASET_LICENSING_AND_ATTRIBUTION.md)
> - [MULTITPC_VERIFICATION_PROTOCOL.md](MULTITPC_VERIFICATION_PROTOCOL.md)
>
> Key corrections:
> 1. Multi-TPC speaking labels (0 silent, 1 speaking, 2 verbal backchannel) come from **automatic caption timings**.
> 2. Its head nod and shake labels are **algorithmic outputs from motion capture**.
> 3. Its gaze is **head-relative**.
> 4. The 02-11-2022 audio is anomalous.
> 5. RAVDESS now uses 6-fold actor-grouped cross-validation, and the primary Multi-TPC split is leave-one-date-out, with session-grouped k-fold as a sensitivity analysis (MODEL_EVALUATION_PLAN §2).
> 6. Multi-TPC participant identities are not available, so **participant-independent generalization cannot be claimed** for it.

Sources were checked on 2026-12-16 from the official dataset pages, plus the Multi-TPC GitHub repository. No dataset has been downloaded yet.

Every fact below is labelled:
- **[Stated]**: written on the official dataset page or in the official repository.
- **[Paper]**: from the dataset's publication. Not shown on the page we read, so it must be confirmed after download.
- **[Verify]**: unknown, or only implied. Must be checked during Phase 3 before any code depends on it.

---

## 1. MPIIFaceGaze

| Item | Detail |
|---|---|
| Official page | https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/DARUS-3240 |
| DOI | 10.18419/DARUS-3240 (v1.0, published 2023-03-14) **[Stated]** |
| Licence | **CC BY-NC-SA 4.0**. "The data is only to be used for non-commercial scientific purposes." **[Stated]** |
| Access | Public, with a guestbook form on download **[Stated]** |
| Files | `Data.zip` (912.8 MB), `readme.txt`, `changelog.txt` **[Stated]** |
| Content | Full-face images (background blocked out) from laptop webcams during everyday use. Facial landmark and pupil-centre annotations were added for 37,667 face images. **[Stated]** |
| Participants | 15 participants, about 3,000 images each **[Paper]**. Not stated on the page. |
| Image format/resolution | **[Verify]** |
| Per-participant annotation file `pXX.txt` **[Stated]** | Column 1: image path. 2–3: gaze target on screen (pixels). 4–15: six 2D landmarks (four eye corners, two mouth corners). 16–21: 3D head pose (rotation and translation). 22–24: face centre in camera coordinates. 25–27: 3D gaze target in camera coordinates (gaze direction = target − face centre). 28: which eye is used in the evaluation subset. |
| Calibration **[Stated]** | Per participant: `Camera.mat` (intrinsics and distortion), `monitorPose.mat`, and a screen size file (pixels and mm) |
| Personal data | Yes, pseudonymized, collected with explicit consent **[Stated]** |
| Citation | Zhang, Sugano, Fritz, Bulling. "It's Written All Over Your Face: Full-Face Appearance-Based Gaze Estimation." CVPRW 2017, DOI 10.1109/CVPRW.2017.284. Also cite the MPIIGaze TPAMI paper, DOI 10.1109/TPAMI.2017.2778103. |

**What it supports.** Supervised regression from a face image to a 3D gaze direction, which we convert to pitch/yaw angles. The standard protocol is **leave-one-participant-out** across the 15 participants, reporting mean angular error in degrees.

**What it does not support.** Emotion, speech, temporal behaviour (the images are independent samples, not continuous video), fixation or saccade ground truth, or any behavioural label.

**Preprocessing needed.** Gaze data normalisation as in Zhang et al. (warp each face to a normalised virtual camera using head pose and camera intrinsics), then convert the 3D gaze vectors to pitch/yaw. Crop and resize the face, then normalise pixel values.

---

## 2. RAVDESS

| Item | Detail |
|---|---|
| Official page | https://zenodo.org/records/1188976 (DOI 10.5281/zenodo.1188976, v1.0.0, 2018) **[Stated]** |
| Licence | **CC BY-NC-SA 4.0** per the Rights field. Commercial licences are sold separately. **[Stated]** |
| File we need | `Audio_Speech_Actors_01-24.zip`, **208.5 MB**. The video zips (about 500–600 MB each, 24.8–25.6 GB in total) are **not** needed. **[Stated]** |
| Speakers | 24 professional actors: 12 female (even IDs) and 12 male (odd IDs) **[Stated]** |
| Speech audio files | 1,440 files = 60 per actor × 24 actors **[Stated]** |
| Format | 16-bit, 48 kHz WAV **[Stated]** |
| Language | North American English **[Stated]** |
| Labels (encoded in filename `MM-VC-EE-II-SS-RR-AA.wav`) **[Stated]** | Modality (03 = audio-only); vocal channel (01 = speech); **emotion**: 01 neutral, 02 calm, 03 happy, 04 sad, 05 angry, 06 fearful, 07 disgust, 08 surprised; intensity (01 normal, 02 strong; neutral has no strong intensity); statement (two fixed sentences); repetition; actor ID |
| Statements | "Kids are talking by the door" and "Dogs are sitting by the door" **[Stated]** |
| Citation | Livingstone & Russo (2018), PLoS ONE 13(5): e0196391, DOI 10.1371/journal.pone.0196391 |

**What it supports.** Speech emotion classification (8 classes) from acted speech, emotional intensity classification, and pre-training a speech encoder.

**Class balance (derived from the stated design).** Neutral has 96 files (24 actors × 2 statements × 2 repetitions × normal intensity only). Each of the other seven emotions has 192 files. Use class-weighted loss or report macro-F1 and UAR, not only accuracy.

**Limitations.**
- **Acted, not spontaneous.** Models trained on RAVDESS are known to generalise poorly to natural conversational speech. The app must state this.
- **Only two sentences.** The lexical content carries no information, which is good for isolating acoustics. However, clips are about 3–4 s long and very homogeneous, unlike real recordings.
- **Studio recording quality.** Expect a domain shift on laptop microphones in noisy rooms. Augmentation (noise, reverberation, gain) is needed.
- **24 speakers only.** Performance estimates have high variance, so we use grouped cross-validation.

**Split strategy.** **Actor-independent.** We propose 5-fold cross-validation grouped by actor, with folds balanced by gender, plus one fixed hold-out split of 16 actors for training, 4 for validation and 4 for testing (2 male and 2 female in each of validation and test). No actor ever appears in more than one partition.

---

## 3. Multi-TPC (primary fusion dataset)

| Item | Detail |
|---|---|
| Official page | https://zenodo.org/records/17935560 (DOI 10.5281/zenodo.17935560, v1, published 2025-12-24) **[Stated]** |
| Title | "Multi-TPC: A Multimodal Dataset for Three-Party Conversations with Speech, Motion, and Gaze" **[Stated]** |
| Creators | Meng-Chen Lee and Zhigang Deng, University of Houston. NSF award IIS-2005430. **[Stated]** |
| Licence | **CC BY 4.0** for the data **[Stated]**. The processing scripts on GitHub (https://github.com/MCMartinLee/Multi-TPC) are under the MIT licence **[Stated]**. |
| Access | Open. One file, `Dataset.zip`, **5.5 GB** **[Stated]** |
| Sessions | **23 sessions** recorded on 7 dates between Dec 2021 and Mar 2022, counted from the archive listing **[Stated, derived]** |
| Participants | Three per session (`PC_1`–`PC_3`, speakers A/B/C) **[Verify: implied by file names]**. The **total number of unique people, and whether people repeat across sessions, is not stated** **[Verify]**. |
| Modalities **[Stated]** | Audio (WAV, 44.1 kHz, one file per participant per session); eye-tracker gaze (pitch and yaw in degrees, gap-filled); motion capture (joint Euler angles, Vicon); word-level transcripts (word, onset, offset in seconds); prosody features (per session, extracted with Praat: F0 and intensity); a combined annotation file `AudioGazeGBack` |
| **No video** | No video or images of faces are included **[Stated, by omission from the file list]** |
| Annotations **[Stated]** | Per-participant speaking activity; **gaze direction labels**: whether a participant looks toward the left or right listener relative to the current speaker; **gestural backchannel**: head nods and head shakes; "conversational state labels" |
| Synchronization **[Stated]** | "All frame-based modalities share a common temporal resolution of 60 Hz". Streams were aligned using a clapboard with motion-capture markers. |
| Eye tracker | Captured with Ergoneers D-Lab software **[Stated]**. The device model and its native sampling rate are **[Verify]**. The gaze was converted from pixel gaze targets to pitch/yaw, cleaned with z-score outlier removal and **cubic-spline gap filling** **[Stated]**. |
| Column headers / label encodings | **Not documented** on Zenodo or in the README. The Zenodo page refers to README files that are not in the archive listing. The repository's analysis notebook uses columns such as `Speak`, `word_speak` and `A`/`B`/`C`. **[Verify]**: we must inspect the files directly. |
| Audio bit depth / channels | **[Verify]** |
| Task / conversation topic | Not described **[Verify]** |
| Associated paper | The README links a "data paper" with an empty link **[Verify]** |

**File layout [Stated]:**
```
Data/
  Audio/<date>/Session_<s>_PC_<n>_audio.wav
  Gaze/<date>/Session_<s>_PC_<n>_EyeTracker_data_gapfilled.txt
  Mocap/<date>/Session_<s>_PC_<n>_mocap_data.txt
  Word/<date>/Session_<s>_PC_<n>_words.csv
  Prosody/<date>_Session_<s>_prosody.csv
  AudioGazeGBack/<date>_Session_<s>_audio_gaze_gback.csv
```

---

## 4. Compatibility analysis

### 4.1 Schema comparison

| Property | MPIIFaceGaze | RAVDESS | Multi-TPC |
|---|---|---|---|
| Unit of data | Single face image | 3–4 s audio clip | Continuous multi-minute conversation |
| Gaze source | Webcam image (input), ground-truth 3D gaze (label) | — | Eye tracker → pitch/yaw time series |
| Gaze reference frame | Camera coordinates | — | Derived from the tracker's pixel gaze targets. Likely head- or scene-camera-relative **[Verify]** |
| Audio | — | 48 kHz, acted, studio | 44.1 kHz, spontaneous conversation |
| Temporal | No | Within-clip only | Yes, 60 Hz synchronized |
| Labels | Gaze direction | Emotion, intensity | Speaking activity, gaze-to-listener, nod/shake, conversational state |
| Same people across datasets? | No | No | No |
| Licence | CC BY-NC-SA 4.0 | CC BY-NC-SA 4.0 | CC BY 4.0 |

### 4.2 Consequences

1. **Only Multi-TPC can train or evaluate fusion.** It is the only dataset where gaze and speech come from the same person at the same time.
2. **RAVDESS and MPIIFaceGaze can never be paired.** Pairing them would invent observations that never happened, so we do not do it.
3. **The three label spaces do not overlap.** There is no single label that all three datasets share. The shared architecture therefore uses *modality encoders* that can be pre-trained on single-modality datasets, then a fusion head trained on Multi-TPC labels.
4. **The gaze representations differ.** MPIIFaceGaze gives a per-image gaze direction in camera coordinates. Multi-TPC gives a 60 Hz eye-tracker angle stream whose reference frame must be verified. The webcam pipeline at inference produces a ~30 fps gaze direction stream. These are **not interchangeable as absolute values**. See §6.
5. **Multi-TPC has no emotion labels, and RAVDESS has no gaze.** Speech emotion stays a speech-only output and is never presented as a fused prediction.

---

## 5. What the fusion model can legitimately learn

Multi-TPC's labels are conversational. We list candidate fusion tasks below and judge each one.

| Candidate task | Label source | Needs both modalities? | Verdict |
|---|---|---|---|
| **Speaking-onset (turn-taking) prediction** (defined precisely in §5.1) | Derived from the speaking-activity annotations | The hypothesis is yes: gaze before a turn starts is a known cue in the conversation-analysis literature. **Whether gaze adds information here is tested, not assumed (§5.2).** | **Primary task**, provisional until the Phase 3 verification (§5.3) |
| **Backchannel occurrence**: does a listener produce a head nod or shake in the window? | `AudioGazeGBack` nod/shake labels | The hypothesis is yes: the listener's gaze and the speaker's prosody | **Secondary task**, only if the verification shows enough events |
| Current speaking activity | Speaking-activity labels | No. The participant's own audio nearly solves it. | Used only as a pipeline sanity check |
| Gaze toward the left or right listener | Gaze-direction labels | Mostly a gaze-only geometry task tied to the three-person seating | Not a fusion target |
| Emotion, stress, deception, workload, attention disorders | **No labels exist** | — | **Not supported. We will not train or display these.** |

### 5.1 Prediction target: provisional definition

The final values are fixed only after the Phase 3 verification has confirmed how the speaking activity is actually encoded. Any change to the parameters is recorded here with a reason.

Notation: participant *p*, 30 Hz time grid, binary speaking activity `s_p(t)`.

1. **Source of `s_p(t)`:** the per-participant speaking-activity column in `AudioGazeGBack` (exact name to be verified). Cross-checked against the word onset and offset times in `Word/*_words.csv`. If the two disagree by more than a tolerance set during verification, we report it and choose one source with the team.
2. **Speech segments:** contiguous runs of `s_p = 1`. Gaps shorter than **g = 200 ms** are merged. A segment counts as a **turn** if it lasts at least **d_min = 500 ms**, so that brief vocal backchannels such as "mm-hm" are not counted as turns. g and d_min are provisional.
3. **Prediction point t0:** sampled every 0.5 s.
4. **Eligibility:** a window is used only if *p* is **not speaking** in `[t0 − 0.5 s, t0]`. We predict whether a current listener is about to take the floor.
5. **Label:** `y = 1` if a turn by *p* starts in `(t0, t0 + H]` with horizon **H = 1.0 s**, and `y = 0` otherwise. Sensitivity to H ∈ {0.5, 1.0, 2.0} s is reported.
6. **Input (strictly causal):** features from `[t0 − 4 s, t0]` only. Nothing after t0 enters the input.
7. **Input scope:** *p*'s own gaze and *p*'s **own audio channel** only. This matches a single-microphone deployment. Whether the other participants' voices are audible on each channel (crosstalk) is part of the verification. Models that use all three channels can be explored, but only as a separately labelled configuration.

### 5.2 Baselines and how we test whether gaze contributes

| Model | Purpose |
|---|---|
| Prior baseline (predicts the training-set positive rate) | Floor. Every model must beat it. |
| Pause-duration heuristic (time since anyone last spoke) | Simple non-learned conversational baseline |
| **Speech-only** | **Reference model.** The question is whether adding gaze improves on it. |
| Eye-only | Shows how much information gaze carries on its own |
| Early, late and attention fusion | The multimodal candidates |

**Fair comparison rules:** identical splits, windows, training budget and hyperparameter search size. At least 3 seeds per model.

**Metrics:** **AUPRC (primary, because positives are rare)**, AUROC, F1 and balanced accuracy at a threshold chosen on validation data. Results are reported per fold as mean ± SD.

**Evidence that gaze contributes**, all of which must hold to claim it:
1. **ΔAUPRC (best fusion − speech-only)** has a 95% confidence interval above 0. The interval comes from a paired bootstrap that resamples held-out sessions, not individual windows, because windows within a session are correlated.
2. **Gaze-permutation test:** shuffling the gaze input among test windows lowers the fusion model's performance. If it does not, the model is not using gaze.
3. The improvement appears consistently across folds, not in only one.

If none of the fusion models beats the speech-only model, **we report that as the finding.** It is a legitimate research result, and the app then does not present fusion as an improvement.

### 5.3 Phase 3 verification checklist (the first task of Phase 3)

We complete and document every item in a **Multi-TPC data dictionary** before writing any model code.

| # | Check | How | Output |
|---|---|---|---|
| V1 | Participant identities | Already checked: the file names and repository do not identify people, and the authors cannot be contacted. Treated as a permanent limitation ([MULTITPC_VERIFICATION_PROTOCOL.md §2](MULTITPC_VERIFICATION_PROTOCOL.md#2-participant-identity-i-8)). | A table of sessions by recording date, and the required limitation wording |
| V2 | Annotation columns and encodings | Read the headers and unique values of every column in `AudioGazeGBack`, `Word` and `Prosody` | Data dictionary (column, type, unit, allowed values, meaning) |
| V3 | Timestamps and sync | Frame counts and durations per modality per session. Check the 60 Hz claim. Compare word times with the speaking activity. | Duration table, measured offsets, list of sessions with problems |
| V4 | Missing values | NaN and gap counts per column and session. Share of gaze that was gap-filled, if the raw files allow us to measure it (raw gaze exists for some sessions). | Missing-data report |
| V5 | Label distributions | Speaking-activity proportions, turn counts, onset-window positive rate per session, and nod/shake event counts | Distribution plots and tables |
| V6 | Task viability | Using V2–V5, confirm or revise the §5.1 definition | Signed-off target definition |
| V7 | Audio channels | Channel count, bit depth, crosstalk level | Notes for §5.1 item 7 |

**Gate:** if any check contradicts the plan, we stop and bring the evidence and alternatives to the team.

---

## 6. Dedicated eye tracker vs webcam gaze estimation

These are **different measurements**, not the same measurement at different quality levels.

| Aspect | Dedicated eye tracker (Multi-TPC: Ergoneers D-Lab, device model to be verified) | Webcam appearance-based estimation (our app: CNN trained on MPIIFaceGaze) |
|---|---|---|
| Sensing | Usually infrared illumination and an eye camera that track pupil and corneal reflection. Head-mounted systems also record a scene camera. | One visible-light RGB camera. The model infers gaze from the appearance of the face and eyes. |
| What is measured | The eye's rotation, mapped to a gaze point after a per-person calibration | A *statistical estimate* of gaze direction learned from other people's faces. No per-person calibration unless we add one. |
| Reference frame | Head- or scene-relative for head-mounted trackers. Multi-TPC converted pixel gaze targets to pitch and yaw **(frame to be verified)**. | Camera coordinates. Head rotation and eye rotation are entangled in the output. |
| Accuracy | Commonly around 0.5–1° for good research trackers under good conditions | The original MPIIFaceGaze paper reports around 4.8° mean error **(to be confirmed)**. It gets worse with poor lighting, glasses, extreme head poses and people unlike those in the training set. |
| Sampling rate | Native rate not stated (exported at 60 Hz) | 25–30 fps, which also varies with browser load |
| Error structure | Mostly small, stable offsets after calibration | Error that depends on the person (bias) plus noise that varies from frame to frame and depends on appearance |
| Fixations and saccades | Velocity or dispersion algorithms work at sufficient sampling rates | Small saccades fall below the noise floor and short fixations cannot be resolved. **Only coarse gaze-shift events are meaningful.** |
| Blinks and pupil | Tracker-dependent (not provided in Multi-TPC) | Blinks from landmarks. No reliable pupil size. |
| Preprocessing in our data | Z-score outlier removal and cubic-spline gap filling by the dataset authors | Our own pipeline. Frames without a detected face are marked missing, never interpolated silently. |
| Context | Three people sitting face to face, looking at each other | One person, usually facing a screen |

**Consequences:**
1. **A model trained on eye-tracker gaze is not validated on webcam gaze.** Adding noise or downsampling Multi-TPC gaze during training is only an **experiment**: it tests sensitivity to degraded gaze and may reduce some of the mismatch. **It does not show transfer**, because it cannot reproduce appearance-dependent bias, head–eye entanglement or the change of context.
2. **Webcam-based fusion stays experimental** until it has been validated independently. That would need data with webcam video, audio and reference labels for the same target (for example consented recordings of conversations with annotated turns, ideally with a reference eye tracker). No such dataset is part of this project. Any small pilot we record is a qualitative sanity check, not a validation.
3. **Where each claim can be made:**
   - Research results (the fusion comparison) are claimed **only on Multi-TPC eye-tracker data**.
   - Webcam gaze accuracy is claimed **only for MPIIFaceGaze leave-one-participant-out data**.
   - In the app, fusion outputs appear **only inside a separate "Experimental (unvalidated on webcam input)" section**. They are never used in summaries, highlights or the dashboard, and they carry the same notice in the PDF.
4. Eye-only and fusion features are designed to be **relative and dynamic** (velocity, dispersion, shift events, deviation from the person's own median), because absolute angles certainly do not carry over between the two measurement types. This choice is a hypothesis about robustness, not a guarantee.

---

## 7. Data leakage controls

The guiding rule: **no person appears in more than one partition** (train, validation or test). It is enforced for MPIIFaceGaze and RAVDESS. For Multi-TPC it cannot be verified, so sessions and recording dates are kept apart instead.

| Dataset | Split unit | Rule |
|---|---|---|
| MPIIFaceGaze | Participant | Leave-one-participant-out (15 folds). Validation participants are drawn from the training participants within each fold. |
| RAVDESS | Actor | Folds grouped by actor and balanced by gender. Augmentation is applied after splitting and only to training data. |
| Multi-TPC | **Recording date** (primary), session (secondary) | Leave-one-date-out is the primary split. Session-grouped k-fold is a sensitivity analysis. All three participants of a session always stay together. The same person may still appear on both sides of a split, so participant-independent generalization cannot be claimed. |

Additional rules:
- Overlapping sliding windows are never split at window level.
- Global normalisation statistics are fitted on the training folds only.
- Multi-TPC per-recording speech normalisation uses **only past data** from the same recording (causal running statistics up to the prediction time). Whole-recording statistics would leak future information into the prediction.
- RAVDESS emotion classification is an offline task on complete clips, so its per-clip preprocessing may use the whole clip (PREPROCESSING_STRATEGY §2).
- Hyperparameters are tuned on validation data, and the test partitions are evaluated once per final model.
- Split files are stored in `data/splits/` and committed (they contain IDs only). Unit tests will check that partitions share no participant or actor IDs (MPIIFaceGaze, RAVDESS), and no sessions or test dates (Multi-TPC, see MODEL_EVALUATION_PLAN §2).

## 8. Licensing summary

| Dataset | Licence | What it means for this project |
|---|---|---|
| MPIIFaceGaze | CC BY-NC-SA 4.0, non-commercial scientific use only | Academic use is fine. Attribution is required. Models trained on it should be treated as non-commercial and shared under the same terms if redistributed. **The raw data must not be committed to the repository.** |
| RAVDESS | CC BY-NC-SA 4.0 | Same as above. Cite the PLoS ONE paper. |
| Multi-TPC data | CC BY 4.0 | Free use with attribution |
| Multi-TPC scripts | MIT | Reuse is fine. Keep the licence notice. |

**Project implications:** the deployed demo must stay non-commercial. The README must carry an attribution section. The `data/` folder is git-ignored. If we publish trained weights, we note that they derive from NC-SA data.

## 9. Download plan (Phase 3, not now)

| Download | Size | Needed |
|---|---|---|
| MPIIFaceGaze `Data.zip` | ~913 MB | Yes |
| RAVDESS `Audio_Speech_Actors_01-24.zip` | ~209 MB | Yes (audio only, **no** video zips) |
| Multi-TPC `Dataset.zip` | ~5.5 GB | Yes |
| **Total** | **~6.6 GB compressed** | The machine has ~63 GB free. Unpacked data and features will need about 20 GB of headroom. |

Each download is checked against the MD5 checksum published on its source page before use.
