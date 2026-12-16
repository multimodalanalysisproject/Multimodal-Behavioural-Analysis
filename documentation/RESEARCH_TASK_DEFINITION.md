# Research Task Definition and Feasibility

Phase 3 (2026-12-16). This document supersedes the provisional definitions in [DATASET_ANALYSIS.md §5](DATASET_ANALYSIS.md#5-what-the-fusion-model-can-legitimately-learn) wherever the two differ. Evidence labels follow [DATASET_INSPECTION_REPORT.md §1.1](DATASET_INSPECTION_REPORT.md#11-evidence-levels-used-in-every-phase-3-document).

## Summary

| Task | Verdict | Main condition or reason |
|---|---|---|
| **A**: Gaze estimation (MPIIFaceGaze) and gaze-feature extraction (Multi-TPC) | **Feasible** | Ground-truth gaze vectors are documented. The files must match the documentation. Saccade measures are approximate only. |
| **B**: Speech emotion classification (RAVDESS) | **Feasible** | Labels are in the file names, actor-independent splits are possible, and the acted-speech limitation must be stated |
| **C**: Turn-taking (speaking-onset) prediction (Multi-TPC) | **Conditionally feasible** | Verification gates C1–C5 (§3.6) must pass, above all the precision of the caption-based label timing. Otherwise a fallback applies (§3.8). Participant-independent generalization cannot be claimed. |
| **D**: Listener nod/shake prediction (Multi-TPC) | **Conditionally feasible, exploratory only** | The labels are algorithmic pseudo-labels from mocap, and the head-relative gaze may "see" the nod itself (§4.4). Primary results must not depend on it. |

---

## 1. Task A: Eye processing

### A1. Appearance-based gaze estimation (MPIIFaceGaze)

| Item | Definition |
|---|---|
| Labels exist? | **Yes.** 3D gaze target `gt` and face centre `fc` per image (OFFICIAL). Gaze direction = gt − fc. |
| Input | Normalised face crop, warped to a virtual camera using the head pose (dims 16–21) and the camera intrinsics (`Camera.mat`) |
| Target | Gaze direction in the normalised camera frame, expressed as (pitch, yaw) in degrees |
| Alignment | Not applicable (still images). Each annotation row has to match an image file; the tool checks this. |
| Class distribution | Regression. The gaze angle range per participant is measured in Phase 4. |
| Leakage risks | The same person in training and test data. Images from the same day are near-duplicates. |
| Split | **Leave-one-participant-out** over all `pXX` folders. Validation participants are taken from the training folds. |
| Verdict | **Feasible.** Depends on: the folder and annotation layout matching the documentation, and the sign convention for pitch and yaw being confirmed. |

### A2. Gaze-feature extraction (Multi-TPC, eye-tracker data)

| Feature | Definition | Reliability |
|---|---|---|
| Gaze velocity | Backward difference of the angles × 60 Hz (°/s): current sample minus previous sample, so the value at *t₀* never uses a later sample | Good, but smoothed in spline-filled segments |
| Dispersion | Spread of pitch and yaw within a window | Good |
| Fixations | I-VT: velocity below a threshold, chosen in Phase 4 (initially 30°/s), minimum duration 100 ms | Approximate (60 Hz) |
| Saccade or gaze-shift events | Velocity peaks above the threshold | **Counts only.** Amplitude and peak velocity are unreliable. |
| Gaze-target dwell | Run lengths of the `P{n} Gaze` labels (0, 1, 2) | **Exploratory only, not a primary input.** These are the authors' offline labels, and their causal validity is not established (§3.3). |
| Deviation from the person's median gaze | Angle minus the median over the session so far (causal) | Good, and more robust to calibration offsets |

**Column order:** which gaze column is pitch and which is yaw is not yet confirmed (I-4). It is confirmed only by agreement between at least two kinds of evidence, never by value ranges alone. If it stays ambiguous, only axis-invariant versions of these features are used: combined speed, total dispersion, fixations, and distance from the running median. The limitation is then documented ([MULTITPC_VERIFICATION_PROTOCOL.md §4](MULTITPC_VERIFICATION_PROTOCOL.md#4-gaze-column-order-i-4)).

**Verdict: Feasible.** Pupil size, blinks and accurate saccade dynamics are **not available** (FEATURE_AVAILABILITY §3).

---

## 2. Task B: Speech emotion classification (RAVDESS)

| Item | Definition |
|---|---|
| Labels exist? | **Yes.** 8 emotion classes in the file names (OFFICIAL) |
| Input | Log-mel spectrogram (primary) or an MFCC sequence, with F0 and RMS energy tracks, at 16 kHz mono |
| Target | 8-class emotion. A secondary variant merges calm into neutral (7 classes), because the two are acoustically close. It is reported separately and never replaces the 8-class result. |
| Alignment | Not applicable (one label per clip) |
| Class distribution | neutral 96, others 192 each (DERIVED). The counts are measured from the files (PENDING). |
| Leakage risks | **Actor identity.** The same actor appears in 60 clips with the same two sentences. Augmentation must happen after splitting. |
| Split | Actor-grouped 6-fold cross-validation (4 actors per fold, 2 male and 2 female). Validation actors are taken from the training folds. |
| Verdict | **Feasible.** The limitations (acted speech, studio quality, only 24 speakers) are stated with every result. |

---

## 3. Task C: Turn-taking (speaking-onset) prediction (Multi-TPC)

### 3.1 Do the labels exist?

**Partly.** No explicit "turn" label is provided. Turn onsets are **derived** from the per-participant speaking state `P{n} audio` (0 silent, 1 speaking, 2 verbal backchannel), at 60 Hz (AUTHOR-CODE). The header spelling and value set are PENDING.

### 3.2 Target (provisional, as specified by the team)

For participant *n* at prediction time *t₀*:

1. **Speaking signal**: `s_n(t) = 1` where `P{n} audio == 1`. Verbal backchannels (`== 2`) are **not** turns.
2. **Turns**: runs of `s_n = 1` after merging gaps of 200 ms or less, lasting **at least 0.5 s**.
3. **Eligibility**: *n* has state 0 (neither speaking nor backchannelling) for the 0.5 s up to and including *t₀*; *t₀* is at least 4 s into the usable data and at least 10 s into the session (the authors discard caption sentences that start before 10 s); and the 1 s horizon fits within the session.
4. **Label**: `y = 1` if a turn by *n* starts in `(t₀, t₀ + 1.0 s]`, otherwise 0.
5. **Prediction points**: every 0.5 s.

**Window selection is not a model input.** Step 3 uses the caption-based speaking state to choose which moments are evaluated. The second eligibility rule in §3.5 (causal track 5b) is applied as well.

| | Window selection | Model inputs |
|---|---|---|
| Purpose | Decides which prediction points are included in training and evaluation | What the model sees at *t₀* |
| Caption labels | Allowed, **offline research evaluation only** | **Never** |
| Causal voice activity (5b) | Required | Allowed |

**Limitation:** the application has no caption labels in real time, so it cannot reproduce this selection. It could apply only the causal 5b rule and would therefore make predictions at moments the evaluation left out. Reported results describe the selected windows, not performance in continuous real-time use. The same distinction applies to Task D (§4.2) and to the alternatives in §3.8.

This is implemented as `mba_ml.data.multitpc.turn_onset_windows` and unit-tested on synthetic sequences.

### 3.3 Input features (strictly causal: only `[t₀ − 4 s, t₀]`)

| Modality | Features (resampled to 30 Hz) | Configuration |
|---|---|---|
| Speech (own channel) | Log-mel or MFCC, F0 (masked when unvoiced), RMS energy, voicing probability | **Primary** |
| Speech (all three channels) | As above, per channel | Secondary research configuration, labelled separately. It can't be used in the app. |
| Gaze (own) | Task A2 features | Primary |
| Gaze-target labels (`P{n} Gaze`) | One-hot dwell features | **Excluded from the main results** until their causal validity is established (see below). Exploratory use only, labelled separately. They also depend on mocap, so they can't be used in the app. |
| Conversation context | Other participants' voice activity in the past window, from the **causal track (5b)** on their channels | Secondary configuration only |

**Source of speaking information:** the `P{n} audio` speaking states, including those of the other participants, are **offline labels derived from captions**. They are used offline to build and check labels and to select evaluation windows (§3.2), never as model inputs. Wherever voice activity is a model input or a pause-baseline feature, it comes from the causal track 5b ([PREPROCESSING_STRATEGY.md §3](PREPROCESSING_STRATEGY.md#3-multi-tpc)).

**Limitation of the gaze-target labels:** the authors computed them offline with a separate tool that combines gaze and mocap. We don't know whether that tool used later samples, for example through smoothing. A label at or before *t₀* may therefore contain future information, and our leakage test cannot detect this because it only checks our own pipeline. The main gaze results use our own features from the gaze angles instead.

### 3.4 Timestamp alignment

- Gaze, annotations and mocap share a 60 Hz frame index (OFFICIAL). Audio is converted to frames as `samples ÷ (44100 / 60)`.
- The authors trim every stream to the **shortest** one. We will first **measure** each stream's length (tool: `length_frames`, `length_spread_frames`). Each session is then accepted, accepted with a warning, or excluded using the checks in [MULTITPC_VERIFICATION_PROTOCOL.md §5](MULTITPC_VERIFICATION_PROTOCOL.md#5-audio-and-synchronization-i-1-i-2). A length spread above 1 s excludes it (provisional).
- The two **02-11-2022 sessions are excluded** unless anomaly I-1 is explained and they pass checks A1–A5.
- Equal lengths do not prove a common start, and no available check directly confirms audio–mocap alignment. This is reported as a limitation.

### 3.5 Leakage risks specific to Task C

| Risk | Mechanism | Mitigation |
|---|---|---|
| **Label timing vs input** | The labels come from captions of the same audio we use as input. If a caption starts *after* the person really began speaking, the "silent" input window already contains speech, so the model *detects* speech instead of *predicting* it. | Add a second eligibility rule: no voice activity on the own channel in the last 0.5 s, using the **causal voice-activity track (5b) only**, because eligibility is decided at *t₀*. Report the distribution of offsets between caption onsets and energy onsets. |
| Overlapping windows | Windows 0.5 s apart share 3.5 s of context | Never split at window level (MODEL_EVALUATION_PLAN §2) |
| Person identity | The same person may appear in several sessions (unknown, and not resolvable from the released files) | Leave-one-date-out as the primary split, session-grouped k-fold as a sensitivity analysis. **This reduces the risk but does not remove it, so participant-independent generalization cannot be claimed** ([MULTITPC_VERIFICATION_PROTOCOL.md §2](MULTITPC_VERIFICATION_PROTOCOL.md#2-participant-identity-i-8)). |
| Normalisation | Statistics computed over all data | Fit statistics on the training folds only. Use per-recording normalisation only from past data (causal). |

### 3.6 Verification gates (all must pass before Phase 6 training)

All thresholds are provisional until they have been reviewed against the actual data. They are frozen before any training.

| Gate | Check | Pass criterion |
|---|---|---|
| C1 | Annotation headers and values match the documented encoding | Every **accepted** session has `P{1..3} audio` columns with values in {0, 1, 2} |
| C2 | Streams are complete and aligned | No exclusion condition met in [MULTITPC_VERIFICATION_PROTOCOL.md §5](MULTITPC_VERIFICATION_PROTOCOL.md#5-audio-and-synchronization-i-1-i-2); exclusions and warnings listed with reasons |
| C3 | Label timing precision | On the manually reviewed sample, the absolute offset between caption onsets and true onsets has a **median ≤ 250 ms and a 90th percentile ≤ 500 ms**. The comparison with energy onsets over all turns is reported alongside ([MULTITPC_VERIFICATION_PROTOCOL.md §6](MULTITPC_VERIFICATION_PROTOCOL.md#6-speaking-label-timing-i-5)). If the gate fails, the decision ladder applies (§3.8). |
| C4 | Enough events | **Provisional:** at least 150 **distinct turn onsets** in accepted sessions, and at least 10 in every leave-one-date-out test fold. Event counts and fold distributions are checked on the actual data before the final threshold is frozen ([MULTITPC_VERIFICATION_PROTOCOL.md §8.1](MULTITPC_VERIFICATION_PROTOCOL.md#81-event-count-feasibility-gate-c4)). Task C is not forced if the data is insufficient. |
| C5 | Crosstalk known | The level of other speakers' voices on each own channel is measured, and it is decided whether own-channel energy is a valid voice-activity signal |

### 3.7 Class distribution

**PENDING.** The tool reports, per participant and session, the turn-onset count, the number of eligible windows and the number of positive windows. Positives are expected to be a minority, so AUPRC is the primary metric (MODEL_EVALUATION_PLAN §6).

### 3.8 Alternatives if Task C fails its gates

The order in which alternatives are tried, and their conditions, are fixed in the decision ladder in [MULTITPC_VERIFICATION_PROTOCOL.md §8.2](MULTITPC_VERIFICATION_PROTOCOL.md#82-decision-ladder). Rebuilt labels and a 2 s horizon are considered first, then the two tasks below, then a descriptive analysis. Poor model performance is not a reason to switch tasks.

| Alternative | Target | Why it is defensible |
|---|---|---|
| **C-alt-1: Next-speaker prediction** | At the end of a turn (a speaker becomes silent for at least 200 ms), which of the two others takes the next turn, or does the same speaker continue? | Uses only the speaking-state labels at turn boundaries, so it is less sensitive to small timing errors than a 1 s onset horizon. Gaze toward the next speaker is a classic turn-allocation cue (Kendon, 1967; reviewed in Skantze, 2021). |
| **C-alt-2: Turn hold vs yield at pauses** | At each within-turn pause, does the current speaker continue or yield? | A binary task with more balanced classes, using the speaker's own gaze and prosody (single-person inputs, as in the app) |

- Kendon, A. (1967). Some functions of gaze-direction in social interaction. *Acta Psychologica*, 26, 22–63.
- Skantze, G. (2021). Turn-taking in conversational systems and human-robot interaction: A review. *Computer Speech & Language*, 67, 101178.

---

## 4. Task D: Listener head-gesture prediction (Multi-TPC)

### 4.1 Do the labels exist?

**Yes, as algorithmic pseudo-labels.** `p{n}_nodding` and `p{n}_headshaking` (0/1) were **computed by the authors' algorithm from mocap head pitch and yaw** (AUTHOR-CODE). They are not human annotations. The code's threshold (2°) differs from the documented 5°, and the generation notebook was run in partial batches by date.

### 4.2 Target

For a participant *n* who is a **listener** at *t₀* (`P{n} audio == 0`, and another participant has `== 1`) and is **not** gesturing during the last 0.5 s: `y = 1` if a nod (secondary: nod or shake) **starts** in `(t₀, t₀ + 1 s]`.

The caption-based speaking states and the gesture labels are used here only to select windows and build labels offline. They are never model inputs, and the application cannot reproduce this selection in real time (§3.2).

### 4.3 Inputs

The current speaker's speech and the listener's own gaze over `[t₀ − 4 s, t₀]`. **Mocap is never an input**, since the labels are computed from it.

**Identifying the current speaker:** the speaker's channel is chosen with the **causal voice-activity track (5b) only**, never with caption-derived labels. Using only data up to *t₀*:

1. Take the other participant whose channel is active at *t₀*.
2. If both are active, take the one whose energy is higher relative to that channel's own past level.
3. If neither is active, take the one who was active most recently within the 4 s context.
4. If there is still no candidate, the speech input is masked as missing.

**Reliability check:** before any training, the speaker chosen by 5b is compared with the caption labels in frames where exactly one other participant is labelled as speaking. This uses the captions for validation only. The provisional criterion is at least 90% agreement overall, with results reported per session. It is reviewed on the actual data and then frozen. Crosstalk (gate C5) is the main expected cause of failure.

**Fallback if 5b is not reliable enough**, in this order:

1. Use **both other participants' channels** in a fixed seat order, without naming a speaker.
2. If crosstalk makes those channels unusable, report a **gaze-only** exploratory analysis, with no fusion claim.
3. If neither is meaningful, drop Task D.

The fallback is chosen from the reliability check, not from model performance, and is reported with the limitation. **Caption labels are never used as a substitute.**

### 4.4 Leakage and validity risks

| Risk | Mechanism | Mitigation |
|---|---|---|
| **Head-relative gaze reflects head motion** | Multi-TPC gaze is measured relative to the head. During a nod, the eyes counter-rotate to keep fixation (the vestibulo-ocular reflex), so gaze pitch moves together with the nod. A model could *detect* a nod from gaze rather than *anticipate* it. | Predict **onsets only**, from windows that contain **no** ongoing gesture. Also report performance when the 200 ms just before *t₀* is removed from the gaze input. |
| Pseudo-label quality | Threshold mismatch, possible inconsistency between dates | Check episode rates per date. Spot-check episodes against the mocap head traces in plots. This tests the algorithm's consistency, not whether a real nod occurred, because no video is released. |
| Rarity | Nods may be infrequent | Measure episode counts (tool). Pool nods and shakes if needed. |

### 4.5 Verdict

**Conditionally feasible, as a secondary exploratory analysis.** Conditions: the gesture columns exist for all accepted sessions with plausible episode rates; there are at least about 150 gesture onsets (provisional, checked on the actual data like gate C4); and the gaze ablation in §4.4 is reported. If these fail, Task D is dropped and only described in the report.

Task D metrics measure **agreement with the authors' algorithm**, not accuracy against real nods or shakes. They are reported in an exploratory section, outside the main conclusions and the app.

---

## 5. Tasks not supported by any dataset

Deception, honesty, stress, cognitive workload, clinical or diagnostic states, and emotion in conversational speech. These are not trained, not evaluated, and not displayed.
