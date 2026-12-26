# Multi-TPC Local Verification Protocol

Phase 3 (2026-12-16). The dataset authors cannot be contacted, so every open question is either settled from the released files or kept as an explicit limitation. Evidence labels follow [DATASET_INSPECTION_REPORT.md §1.1](DATASET_INSPECTION_REPORT.md#11-evidence-levels-used-in-every-phase-3-document). Issue numbers (I-1 to I-8) refer to its §4.5.

> **Status:** this is a plan. The dataset has not been downloaded and no check has been run. [§9](#9-implementation-status) lists what the verification tool does not do yet.

## 1. Rules for thresholds and decisions

- **All thresholds in this document are provisional.** They are reviewed once against the actual data and then frozen, with the reason for any change recorded here.
- Thresholds, exclusions and the task choice are **frozen before any model is trained**. Model performance is never a reason to change them.
- A threshold is not lowered just to make a session or task pass.
- When evidence is missing or contradictory, the conservative option applies: exclude the session, drop the feature or move to a fallback task.

## 2. Participant identity (I-8)

`PC_1`–`PC_3` are seat slots, not people. Whether anyone appears in more than one session is unknown, and the released files are not expected to settle it. We will not try to re-identify people from voice, gaze or motion.

| Split | Role | Definition |
|---|---|---|
| **Leave-one-date-out** | **Primary** | All accepted sessions from one recording date form the test fold. People may be more likely to recur within a date, so dates are kept together. |
| **Session-grouped k-fold** | Secondary sensitivity analysis | Whole sessions are assigned to folds with a fixed seed. *k* is set once the accepted sessions are known. Never used to select models or as the headline result. |

- All three participants and all windows of a session stay in one partition, in both splits.
- Validation data consists of whole sessions from the training folds only. In the primary split, they therefore come from training dates.
- Phase 3 plan: with 02-11-2022 excluded there would be six date folds, or five if 12-15-2021 is also excluded. The folds are uneven, so per-fold results are always shown.
- **Decided (D7, 2026-12-18):** all three 03-04-2022 sessions also fail check A3 ([GAZE_QUALITY_REPORT.md §6](GAZE_QUALITY_REPORT.md#6-session-level-problems)). Under the current exclusions there are **five** date folds (01-28-2022, 03-05-2022, 03-11-2022, 03-12-2022, 12-15-2021), or **four** if 12-15-2021 stays excluded. This changes only if D5 restores 03-04-2022 with verified alignment.
- **Updated after check A4 (D5, 2026-12-18):** A4 verified 03-04-2022 S1–S3, which return with recorded trimming boundaries. Check A4 also removes 12-15-2021 S1, 01-28-2022 S2 and S4 (slot files offset; D8). There are now **six** date folds (01-28-2022, 03-04-2022, 03-05-2022, 03-11-2022, 03-12-2022, 12-15-2021), or **five** if 12-15-2021 stays excluded ([AUDIO_ALIGNMENT_REPORT.md §6](AUDIO_ALIGNMENT_REPORT.md#6-session-pool-after-a3-and-a4)). This count is **provisional**: the A4 criteria were chosen after seeing the data and are not approved (D9). Until independent review, the conservative fallback stays documented: without the A4 reinstatements there are **five** date folds (01-28-2022, 03-05-2022, 03-11-2022, 03-12-2022, 12-15-2021), or **four** without 12-15-2021.
- If the secondary split scores higher, shared people or shared recording conditions could explain it. The two causes cannot be separated.

**Required wording with every Multi-TPC result:**

> Evaluated on held-out recording dates (primary) and held-out sessions (secondary). Participant identities are not available, so the same person may appear in both training and test data. Participant-independent generalization cannot be claimed.

## 3. Session inventory and status

- Only the **23 sessions in the archive** are eligible. This is a ceiling, not a target.
- Gaps in the session numbering are not investigated or filled. Unexpected files are reported and not used.
- Each session is marked **ACCEPT**, **ACCEPT WITH WARNING** or **EXCLUDE**, with its reasons. A session with a missing or unreadable required file is excluded.

| Session | Starting status | Reason |
|---|---|---|
| 02-11-2022 S2, S3 | **EXCLUDE** | I-1. They return only if checks A1–A5 pass **and** the size anomaly is explained. |
| 01-28-2022 S3, S5 and 12-15-2021 S2 | **ACCEPT WITH WARNING** | I-2 |
| 12-15-2021 (all) | Assessed separately | I-3: raw gaze format. S2 also carries the I-2 warning. |
| All others | Decided by the checks in §5 | — |

**Status after checks A1, A3 and A4 (Phase 4, 2026-12-18).** Checks A2, A5 and A6, crosstalk and the manual label-timing check (§6) have not been run, so no session is finally ACCEPTED yet. Evidence: [AUDIO_ALIGNMENT_REPORT.md](AUDIO_ALIGNMENT_REPORT.md).

| Session | Current status | Reason |
|---|---|---|
| 02-11-2022 S2 | **EXCLUDE, permanent** | Its gaze files are byte-identical copies of 01-28-2022 S2. No check can reinstate it. |
| 02-11-2022 S3 | **EXCLUDE** | I-1, A3 (5.1 s), and A4: after about 480 s, PC_2 and PC_3 no longer match their labels |
| 12-15-2021 S1, 01-28-2022 S2, S4 | **EXCLUDE** (D8 approved) | A4: slot files offset from each other by 0.18–0.40 s |
| 03-04-2022 S1, S2, S3 | **ELIGIBLE, trimmed** (D5; provisional, D9) | A3 mismatch resolved: A4 verified a common start. Cut to the end of the annotations. |
| 01-28-2022 S3, S5 | **ELIGIBLE, trimmed** (D5; provisional, D9) | A3 mismatch resolved: A4 verified that the audio starts with the labels. Cut to the end of the audio (236 s and 358 s). Replaces the starting I-2 warning. |
| 12-15-2021 S2–S4, 01-28-2022 S6, 03-05-2022 S1, S2, 03-11-2022 S1, S3, 03-12-2022 S1–S3 | **ELIGIBLE** (D6 warning resolved) | A3 spread 0.25–1 s. A4 shows that the audio starts with the labels, so the surplus is at the end and is cut. |
| 01-28-2022 S1, 03-11-2022 S2 | **ELIGIBLE** | Pass A3 without warning; A4 verified |

"Eligible" means that A1, A3 and A4 pass. It is not ACCEPT. The exact trimming boundaries of every eligible session are in `data/metadata/verification/multi_tpc_audio_alignment.json`. 12-15-2021 is still assessed separately (I-3).

## 4. Gaze column order (I-4)

The order is **UNRESOLVED** until the evidence below settles it. Code must not supply a default order.

| Test | Evidence family | Evidence for the horizontal (yaw) column | Limit |
|---|---|---|---|
| G1 Field of view | Value range | Its central 99% span exceeds 67°, the assumed vertical field of view (horizontal: 92°) | Inconclusive if neither column exceeds 67°. Percentiles limit the effect of spline overshoot. |
| G2 Gaze target | Behaviour | It separates "left" from "right" `P{n} Gaze` frames better than the other column. This also suggests the yaw sign. | The labels were computed partly from the same gaze data, so this is not fully independent. Head turns weaken the effect. |
| G3 Head movement | Head motion | It counter-moves with head yaw, while the other column counter-moves with head pitch | Usable only once the mocap head-axis order is confirmed |
| G4 Spread | Value range | It has the wider spread | Supporting evidence only |

**The order is CONFIRMED only if all of these hold:**

1. At least **two different evidence families** are conclusive and agree. G1 and G4 are both value-range tests and count as **one** family, so **value ranges alone never confirm the order**.
2. No conclusive test contradicts the result. All three families are used wherever the data allows.
3. At least 80% of conclusive participant recordings give the same answer.
4. No recording date contradicts it. 12-15-2021 is assessed separately because its files are raw.

**If the order stays ambiguous**, only axis-invariant features are used. These do not change when the columns are swapped:

- combined angular speed
- total dispersion over both axes
- fixation counts and durations
- distance from the running median gaze

Separate pitch and yaw features are dropped, and the limitation is stated with every result that uses gaze. The outcome and its evidence are recorded in the preprocessing metadata.

## 5. Audio and synchronization (I-1, I-2)

| Check | Method | Warning | Exclude |
|---|---|---|---|
| A1 Header | Sample rate, channels, bit depth, frame count | Differs from the other sessions | Unreadable |
| A2 Content | Digital silence, clipping, duplicated audio across the three slots | Clipping above 1% of samples | Empty or duplicated track |
| A3 Duration | Audio, gaze, mocap and annotation lengths in 60 Hz frames | Spread of 0.25–1 s | Spread above 1 s |
| A4 Audio ↔ speaking labels | Lag of best match between audio energy and labels, in the first and last thirds, in sliding windows and per slot. Offsets between the slot files, from crosstalk. Criteria: [AUDIO_ALIGNMENT_REPORT.md §2](AUDIO_ALIGNMENT_REPORT.md#2-method) | Lag changes by more than 0.25 s | Lag changes by more than 0.5 s, no clear match, a slot that does not match its labels, or slot files more than 0.1 s apart |
| A5 Gaze ↔ audio, per recording | A5a: lag at which gaze best separates the gaze-target labels (eta²), whole file, thirds and windows. A5b: lag of gaze-speed ↔ own-audio-energy coupling against the other sessions. Negative control 02-11-2022 S2. Criteria pre-registered: [GAZE_AUDIO_ALIGNMENT_PLAN.md §4](GAZE_AUDIO_ALIGNMENT_PLAN.md#4-acceptance-criteria-pre-registered) | Lag above 0.1 s | Lag above 0.5 s, lag change or window spread above 0.5 s, or A5b more than 0.5 s from the other sessions. Not verified if the evidence is weak or the control passes |
| A6 Mocap ↔ nod/shake labels | Lag between head movement and labelled episodes | Lag above 0.1 s | Not used to exclude; affects Task D only |

Streams are cut to the verified common length. They are never stretched or shifted to make a session pass.

**A3 on the actual data (Phase 4):** seven sessions exceed 1 s (5.1–368 s), and no passing session exceeds 0.98 s. The limits are unchanged. Details: [GAZE_QUALITY_REPORT.md §6](GAZE_QUALITY_REPORT.md#6-session-level-problems).

- **D5:** a session with a length mismatch is trimmed only after check A4 verifies alignment in both the first and the last third, across the whole session, and between its slot files. The exact boundaries (frames and audio samples) are recorded with the lags that justify them. Equal or similar lengths never count as proof of alignment. **Result:** five sessions verified and trimmed. Sessions that A4 does not verify stay excluded.
- **D6:** there is no automatic tolerance for whole-second audio. Each 0.25–1 s warning was investigated by A4. 11 of the 13 are resolved, because the surplus is at the end. The other two (01-28-2022 S2, S4) fail A4 for slot offsets.
- **A1 headers:** 63 WAV files are 48 kHz stereo and the six 02-11-2022 files are 16 kHz mono, 16-bit PCM throughout. The rate is always read from the header and never assumed ([AUDIO_ALIGNMENT_REPORT.md §1](AUDIO_ALIGNMENT_REPORT.md#1-wav-headers-check-a1)).
- **D8 (approved 2026-12-21):** sessions with offset slot files stay excluded; their audio is not shifted or repaired.
- **D9 (not approved):** the A4 criteria were selected after seeing the data. They are documented but not frozen, and every A4-dependent status is provisional until independent review.
- **D10 (approved provisionally 2026-12-21):** the ~0.15 s label lead is treated as a property of the labels. Labels are not shifted; the manual label-timing check (§6) verifies onset timing.
- Details: [AUDIO_ALIGNMENT_REPORT.md §7](AUDIO_ALIGNMENT_REPORT.md#7-decisions-d8d10).

- **A5 (pre-registered and run 2026-12-21):** criteria, negative control and limitations are in [GAZE_AUDIO_ALIGNMENT_PLAN.md](GAZE_AUDIO_ALIGNMENT_PLAN.md). Of 54 recordings, 2 are verified, 1 has a warning, 3 are excluded and 48 are unverified, mainly for lack of power. The negative control discriminates and A5b contradicts no session. Results: [GAZE_AUDIO_ALIGNMENT_REPORT.md](GAZE_AUDIO_ALIGNMENT_REPORT.md).
- **D11 (decided 2026-12-21: option 2):** a revised check, A5-R, is proposed in [GAZE_AUDIO_ALIGNMENT_REVISED.md](GAZE_AUDIO_ALIGNMENT_REVISED.md). It is **post hoc and pending independent review**, and has not been run on real data. A5's results and its three exclusions stand, and no unverified recording counts as verified until a reviewed A5-R run says otherwise.

**Residual uncertainty, reported as a limitation:**
- Equal lengths do not prove a common start.
- A4 measures caption timing error as well as synchronization error.
- Speaking labels come from the audio and gesture labels from the mocap. No check here directly confirms that audio and mocap are aligned with each other.

### 5.1 Gaze signal quality (approved D1–D4, 2026-12-18)

Separate from synchronization. A sample is unusable if it is missing or reached faster than 1000°/s.

1. **Context rule:** a Task C prediction point is dropped if more than 5% of its 4 s gaze context is unusable (causal `valid_fraction_4s < 0.95`). It applies to every point of every recording.
   Exactly 5% passes.
2. **Recording category**, from the share of **prediction points** that rule 1 drops, not the share of unusable samples: suitable ≤ 10%, questionable > 10% and ≤ 50%, unsuitable > 50%. It never changes rule 1, and it never removes a recording from the dataset.
3. **Primary comparison:** suitable and questionable recordings, with rule 1 applied to both. Unsuitable recordings (currently only 03-11-2022 S1 PC_2) are used only in a sensitivity analysis. A second sensitivity analysis leaves out questionable recordings.

The rules are defined once in code (`ml/src/mba_ml/features/eye/gaze_quality.py`), and both the diagnostics and model-side selection use them. They are frozen before training, together with the other thresholds (§1). Values and effect on Task C: [GAZE_QUALITY_REPORT.md §5](GAZE_QUALITY_REPORT.md#5-suitability-of-the-gaze-signal).

## 6. Speaking-label timing (I-5)

1. **Crosstalk:** measure how strongly the other speakers appear on each participant's channel.
2. **Automatic check:** compare every caption-based turn onset with the nearest energy-based onset.
3. **Manual sample:** in each accepted session, draw one onset per participant slot (up to 69 clips) and one "silent" window (up to 23) with a fixed random seed. The reviewer marks the true onset without seeing the label. A second reviewer repeats 20 clips.
4. **Report:** signed median offset, median and 90th-percentile absolute offset, missed speech, reviewer agreement, and results per date. The energy detector is compared with the manual marks in the same way.

A label that starts **late** is the more serious error, because the supposedly silent input may already contain speech. The model would then detect speech instead of predicting it.

Clips stay on the local machine. Only aggregate figures are committed. The sample is small, so it estimates the timing error and does not prove the labels accurate.

## 7. Nod and shake labels (I-6)

- They are always called **algorithmic pseudo-labels**, never ground truth or human annotation.
- Checks: the columns are present, episode rates are plausible for each date, and episodes are plotted against head motion.
- The plots show whether the algorithm behaved consistently, **not** whether a real nod occurred. No video is released, so that cannot be checked.
- Task D metrics mean "agreement with the algorithm". Results stay in an exploratory section, outside the main conclusions and the app.

## 8. Task decision

### 8.1 Event-count feasibility (gate C4)

The **provisional** criterion is at least **150 distinct turn onsets** in accepted sessions, and at least 10 in every primary test fold. Distinct onsets are counted because one onset can produce two overlapping positive windows.

Before the criterion is frozen:
1. Count onsets, eligible windows and positive windows on the actual data, in accepted sessions only.
2. Tabulate them by date, session and participant slot, and for every fold of both splits.
3. Check whether a few sessions or slots supply most of the events, and how wide the confidence intervals are likely to be.
4. Record the final threshold and its reason here, before any training.

**Task C is not forced.** If the data is insufficient, the next suitable fallback applies.

### 8.2 Decision ladder

The first step whose conditions pass is used. Poor model performance is reported as a negative result and does not trigger a move down.

| Step | Task | Conditions |
|---|---|---|
| 0 | Turn onset within 1 s, caption-based labels | Gates C1–C5 pass |
| 1 | Turn onset within 1 s, labels rebuilt from audio energy | C3 fails for the captions, but the energy detector meets the C3 limits on the manual sample and crosstalk is acceptable |
| 2 | Turn onset within 2 s | Median absolute offset ≤ 500 ms and 90th percentile ≤ 1 s for the chosen label source |
| 3 | Next-speaker prediction at turn ends (C-alt-1) | Speaker order is reliable in the manual sample. Research only, because it needs three people. |
| 4 | Turn hold vs yield at pauses (C-alt-2) | Pause boundaries are reliable in the manual sample. Fits single-person input. |
| 5 | Descriptive analysis of gaze around speaker changes | At least some sessions are accepted. No predictive claim is made. |
| 6 | No Multi-TPC modelling | Tasks A and B are reported with the documented feasibility finding. Fusion is presented as an untrained design. |

Steps 1–4 must also pass C1, C2 and an event-count check like §8.1, applied to their own events. The gates are defined in [RESEARCH_TASK_DEFINITION.md §3.6](RESEARCH_TASK_DEFINITION.md#36-verification-gates-all-must-pass-before-phase-6-training).

## 9. Implementation status

The current tool (`ml/src/mba_ml/data/verify.py`) already checks the file inventory, WAV headers, stream lengths, gaze value ranges, annotation values, and turn and gesture counts.

**Not yet implemented:**

| Gap | Needed for |
|---|---|
| Session status in code (accept, warning, exclude). The status is currently recorded in this document and in the A4 report. | §3, §5 |
| Totals restricted to accepted sessions; they currently cover every session | §8.1 |
| Counts per fold for both splits | §8.1 |
| Gaze tests G1–G4 and the order decision | §4 |
| Audio content checks (A2) and lag check A6. A1 headers and A4 are implemented in `ml/src/mba_ml/data/audio_alignment.py`. A5 is implemented in `ml/src/mba_ml/data/gaze_alignment.py` with pre-registered criteria and has been run; results are in [GAZE_AUDIO_ALIGNMENT_REPORT.md](GAZE_AUDIO_ALIGNMENT_REPORT.md). The proposed A5-R is in `ml/src/mba_ml/data/gaze_alignment_revised.py`; only its synthetic study has been run, pending review. | §5 |
| Crosstalk, energy-based onsets and the manual-sample tools | §6 |
