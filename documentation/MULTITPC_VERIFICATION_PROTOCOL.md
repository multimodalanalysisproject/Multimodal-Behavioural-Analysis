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
- With 02-11-2022 excluded there are six date folds, or five if 12-15-2021 is also excluded. The folds are uneven, so per-fold results are always shown.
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
| A4 Audio ↔ speaking labels | Lag of best match between audio energy and labels, in the first and last thirds | Lag changes by more than 0.25 s | Lag changes by more than 0.5 s, or no clear match |
| A5 Gaze ↔ gaze-target labels | Lag between gaze shifts and label changes | Lag above 0.1 s | Lag above 0.5 s |
| A6 Mocap ↔ nod/shake labels | Lag between head movement and labelled episodes | Lag above 0.1 s | Not used to exclude; affects Task D only |

Streams are cut to the verified common length. They are never stretched or shifted to make a session pass.

**Residual uncertainty, reported as a limitation:**
- Equal lengths do not prove a common start.
- A4 measures caption timing error as well as synchronization error.
- Speaking labels come from the audio and gesture labels from the mocap. No check here directly confirms that audio and mocap are aligned with each other.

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
| Session status (accept, warning, exclude); the length spread is measured but not acted on | §3, §5 |
| Totals restricted to accepted sessions; they currently cover every session | §8.1 |
| Counts per fold for both splits | §8.1 |
| Gaze tests G1–G4 and the order decision | §4 |
| Audio content checks (A2) and lag checks (A4–A6) | §5 |
| Crosstalk, energy-based onsets and the manual-sample tools | §6 |
