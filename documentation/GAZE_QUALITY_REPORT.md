# Multi-TPC Gaze Quality Report

Phase 4 (2026-12-17, reviewed 2026-12-18). Why four gaze recordings lose more than 2% of their samples to the 1000°/s velocity limit, and which recordings suit the turn-taking task (Task C).

> **Status (2026-12-18):** the gaze-quality rules in §5.1 are **approved** (D1–D4, §8) and are to be frozen before any model is trained (protocol §1). The session-level questions in §6 have been addressed by the audio-alignment check A4 (§9 and [AUDIO_ALIGNMENT_REPORT.md](AUDIO_ALIGNMENT_REPORT.md)), whose criteria still await approval (D9). The protocol as a whole is **not frozen**.

**Summary**
- The cause is **tracking failure**: gaze flips between two or more fixed positions, often on every frame. It is not isolated spikes, sustained jumps or marked missing data.
- The 1000°/s limit is **kept**. These jumps are faster than any human eye movement, and the limit is already generous.
- No recording is removed. One is **unsuitable** as a gaze input (03-11-2022 S1 PC_2) and three are **questionable**. The other 65 have a usable gaze signal, but 20 of those are in sessions that fail the stream-length check (§6).
- Applying the 5% context rule to every prediction point costs 2.9% of the points and leaves the positive rate almost unchanged (10.91% → 10.84%). Class-dependent loss is confined to the noisy recordings, mainly 03-11-2022 S1 PC_2 (§5.3).
- The stream-length check removes far more data than gaze quality does: 7 sessions and two whole recording dates (§6).

Source: `ml/src/mba_ml/features/eye/gaze_diagnostics.py`. Values for all 69 recordings: `data/metadata/verification/multi_tpc_gaze_quality.json`. `PC_n` is a seat slot, not a person.

## 1. The four recordings

| | 03-11-2022 S1 PC_2 | 03-11-2022 S1 PC_3 | 03-11-2022 S2 PC_2 | 03-04-2022 S2 PC_3 |
|---|---|---|---|---|
| **Rejected samples** | **13.52%** (5,120 of 37,878) | **6.37%** (2,413 of 37,876) | **5.72%** (3,497 of 61,135) | **2.86%** (1,451 of 50,761) |
| Median jump in one frame | 44.8° (≈2,690°/s) | 19.8° (≈1,190°/s) | 47.1° (≈2,830°/s) | 29.8° (≈1,790°/s) |
| Jumps in flicker (3 or more in quick succession) | 87% | 86% | 82% | 87% |
| Jumps in isolated spikes (out and back) | 9% | 8% | 11% | 6% |
| Sustained jumps (gaze stays there) | 2% | 4% | 5% | 3% |
| Jumps landing within 3° of a position held in the last 200 ms | 58% | 79% | 64% | 39% |
| Time spent in flicker | 20.2% | 9.4% | 8.0% | 4.1% |
| Longest flicker | 1.5 s | 2.0 s | 1.5 s | 1.4 s |
| Samples beyond ±46° | 20.3% | 0.2% | 16.7% | 2.5% |
| Missing rows (`NaN`) | 0 | 0 | 0 | 0 |

The median recording loses about 0.2%. The remaining jumps are two-jump moves that do not return.

## 2. Why the rate is high

**Flicker between fixed positions.** This is 03-11-2022 S1 PC_3 over 8 consecutive frames (0.13 s), first column only:

`38.9 → 22.9 → 38.4 → 23.1 → 38.4 → 23.0 → 38.1 → 23.1`

Both positions are stable to within about 1° while the signal switches between them on every frame. An eye cannot do this. It is what a tracker would produce if it switched between two candidate solutions, for example two pupil or reflection candidates. That mechanism is our **interpretation**: the eye videos are not released, so it cannot be confirmed.

| Possible cause | Finding |
|---|---|
| Isolated spikes | Present but minor: 6–11% of jumps |
| Sustained jumps | Rare: 2–5% of jumps |
| Marked missing data | None in these four files |
| Hidden gap filling | Not the direct cause. Segments too smooth for measured gaze cover 3–23% of these recordings, but some recordings with 37% have almost no jumps, and few jumps lie near such segments (1–5%). |
| Recording quality | **Main cause**, as described above |

**Pattern across sessions.** Slot PC_2 has the highest rejection rate in all three 03-11-2022 sessions (13.5%, 5.7%, 1.6%), which points to a lasting setup or calibration problem in that slot. Other slots on that date are clean (PC_1: 0.1–0.2%).

## 3. 03-11-2022 Session 1

**PC_2 (13.52%)** is the worst recording in the dataset.
- The problem runs through the whole session. Rejection exceeds 8% in 18 of 20 equal time slices, so cutting out a bad section would not fix it.
- 20% of samples lie beyond ±46°, the edge of the scene camera's assumed 92° horizontal view. Such values are questionable even when gaze is steady.
- 63% of the prediction points have a degraded 4 s context (§5). Of the 69 positive points (a turn starts within 1 s), **16 remain usable**.

**PC_3 (6.37%)** is affected mainly in the middle of the session. The start and the last quarter are mostly clean. 31% of its contexts are degraded, and 14 of 21 positive points remain usable.

**PC_1 (0.19%)** is clean. The session as a whole does not need to be excluded for gaze quality.

**The rejection rate understates the damage.** The limit catches the jumps, not the wrong position itself. If gaze rests on the wrong position for two or more frames, the later ones pass. PC_2 spends 20.2% of its time in flicker, but only 13.5% of samples are rejected. Nothing in the file shows which position is the true one.

## 4. Why the limit stays at 1000°/s

- **Physiology:** published fits of human saccades level off at a peak velocity of about 500–550°/s ([PMC7166123](https://pmc.ncbi.nlm.nih.gov/articles/PMC7166123), [arXiv 1906.07183](https://arxiv.org/pdf/1906.07183)). Saccade duration is about 21 ms + 2.2 ms per degree, so a 45° movement takes about 120 ms, or 7 frames. Here it happens in one.
- **Raising it would hide the fault:** at 1500°/s, 03-11-2022 S1 PC_3 drops from 6.37% to 1.04%, although the flicker shown in §2 is still there.
- **Lowering it** to 700°/s rejects only a little more (13.5% → 15.7% for the worst recording) and still misses steady wrong positions.

| Rejected at | 700°/s | **1000°/s** | 1500°/s | 2000°/s |
|---|---|---|---|---|
| 03-11-2022 S1 PC_2 | 15.69% | **13.52%** | 11.82% | 9.66% |
| 03-11-2022 S1 PC_3 | 7.71% | **6.37%** | 1.04% | 0.51% |
| 03-11-2022 S2 PC_2 | 6.99% | **5.72%** | 4.66% | 4.38% |
| 03-04-2022 S2 PC_3 | 3.64% | **2.86%** | 1.89% | 1.15% |

## 5. Suitability of the gaze signal

### 5.1 Rules (approved D1, D2)

A sample is **unusable** if it is missing or rejected by the 1000°/s limit (`causal_validity_mask`). The rules work on two levels, and neither changes the other.

| Level | Rule | Applies to |
|---|---|---|
| **1. Context** | A prediction point is **degraded** if more than **5%** of its 4 s context (12 of 240 frames) is unusable. This is the same as causal `valid_fraction_4s < 0.95`. Exactly 5% is still usable. | **Every** prediction point of every recording, whatever the recording's category |
| **2. Recording** | From the share of its prediction points that rule 1 degrades: **suitable** at most 10%, **questionable** above 10% and at most 50%, **unsuitable** above 50% | Which recordings enter the main gaze comparison, and the sensitivity analyses |

- The recording category **never relaxes or tightens rule 1**. A degraded point in a suitable recording is dropped. A clean point in a questionable recording is kept.
- The category is computed from exact counts, not from the rounded share in the JSON file.
- The category measures the share of **prediction points** that rule 1 degrades, not the share of unusable samples (D2). The sample share understates flicker (§3).
- **One definition in code:** `ml/src/mba_ml/features/eye/gaze_quality.py`. The diagnostics and model-side point selection (`usable_points` on `valid_fraction_4s`) both call it, and a test checks that they agree for every possible count.
- The limits were chosen after seeing the gaze data but before any model exists. They were approved on 2026-12-18 and are frozen before training (protocol §1). Model results are never a reason to change them.
- "Suitable" refers to signal stability only. It does not show that the angles are accurate.

| Recording | Degraded points | Usable points | Usable positive points | Gaze signal |
|---|---|---|---|---|
| 03-11-2022 S1 PC_2 | 62.5% | 121 of 323 | 16 of 69 | **Unsuitable** |
| 03-11-2022 S2 PC_2 | 36.5% | 517 of 814 | 78 of 129 | **Questionable** |
| 03-11-2022 S1 PC_3 | 30.8% | 629 of 909 | 14 of 21 | **Questionable** |
| 03-04-2022 S2 PC_3 | 17.0% | 869 of 1,047 | 65 of 90 | **Questionable** (session also fails A3, §6) |
| All 65 others | at most 6.9% | — | — | **Suitable** |

**How firm the limits are.** Each limit lies in a wide gap in the data, so small changes do not move any recording:

| Limit | Value | Same result for any value between | Notes |
|---|---|---|---|
| Context | 5% | 5% and 10% | At 2%, 13 recordings exceed 10% degraded points; at 20%, only two do. At 10%, S1 PC_2 has 45.8% degraded points and would be questionable. |
| Suitable | 10% | 6.9% and 17.0% | Largest suitable recording against smallest questionable one |
| Unsuitable | 50% | 36.5% and 62.5% | Only S1 PC_2 lies above the gap |

**Use in Task C (approved D3, D4)**

| Label | Use in Task C |
|---|---|
| Suitable | Use. Rule 1 drops its degraded points. |
| Questionable | Use in the primary comparison, with rule 1 applied. Sensitivity: results without these recordings. |
| Unsuitable | Left out of the primary comparison; kept for sensitivity analysis, with rule 1 applied. The recording stays in the dataset, and the other slots of the session are unaffected. Currently only 03-11-2022 S1 PC_2. |

### 5.2 Effect on Task C

Prediction points (listener not speaking for 0.5 s, 0.5 s stride) in the **48 recordings of the 16 sessions that pass the stream-length check A3** (§6). Positive: a turn starts within 1 s. "Onsets" counts distinct turn onsets with at least one positive point.

| Point set | Points | Positive | Positive rate | Onsets | Smallest date fold (onsets) |
|---|---|---|---|---|---|
| All points (no gaze filter) | 41,302 | 4,506 | 10.91% | 2,468 | 318 (03-05-2022) |
| **Rule 1 on every recording** | 40,111 | 4,350 | 10.84% | 2,387 | 318 (03-05-2022) |
| **Rule 1, unsuitable recordings left out** (primary set) | 39,990 | 4,334 | 10.84% | 2,378 | 318 (03-05-2022) |
| Rule 1, suitable recordings only | 38,844 | 4,242 | 10.92% | 2,325 | 304 (03-11-2022) |
| Primary set without 12-15-2021 (36 recordings) | 30,372 | 3,256 | 10.72% | 1,796 | 318 (03-05-2022) |

- Rule 1 drops 2.9% of points and 3.5% of positive points. 779 of the 1,191 dropped points come from the three noisy recordings that pass A3.
- **03-11-2022 is the only date that loses much:** 438 onsets without the filter, 357 in the primary set, 304 with suitable recordings only. Every date fold keeps far more than the 10 onsets required by gate C4.
- For **03-11-2022 S1 PC_2**, 9 of its 38 onsets keep a usable point.

### 5.3 Class balance

| Recordings | Degraded, among positive points | Degraded, among negative points |
|---|---|---|
| 45 suitable recordings in sessions passing A3 | 1.05% | 1.05% |
| 03-11-2022 S1 PC_2 | 76.8% | 58.7% |
| 03-04-2022 S2 PC_3 | 27.8% | 16.0% |
| 03-11-2022 S2 PC_2 | 39.5% | 35.9% |
| 03-11-2022 S1 PC_3 | 33.3% | 30.7% |

- In suitable recordings, the filter is **independent of the class**: the mean unusable share in a context is 0.33% before a turn start and 0.30% otherwise.
- In **03-11-2022 S1 PC_2**, dropping degraded points lowers the positive rate from 21.4% to 13.2%. This is the main reason it stays out of the main results. In 03-04-2022 S2 PC_3 it drops from 8.6% to 7.5%; in the other two by less than one percentage point.
- Pooled over all recordings that pass A3, the positive rate barely changes (10.91% → 10.84%).
- A model could still learn from signal quality instead of gaze behaviour. Report a baseline that uses only `valid_fraction_4s`.

### 5.4 Comparing speech-only and fusion

- Speech-only, eye-only and fusion models are trained and **evaluated on the same point set**: the primary set of §5.2. A speech-only model scored on more points than a fusion model would not be comparable.
- The speech-only model is also reported on **all** points of the accepted sessions, to show what the gaze filter changes for speech alone.
- Sensitivity: the primary comparison is repeated (a) without questionable recordings and (b) with S1 PC_2 included under rule 1.
- Rule 1 uses only samples up to *t₀*, so the same filter could run in the application.

## 6. Session-level problems

These are separate from signal quality. Seven sessions exceed the provisional 1 s limit on stream-length differences (protocol §5, check A3), which calls for exclusion. Lengths in 60 Hz frames, relative to the annotation file:

| Session | Spread | What differs | Prediction points (positive) |
|---|---|---|---|
| 02-11-2022 S2 | 368.3 s | **Gaze files are copies of 01-28-2022 S2** (byte-identical; 33,465 frames against 43,968 annotation rows). Annotations are also 193 s shorter than mocap and audio. | 2,322 (323) |
| 01-28-2022 S3 | 123.5 s | Audio is 123.4 s **shorter**. Gaze, mocap and annotations agree within 5 frames. | 1,457 (115) |
| 01-28-2022 S5 | 70.9 s | Audio is 70.8 s **shorter**. The others agree within 2 frames. | 1,713 (134) |
| 03-04-2022 S1 | 14.5 s | Gaze 13.5 s and audio 14.5 s **longer** than annotations and mocap | 3,020 (300) |
| 03-04-2022 S2 | 14.4 s | Gaze 13.5 s and audio 14.4 s longer | 3,173 (263) |
| 03-04-2022 S3 | 15.6 s | Gaze 15.1 s and audio 15.6 s longer | 3,148 (316) |
| 02-11-2022 S3 | 5.1 s | Gaze 4.1 s and audio 5.1 s longer | 3,932 (466) |

- **The 1 s limit is not borderline.** The largest spread in a passing session is 0.98 s and the smallest failing one is 5.1 s.
- **Most passing spreads come from audio length.** In 68 of 69 audio files the length is a whole number of seconds. In passing sessions the audio is 2–59 frames longer than the annotations, while gaze, mocap and annotations differ by at most 6 frames (0.1 s). The extra audio puts 13 passing sessions in the A3 warning band (0.25–1 s). Whole-second audio is a likely explanation but **not an acceptance reason**: each warning stays open until it is investigated (D6).
- **Mocap and annotations always have the same length.** In the 03-04-2022 sessions and 02-11-2022 S3, they are the shorter streams.
- **Where the extra gaze lies.** Gaze angles separate the authors' gaze-target labels (`P{n} Gaze`) best when both files are aligned at the **start**. That holds in 8 of 9 slots of 03-04-2022 and 2 of 3 of 02-11-2022 S3. Aligned at the end, the separation is at background level. So the extra gaze is at the end of the file. These labels were computed from the same gaze, so this shows only that gaze and annotations share a start. **Nothing is known yet about the audio** (check A4).
- **Two whole dates are lost.** 02-11-2022 was already excluded (I-1). All three 03-04-2022 sessions also fail. Leave-one-date-out therefore has **five** date folds (01-28-2022, 03-05-2022, 03-11-2022, 03-12-2022, 12-15-2021), or **four** if 12-15-2021 stays excluded (D7).
- The failing sessions hold 18,765 prediction points. Leaving out the 02-11-2022 sessions, which stay excluded for I-1, that is 12,511 points (1,128 positive), about 30% of what passes.
- **03-04-2022 S2 PC_3 is affected by both problems.** Its gaze is questionable, and the session fails A3.
- **02-11-2022 S2 stays excluded.** Its gaze files are copies of another session, so no check can reinstate it. Its three "suitable" labels describe the 01-28-2022 S2 data.

| Combined status | Recordings |
|---|---|
| Suitable gaze, session passes the length check | 45 (12 of them from 12-15-2021, which the protocol assesses separately) |
| Suitable gaze, session fails the length check | 20 (3 of them the copied 02-11-2022 S2 files) |
| Questionable gaze, session passes | 2 (03-11-2022 S1 PC_3, S2 PC_2) |
| Questionable gaze, session fails | 1 (03-04-2022 S2 PC_3) |
| Unsuitable gaze, session passes | 1 (03-11-2022 S1 PC_2) |

## 7. Limitations

- **All released files look interpolated, including 12-15-2021.** Those files lack the `_gapfilled` suffix, but they contain no `NaN` and have a similar share of over-smooth segments (median 6% against 9%). Issue I-3 assumed they were raw. The smoothness test is a heuristic and misses short gaps, so this is an indication, not proof.
- The amount of tracking loss before the authors' gap filling is unknown.
- The authors' gaze-target labels (`P{n} Gaze`) may have been computed from the same faulty gaze. Treat them with caution in these four recordings.
- The jump categories and the 3°, 100 ms and 200 ms settings are descriptive choices. They do not affect which samples are rejected.
- The whole-recording diagnostics use future samples. They are for screening only and must not be model inputs.
- The Task C figures in §5.2–5.3 use the provisional Task C settings (`TurnOnsetConfig`) and the caption-based speaking labels, whose timing has not been checked yet (protocol §6). They will change if either does.
- Rule 1 counts only missing and velocity-rejected samples. Gaze resting on a wrong position passes it (§3), so a usable context can still contain wrong angles.
- The start-alignment finding in §6 rests on gaze-target labels derived from the same gaze. It is not a synchronization check and says nothing about the audio.


## 8. Decisions (2026-12-18)

| # | Decision | Status |
|---|---|---|
| D1 | Rule 1: a point is degraded if **more than 5%** of its preceding 4 s gaze context is unusable; exactly 5% passes. Categories: suitable ≤ 10% of points degraded, questionable > 10% and ≤ 50%, unsuitable > 50%. | **Approved** |
| D2 | Categories use the share of **prediction points** degraded by rule 1, not the share of unusable samples. | **Approved** |
| D3 | 03-11-2022 S1 PC_2 is left out of the primary comparison and kept for sensitivity analysis. | **Approved** |
| D4 | Questionable recordings are in the primary comparison. Rule 1 applies to every recording. Sensitivity results without questionable recordings are reported. | **Approved** |
| D5 | Sessions with unresolved stream-length mismatches stay **excluded** until check A4 verifies their alignment. Equal or similar lengths are never taken as proof of alignment. Verified sessions are trimmed at recorded boundaries. | **Resolved by A4 (2026-12-18):** 03-04-2022 S1–S3 and 01-28-2022 S3, S5 verified and trimmed; 02-11-2022 S3 fails ([AUDIO_ALIGNMENT_REPORT.md §4–5](AUDIO_ALIGNMENT_REPORT.md#4-verified-sessions-with-a-length-mismatch-trimming-boundaries)) |
| D6 | No automatic one-second tolerance. An audio-length difference of 0.25–1 s remains a **warning that needs investigation**. | **Approved** |
| D7 | Leave-one-date-out uses five date folds under the A3 exclusions, four without 12-15-2021, and is updated if D5 is resolved with verified alignment. | **Updated after A4:** six date folds, five without 12-15-2021, **provisional** until the A4 criteria are approved (D9). Conservative fallback: five, or four without 12-15-2021 |

02-11-2022 S2 stays **excluded** whatever D5 concludes: its gaze files are copies of 01-28-2022 S2.

## 9. Audio alignment (D5, D6)

The questions that stood here have been answered by check A4. See [AUDIO_ALIGNMENT_REPORT.md](AUDIO_ALIGNMENT_REPORT.md) for the headers, method, per-session evidence and trimming boundaries.

- **Verified and trimmed:** 03-04-2022 S1–S3 (the extra audio and gaze lie at the end) and 01-28-2022 S3, S5 (the audio covers the start of the session).
- **D6 warnings:** 11 of 13 resolved; 01-28-2022 S2 and S4 fail A4.
- **New:** in 12-15-2021 S1 and 01-28-2022 S2, S4 the slot files are offset from each other by 0.18–0.40 s. Those three sessions stay excluded (D8 approved, 2026-12-21).
- The gaze-quality figures of §5.2 cover the 16 sessions that passed A3. Figures for the session pool after A4 are in AUDIO_ALIGNMENT_REPORT.md §6. The gaze rules themselves are unchanged.
