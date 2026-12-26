# Multi-TPC Audio Alignment Report (check A4)

Phase 4 (2026-12-18). Whether each session's audio is aligned with its speaking labels, and whether the three slot files of a session are aligned with each other. This answers D5 and D6 in [GAZE_QUALITY_REPORT.md §8](GAZE_QUALITY_REPORT.md#8-decisions-2026-12-18).

> **Status:** the audit criteria below are **provisional** and are frozen together with the other thresholds before training (protocol §1). Open decisions: §7.

**Summary**
- **Sample rates come from the headers:** 63 files are 48 kHz stereo and the six 02-11-2022 files are 16 kHz mono. None is 44.1 kHz.
- **Audio and labels agree in every session but one.** The audio starts with the labels and does not drift: the best lag is +0.12 to +0.18 s throughout (0.00 s in 12-15-2021 S1), and it changes by at most 0.12 s from the first to the last third.
- **Five excluded sessions are verified** (03-04-2022 S1–S3, 01-28-2022 S3 and S5). Their trimming boundaries are in §4. Together with the other changes, leave-one-date-out has **six** date folds again. This count is **provisional**: the A4 criteria are not yet approved (D9, §7), and the conservative five-fold fallback stays in force until independent review.
- **New problem: in three sessions the slot files are offset from each other** by 0.18–0.40 s (12-15-2021 S1, 01-28-2022 S2, 01-28-2022 S4). They are not verified and stay excluded (**D8 approved**, 2026-12-21). Their files are not shifted or repaired.
- **02-11-2022 S3 fails:** after about 8 minutes, the audio of PC_2 and PC_3 no longer matches their labels.

Code: `ml/src/mba_ml/data/audio_alignment.py`. All values: `data/metadata/verification/multi_tpc_audio_alignment.json`. Only file headers and in-memory energy envelopes were used. No audio was written, no feature was saved and no raw file was changed.

## 1. WAV headers (check A1)

Each header was parsed directly from its RIFF chunks and cross-checked with `soundfile`. They agree for all 69 files, and no data chunk is truncated.

| Files | Sample rate | Channels | Format | Samples per 60 Hz frame |
|---|---|---|---|---|
| 63 (all dates except 02-11-2022) | 48,000 Hz | 2 | 16-bit PCM | 800 |
| 6 (02-11-2022 S2, S3) | 16,000 Hz | 1 | 16-bit PCM | 266.67 (not a whole number) |

- The dataset description says 44.1 kHz. The headers say otherwise, and in every session that passes A3 the header durations match the gaze, mocap and annotation lengths to within 1 s. At 44.1 kHz they would be 8.8% off. **The headers are used, and no rate is ever assumed.**
- 16 kHz mono is one sixth of the bytes of 48 kHz stereo, which explains the file-size anomaly of I-1.
- 68 of 69 durations are whole seconds. The exception is 01-28-2022 S2 PC_2 (557.75 s).
- A sample *i* belongs to the 60 Hz frame ⌊*i* · 60 / rate⌋. This holds for both rates.

## 2. Method

**Audio vs labels.** For every slot, the 60 Hz log energy of its WAV file is correlated with its speaking labels (`P{n} audio` ≠ 0) at every lag up to ±130 s. Lag *L* means audio frame *t* + *L* matches label frame *t*, so a positive lag means the audio comes later than the labels. The three slots' correlation profiles are averaged, using each slot only where it has at least 10 s of labelled speech. This is done for:
- the whole session, with partial overlap allowed (this also tests audio that covers only the **end** of a session),
- the first and last thirds of the frames that labels and audio share (start offsets and drift),
- 2-minute windows every minute (internal gaps or jumps).

A peak is a **clear match** if r ≥ 0.10 and it beats every lag more than 10 s away by at least 0.05. Lags within 10 s are not used as background, because speech envelopes are correlated over several seconds.

**Slot files vs each other.** Every microphone picks up the other speakers (crosstalk). GCC-PHAT on 10 s waveform chunks (at least 24 per session, at most 30 s apart) gives the offset between each pair of files. A chunk is kept only if its three pair offsets agree to within 2 ms (*L*₁₂ + *L*₂₃ = *L*₁₃) and every peak is at least 10 times the median. A robust line (Theil–Sen, chunks more than 20 ms off are ignored) gives each pair's offset at the start and end of the session. Acoustic path differences between head-worn microphones are a few milliseconds, so anything larger is an offset between the files.

**Decision rules (provisional).**

| Result | Condition |
|---|---|
| Audio-label **verified** | Clear match in both thirds and over the whole session. Lag change between the thirds ≤ 0.25 s (A4 warning limit). Lags of the clear windows spread ≤ 0.25 s. At least 80% of windows clear. Start lag within ±0.5 s. Every slot with enough speech reaches r ≥ 0.10 at the pooled lag in both thirds. |
| Audio-label **exclude** | Lag change or window spread above 0.5 s (A4 exclusion limit), fewer than 80% clear windows, or a slot that does not match its labels |
| Audio-label **offset** | Start lag beyond ±0.5 s |
| Slots **synchronous** | At least 4 consistent chunks, and every pair within 0.1 s over the whole session |
| Session **verified** | Audio-label verified **and** slots synchronous. Only then are trimming boundaries recorded. |

Synthetic tests (`ml/tests/test_audio_alignment.py`) confirm that the rules find each fault they target: extra audio at the end (verified), shorter audio that starts with the labels (verified), audio that covers only the end (offset), audio that starts early (offset), a 20 s internal gap (exclude), one slot file 0.3 s late (slot offset), and one slot's labels replaced mid-session (exclude).

## 3. Results

| Session | Lag, whole / first / last third (s) | Change (s) | Clear windows | Window spread (s) | Largest slot offset (ms) | Status |
|---|---|---|---|---|---|---|
| 12-15-2021 S1 | +0.00 / +0.00 / +0.12 | 0.12 | 9 of 9 | 0.15 | 227 | **Slot offset** |
| 12-15-2021 S2 | +0.15 / +0.15 / +0.15 | 0.00 | 9 of 9 | 0.03 | 73 | **Verified** |
| 12-15-2021 S3 | +0.15 / +0.15 / +0.15 | 0.00 | 10 of 10 | 0.05 | 41 | **Verified** |
| 12-15-2021 S4 | +0.15 / +0.17 / +0.15 | 0.02 | 12 of 12 | 0.05 | 45 | **Verified** |
| 01-28-2022 S1 | +0.15 / +0.17 / +0.13 | 0.03 | 4 of 4 | 0.03 | 31 | **Verified** |
| 01-28-2022 S2 | +0.18 / +0.18 / +0.22 | 0.03 | 8 of 8 | 0.07 | 176 | **Slot offset** |
| 01-28-2022 S3 | +0.17 / +0.18 / +0.12 | 0.07 | 2 of 2 | 0.02 | 17 | **Verified** |
| 01-28-2022 S4 | +0.15 / +0.17 / +0.15 | 0.02 | 9 of 9 | 0.05 | 396 | **Slot offset** |
| 01-28-2022 S5 | +0.12 / +0.15 / +0.13 | 0.02 | 4 of 4 | 0.12 | 26 | **Verified** |
| 01-28-2022 S6 | +0.15 / +0.17 / +0.12 | 0.05 | 4 of 4 | 0.05 | 28 | **Verified** |
| 02-11-2022 S2 | +0.15 / +0.17 / +0.13 | 0.03 | 11 of 11 | 0.07 | 77 | **Verified** |
| 02-11-2022 S3 | +0.15 / +0.15 / +0.15 | 0.00 | 9 of 18 | 0.07 | 90 | **Exclude** |
| 03-04-2022 S1 | +0.15 / +0.15 / +0.15 | 0.00 | 12 of 12 | 0.08 | 57 | **Verified** |
| 03-04-2022 S2 | +0.13 / +0.13 / +0.13 | 0.00 | 12 of 12 | 0.17 | 58 | **Verified** |
| 03-04-2022 S3 | +0.17 / +0.17 / +0.17 | 0.00 | 13 of 13 | 0.03 | 53 | **Verified** |
| 03-05-2022 S1 | +0.15 / +0.13 / +0.17 | 0.03 | 13 of 13 | 0.08 | 55 | **Verified** |
| 03-05-2022 S2 | +0.15 / +0.15 / +0.12 | 0.03 | 14 of 14 | 0.15 | 65 | **Verified** |
| 03-11-2022 S1 | +0.17 / +0.15 / +0.17 | 0.02 | 9 of 9 | 0.05 | 36 | **Verified** |
| 03-11-2022 S2 | +0.15 / +0.15 / +0.15 | 0.00 | 15 of 15 | 0.08 | 66 | **Verified** |
| 03-11-2022 S3 | +0.15 / +0.15 / +0.13 | 0.02 | 15 of 15 | 0.05 | 76 | **Verified** |
| 03-12-2022 S1 | +0.15 / +0.15 / +0.10 | 0.05 | 15 of 15 | 0.15 | 76 | **Verified** |
| 03-12-2022 S2 | +0.15 / +0.15 / +0.13 | 0.02 | 13 of 13 | 0.13 | 59 | **Verified** |
| 03-12-2022 S3 | +0.13 / +0.15 / +0.13 | 0.02 | 15 of 15 | 0.17 | 59 | **Verified** |

- **The lag is the same everywhere.** In 22 sessions the whole-session lag is +0.12 to +0.18 s: the labels lead the audio energy by about 150 ms. A constant across dates points to the way the labels were made, not to per-session synchronization errors. It does not settle onset accuracy, which is the manual check of protocol §6. Labels that are **early** are the less harmful direction for Task C.
- **No drift between audio and labels:** the largest change between thirds in a verified session is 0.07 s, and the largest window spread is 0.17 s.
- **Slot files drift slowly in every session**, by up to 104 ppm (about 80 ms over 13 minutes). This looks like independent recording clocks, one per PC. In verified sessions it stays below 0.1 s.
- **Gaps:** no verified session shows an internal gap or jump.

## 4. Verified sessions with a length mismatch: trimming boundaries

Each stream is kept from frame 0 up to, but not including, the end frame. Audio samples are kept from 0 up to the end sample.

| Session | Problem (A3) | End frame (exclusive) | Duration kept | Limited by | Removed at the end | Audio samples kept, per slot |
|---|---|---|---|---|---|---|
| 03-04-2022 S1 | Gaze and audio longer | 47,308 | 788.467 s | annotations, mocap | gaze 807–810 frames, audio 872 frames | 0 to 37,846,400 (48 kHz) |
| 03-04-2022 S2 | Gaze and audio longer | 49,953 | 832.550 s | annotations, mocap | gaze 808–811, audio 867 | 0 to 39,962,400 |
| 03-04-2022 S3 | Gaze and audio longer | 50,484 | 841.400 s | annotations, mocap | gaze 901–906, audio 936 | 0 to 40,387,200 |
| 01-28-2022 S3 | Audio 123 s shorter | 14,160 | 236.000 s | audio | annotations and mocap 7,406, gaze 7,403–7,411 | 0 to 11,328,000 |
| 01-28-2022 S5 | Audio 71 s shorter | 21,480 | 358.000 s | audio | annotations and mocap 4,250, gaze 4,249–4,252 | 0 to 17,184,000 |

- **Evidence for 03-04-2022:** the audio lag is +0.13 to +0.17 s in both thirds and in every window, and the slot files stay within 58 ms. The extra audio therefore lies at the end. The extra gaze also lies at the end in 8 of 9 slots, by the gaze-target test in GAZE_QUALITY_REPORT.md §6. That test is weaker, and gaze-audio alignment as such has not been checked (A5).
- **Evidence for 01-28-2022 S3 and S5:** the audio starts with the labels (lag +0.12 to +0.18 s). The hypothesis that it covers the end of the session was tested by the wide search and rejected. The labels after the audio ends have no audio and are cut. S3 keeps 236 s of 359 s, and S5 keeps 358 s of 429 s.
- The boundaries are recorded, not applied. No processed file has been made yet. Boundaries for the other verified sessions are in the JSON file. In those, the cut removes only the audio's whole-second surplus and a few gaze frames.

## 5. Sessions that are not verified

| Session | Finding | Status |
|---|---|---|
| 01-28-2022 S4 | PC_2's file is 340–378 ms behind PC_1 and PC_3 throughout. PC_1 and PC_3 agree within 12 ms. | **Slot offset**; excluded (D8 approved) |
| 12-15-2021 S1 | PC_2 is 128–173 ms and PC_3 220–227 ms behind PC_1 | **Slot offset**; excluded (D8 approved) |
| 01-28-2022 S2 | PC_2 is 71–86 ms ahead of PC_1, and PC_3 58–88 ms behind it (PC_2 to PC_3: 128–176 ms). PC_2 is the file that is not a whole number of seconds long. | **Slot offset**; excluded (D8 approved) |
| 02-11-2022 S3 | After about 480 s, PC_2 and PC_3 no longer match their labels (r ≤ 0 at the pooled lag in the last third, despite 71 s and 149 s of labelled speech). Only 9 of 18 windows are clear. | **Exclude** (also I-1) |
| 02-11-2022 S2 | Audio verified, but its gaze files are copies of 01-28-2022 S2 | **Excluded permanently** |

In all three slot-offset sessions each file matches its own labels (§3). So the slot labels were probably made from each file separately, and **the offset is between the participants' timelines**. In 01-28-2022 S4, PC_2's speech would appear about 0.36 s late relative to the others. With a 1 s horizon, that is a large error for Task C, whose inputs come from one slot and whose labels come from another.

## 6. Session pool after A3 and A4

Eligible (A3 resolved, A4 verified): **18 sessions**, of which 15 are outside 12-15-2021. Other checks (A2, A5, A6, crosstalk, manual label timing) have still not been run, so no session is finally ACCEPTED.

Task C prediction points in these sessions, with the trimming of §4 and the approved gaze rules. "Primary" means rule 1 applied and unsuitable recordings left out:

| Date | All points | Primary points | Primary positive | Positive rate | Primary onsets |
|---|---|---|---|---|---|
| 01-28-2022 (S1, S3, S5, S6) | 4,378 | 4,349 | 493 | 11.34% | 276 |
| 03-04-2022 (S1–S3) | 9,341 | 9,079 | 835 | 9.20% | 472 |
| 03-05-2022 (S1, S2) | 6,178 | 6,136 | 568 | 9.26% | 318 |
| 03-11-2022 (S1–S3) | 8,789 | 7,708 | 657 | 8.52% | 357 |
| 03-12-2022 (S1–S3) | 9,710 | 9,685 | 1,293 | 13.35% | 715 |
| 12-15-2021 (S2–S4) | 7,307 | 7,247 | 896 | 12.36% | 482 |
| **Total** | 45,703 | 44,204 | 4,742 | 10.73% | 2,620 |
| Total without 12-15-2021 | 38,396 | 36,957 | 3,846 | 10.41% | 2,138 |

- **Six date folds, provisional** (five without 12-15-2021). The smallest has 276 onsets, far above the 10 that gate C4 requires.
- **Provisional:** the A4 criteria were chosen after seeing the data and are not frozen (D9 not approved). Until independent review approves them, the conservative fallback stays documented: if they are rejected, the A4 reinstatements are void and leave-one-date-out uses **five** date folds (01-28-2022, 03-05-2022, 03-11-2022, 03-12-2022, 12-15-2021), or **four** without 12-15-2021. These counts would then have to be recomputed without 03-04-2022 and with 01-28-2022 S3, S5 removed.
- 03-04-2022 S2 PC_3 (questionable gaze) is now in the primary set.

## 7. Decisions D8–D10

Status as of 2026-12-21.

| # | Decision | Proposal | Status |
|---|---|---|---|
| D8 | Sessions whose slot files are offset from each other (12-15-2021 S1, 01-28-2022 S2, S4) | Keep them out. Shifting a file to repair the offset is forbidden by protocol §5. Reconsider only if the protocol is amended to allow a measured inter-slot correction, which would then need its own validation. | **Approved** (2026-12-21). The three sessions stay excluded; no audio file is shifted or repaired. |
| D9 | Approve the A4 criteria of §2 (clear match, 80% window coverage, per-slot r ≥ 0.10, slot offset ≤ 0.1 s) | Approve. They were set after seeing the data and must be frozen before training. | **Not approved.** The criteria are documented but **not frozen**. Results that depend on them (the five reinstated sessions, six folds) are provisional until independent review. See the limitation below. |
| D10 | The systematic +0.15 s audio-label lag | Treat it as a property of the labels. Measure onset accuracy in the manual check (protocol §6) before any correction. Don't shift labels now. | **Approved provisionally** (2026-12-21). The lag is treated as a systematic property of how the labels were generated. Labels are not corrected or shifted; onset timing is verified by the planned manual label-timing check. |

### 7.1 D9: data-dependent selection of the A4 criteria

The A4 criteria (±130 s search, background more than 10 s from the peak, margin ≥ 0.05, per-slot r ≥ 0.10 at the pooled lag, 80% window coverage, slot closure ≤ 2 ms and offset ≤ 0.1 s) were revised **after** seeing results on this data: the first version (±5 s search, robust z) was miscalibrated, and the per-slot rule was changed after 02-11-2022 S3 passed under it. The final criteria are therefore partly selected on the outcomes they decide. Synthetic tests show they detect the faults they target, but they cannot show that the criteria were not tuned, consciously or not, to admit particular sessions.

Consequences until independent review:
- The A4 verdicts, the five reinstated sessions and the six-fold split are **provisional**.
- **Provisional:** the A4 criteria were chosen after seeing the data and are not frozen (D9 not approved). Until independent review approves them, the conservative fallback stays documented: if they are rejected, the A4 reinstatements are void and leave-one-date-out uses **five** date folds (01-28-2022, 03-05-2022, 03-11-2022, 03-12-2022, 12-15-2021), or **four** without 12-15-2021.
- Every result reported on the six-fold split also reports the five-fold (conservative) split, or states that it was not run.
- A reviewer who did not take part in A4 should check the criteria against the evidence in the JSON file and either approve them, or replace them with criteria that are fixed before the audit is rerun.

## 8. Limitations

- The labels come from captions, so each lag mixes caption timing with synchronization error. "Verified" means a shared start and no drift, to within about 0.25 s. It is not frame accuracy.
- The check relates audio to the labels only. Audio–gaze and audio–mocap alignment remain unverified (A5, A6). The gaze trimming in §4 relies on the weaker gaze-target test.
- Slot sync depends on crosstalk. Chunks without enough crosstalk are dropped: 39% are kept overall (5–16 per session). Short excursions between kept chunks would be missed.
- The criteria were chosen on this data (D9, §7.1). Synthetic tests show that they find the faults they target, but not how often they would miss smaller ones.
- The +0.15 s audio-label lag (D10) is not corrected, so onset times carry an uncertainty of about that size until the manual check measures it.
