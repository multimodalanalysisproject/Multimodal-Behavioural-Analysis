# A6 Mocap ↔ Gesture-Label Validation Protocol (Multi-TPC)

**Status: PROPOSED. Pending independent review. Not frozen. Not run on real recordings.**

| Item | Value |
|---|---|
| Criteria date | 2026-12-21 |
| Criteria SHA-256 | `b08fb00c31c73ce00f09b6c39f023198e40bb2c340c5a8fb3dde2a08a07025a0` |
| Hash definition | SHA-256 of `json.dumps(criteria(), sort_keys=True)` in `ml/src/mba_ml/data/gesture_alignment.py` |
| Pinned by | `test_criteria_are_pinned` in `ml/tests/test_gesture_alignment.py` |
| Implementation | `ml/src/mba_ml/data/gesture_alignment.py`. Its command-line entry point refuses to run on real data until a review is recorded in §12. |
| Synthetic evidence | 51 tests in `ml/tests/test_gesture_alignment.py`, all passing (8 added for the E7 negative control on 2026-12-21; criteria and hash unchanged) |

Tags used in this document:
- **[P]** marks an existing protocol requirement, from [MULTITPC_VERIFICATION_PROTOCOL.md](MULTITPC_VERIFICATION_PROTOCOL.md).
- **[N]** marks a new proposal made here. Every [N] item needs reviewer approval.

If any criterion changes, the hash changes, the pinned test fails, and the protocol has to be reviewed again.

---

## 1. Existing requirements [P]

| Source | Requirement |
|---|---|
| Protocol §5, A6 row | Measure the lag between head movement and the labelled nod/shake episodes. **Warning if the lag is above 0.1 s. A6 is not used to exclude anything.** It affects Task D only. |
| Protocol §7 (I-6) | Nod/shake labels are **algorithmic pseudo-labels**. Required checks: the columns are present, episode rates are plausible for each date, and episodes are plotted against head motion. These show whether the algorithm behaved consistently, not whether a real nod happened. Task D results stay exploratory. |
| Protocol §4, G3 | Gaze column order (I-4) can use head-movement evidence only once the mocap head-axis order is confirmed. |
| Session exclusions (D8) | 12-15-2021 S1 and 01-28-2022 S2 and S4 stay excluded. **A6 does not change them.** |
| D10 | The ~0.15 s label lead found in A4 is treated as a property of the labels. No shifting is applied. It is to be checked by the manual label-timing check. |
| Standing rules | No changes to raw data, no trimming, no training, no change to gaze-quality thresholds or to the 1000 °/s limit. Head pitch/yaw column order is not assumed. |

Everything below this section is **[N]** unless marked otherwise.

## 2. Data layout and its evidence [N]

| Fact | Evidence |
|---|---|
| Each mocap file has 66 space-separated columns, no header, CRLF line endings and no NaN | Read-only structure scan of all 69 files (aggregates only) |
| Columns 0–56 hold 19 joints × (x, y, z) local Euler angles in degrees | Authors' joints table; `csvtotxt-3p.py`, `Mocap_Separate.ipynb`, `Utils/data.py` |
| Head angles are columns **30, 31, 32**. Columns 63–65 are the head offset from the thorax, in mm. | Same sources; `Conversation_Demo/Data/main.cpp` |
| The authors' gesture code uses column 31 for **nodding** and column 32 for **headshaking** | `GesturalBackchannel.ipynb` names columns 30:33 "roll, pitch, yaw" |
| Rotation used by the authors' viewer: R = Rz(x)·Rx(y)·Ry(z), with GL y up | `main.cpp`. In the module this is order "xyz", with component→axis map x→2, y→0, z→1. |
| Labels join mocap by row index from frame 0, at 60 Hz | Annotation and mocap lengths are always equal. The authors' tool pairs gaze row k with mocap row k and stops at the shortest file. 02-11-2022 S2 is the exception: annotation 43,968 rows, mocap 55,534, gaze 33,465. |

**Uncertainty.** "Column 31 = pitch, 32 = yaw" is the **authors' convention**. Its physical meaning has not been verified. A6a tests the claim that matters for the labels: that column 31 drives the nod labels and column 32 drives the shake labels. A6 does **not** settle I-4: G3 needs the physical axes, and this protocol does not claim them.

## 3. Head-data quality checks (item 5) [N]

The structure scan found three kinds of anomaly. They need different handling, because two are only representation artefacts and one is lost data.

| Kind | What it looks like | Is the rotation real? | Handling |
|---|---|---|---|
| **Wrap-around** | A component jumps by about ±360° | Yes, it is the same rotation | Repair: unwrap |
| **Euler branch flip** | (x, y, z) jumps to (x+180, 180−y, z+180) | Yes, it is the same rotation | Repair: canonicalize so that y ∈ [−90, 90], then unwrap |
| **Genuine fast motion** | A large but continuous change in angle | Yes | Keep. Never flagged. |
| **Skeleton-fit failure** | The rotation itself jumps, or the head offset leaves its usual range | No | Mask. Never repaired. |

**Definitions.** Rotations are compared with the geodesic angle, θ = arccos((tr(RᵀR′) − 1)/2). Comparing raw components would mistake flips for motion.

1. **Fail frame.** A frame fails if any of these holds:
   - its geodesic step from the previous frame is above **15°** (900 °/s);
   - the length of its head offset (the head–thorax distance, a fixed bone length) differs from the recording's median length by more than **100 mm**;
   - it is NaN (missing data).

   The mask is then widened by **6 frames** on each side.
2. **Wrap event.** Outside the mask, a component steps by more than **30°**, and the step is within **30°** of a multiple of 360°.
3. **Flip event.** Outside the mask, a component steps by more than **30°**, and the geodesic step is at most **10°**.
4. **Genuine motion.** A continuous 400 °/s turn has a geodesic step of about 6.7° per frame. It triggers none of the rules above (this is tested).
5. **Category for each recording:**

   | Category | Condition |
   |---|---|
   | `clean` | Masked share ≤ 0.1%, and there are no wraps or flips |
   | `representation_only` | Masked share ≤ 0.1%, but there are wraps or flips |
   | `partial_failure` | Masked share above 0.1% and at most 50% |
   | `mostly_failed` | Masked share above 50% |

   **The category is reported only. It never excludes anything.**
6. **Convention scan.** For each of the six Euler orders, report the share of frames whose geodesic step is above 15°. Under the true order, branch flips are smooth. **Limitation:** an order and its reverse (xyz and zyx) are both smooth through a flip, so the scan identifies the order only up to reversal. The authors' code fixes xyz, so the scan is a consistency check, not proof.

Downstream use:
- A6a and A6c use the **repaired, masked** angles.
- A6b runs on both the **raw** and the repaired angles, because the released labels were made from raw angles.

## 4. The nine recordings flagged for investigation (item 6) [N]

These come from the structure scan (scratchpad only; no committed data). All nine are in sessions that A4 verified. **None is excluded or set aside.** All nine get the full quality report, A6a, A6b and A6c, with results reported per recording.

| Recording | Share of frames affected in the scan | Note |
|---|---|---|
| 03-12-2022 S1 PC_2 | 100% | |
| 01-28-2022 S1 PC_2 | 99% | |
| 01-28-2022 S5 PC_2 | 98% | |
| 03-12-2022 S3 PC_3 | 97% | |
| 03-11-2022 S3 PC_2 | 95% | 14% of frames have offset failures |
| 03-12-2022 S2 PC_2 | 77% | |
| 03-11-2022 S3 PC_3 | 56% | |
| 03-11-2022 S2 PC_2 | 22% | |
| 03-05-2022 S1 PC_2 | 7% | |

The scan's "affected" count includes wraps and flips, which A6 can repair. Its categories are therefore expected to differ from the §3 categories. Separating repairable recordings from damaged ones is the main purpose of the investigation.

**Hypothesis to report, untested.** Nod rates differ about 20× between dates (03-11-2022: 31.7/min, 02-11-2022: 1.6/min, summed over participants). Raw branch flips could create spurious labels. The synthetic study (§6) shows that a flip edge in a quiet stretch creates 0–2 spurious episodes, depending on the noise. A6b's raw-versus-repaired comparison measures this on real data.

## 5. A6a — label ↔ head-motion lag (items 2 and 7) [P threshold, N method]

- **Signals.**
  - Labels: column `nodding`, compared with motion |d(col 31)/dt|; column `headshaking`, compared with motion |d(col 32)/dt|.
  - The angles are repaired and masked as in §3.
  - Motion is a central difference ×60/2, in °/s.
- **Lag.**
  - Masked correlation profile between the labels and the motion, using A5's `masked_corr_profile`: minimum overlap 0.8, search ±130 s.
  - The peak must be clear: its ratio must be ≥ 1.5 over the background more than 10 s away. These values are reused from A5 unchanged.
  - Sign: label = motion + lag.
  - The profile is computed on the whole recording, and on its first and last thirds.
- **Positive control.** Inject labels shifted by 1 s. The recording is *sensitive* if the recovered lag is within 1.5 frames of 1 s.
- **Verdict** (A6 never excludes):

  | Status | Condition |
  |---|---|
  | `untestable` | Fewer than 10 episodes, or less than 60 s unmasked |
  | `inconclusive` | No clear peak, or not sensitive |
  | `warning` | \|lag\| > **0.1 s** [P], or the first and last thirds differ by more than 0.1 s |
  | `verified` | Otherwise |

- **Predicted shift (item 7).** The authors' code marks every episode **one frame late (+16.7 ms)**: `frame = index + 1` combined with positional `iloc`. The prediction is lag ≈ +1 frame.
  - The synthetic study shows that the A6a estimate carries a **shape-dependent ±1-frame bias**: a nod with the author shift measures +1 or +2 frames, and a shake measures 0.
  - A6a therefore reports `consistent_with_predicted_shift` = (|lag_frames − 1| ≤ 1) and cannot test the shift exactly.
  - What A6a can resolve exactly is the *difference*: author-shifted labels always measure exactly one frame more than unshifted ones (tested).
  - The one-frame shift is tested exactly by A6b.
- **Negative control (E7, implemented as `negative_control`).**
  - Each recording's head motion is paired with the labels of **another recording from a different session**. Recordings are sorted by (session, slot), and the donor is the next one in that order from another session. The pairing is deterministic and never uses the recording itself.
  - The donor must come from another session because partners in one conversation can nod at the same moments, so their labels are not unrelated.
  - Lengths are not matched: A6a truncates to the shorter series. This replaces the earlier "same length class" wording, which was never defined in the criteria.
  - The control is reported as "discriminates" when no control comes out `verified`, the same rule as A5's. If it does not discriminate, no A6a result counts as verified.
  - The pairing rule lives in code, not in `criteria()`, so the hash does not cover it. Approving E7 can either record it here as it stands or move it into the criteria, which would change the hash.

## 6. A6b — reproduce the detector (item 3) [N]. Report only.

This is a literal reproduction of `GesturalBackchannel.ipynb`, implemented as `detect_reference`, plus a vectorized `detect`. The two agree exactly in tests.

The algorithm:
- **States.** Each frame is compared with a neighbourhood of ±2 frames:
  - `stable` if the neighbourhood range is ≤ thr;
  - `extreme` if the frame equals the neighbourhood maximum or minimum;
  - otherwise `transient`.

  The first and last frames get no state.
- **Episodes.** An episode is marked between consecutive stable frames if it contains ≥ 2 extremes and every pair of adjacent extremes differs by more than thr.
- **Thresholds.** **2°** is the value in the code. **5°** is the value in the notebook text. Both are run.
- **Shift.** 1 is the authors' off-by-one; 0 is the corrected version.
- **Input.** Raw angles and repaired angles.

That gives 2 thresholds × 2 shifts × 2 inputs = 8 configurations per recording and gesture. For each configuration, report:
- frame agreement;
- Cohen's κ;
- episode precision, recall and F1 (any overlap counts);
- the episodes released and detected;
- the best configuration.

Results are grouped by date.

**Predictions, recorded before the run:**
1. On the dates in the notebook's shown run (02-11, 03-04, 03-05 and 03-12-2022), raw thr 2° with shift 1 should reproduce the labels (κ ≈ 1). Recordings with heavy flips are an exception.
2. The labels for 12-15-2021, 01-28-2022 and 03-11-2022 came from a run that was not shown. Their best configuration is **unknown** and is reported as found.
3. Wherever raw shift 1 matches best, the one-frame label shift is confirmed exactly.

A6b reports only. It changes no label, exclusion or threshold.

**Detector sensitivity (synthetic findings that affect how Task D is read):**
- **Smooth gestures are invisible to the detector.** A smooth sinusoidal nod (6°, 2.5 Hz) has a peak range below 2° over 5 frames, so its peaks count as "stable" and it is never detected. The detector catches only gestures with sharp turning points.
- **Detection depends on the slope at the turning point.** Noise was 0.05°, with 20 seeds for each slope:

  | Slope (°/frame) | Detected at 2° | Detected at 5° |
  |---|---|---|
  | 1.2, 1.5, 2.0 | 20/20 | 0/20 |
  | 2.5 | 20/20 | 17/20 |
  | 3.0, 4.0 | 20/20 | 20/20 |

- **Synthetic tests need noise.** Noise-free waves produce tied "extreme" frames at rest, and the adjacent-extreme rule then rejects the episode.

## 7. A6c — gaze ↔ head coupling (item 4) [N]. Exploratory, report only.

- **Head speed**, computed two ways: the geodesic step ×60, and the norm of the component differences, both from the repaired angles. The geodesic version does not depend on the axis convention.
- **Gaze speed**: A5's `log_gaze_speed`, which is symmetric in the gaze columns, so it does not assume the I-4 order.
- **Lag profile**: search ±130 s with the same clear-peak rule. Sign: gaze frame = mocap frame + lag.
- **Reported quantities**: lag, peak ratio, clear/not, and the agreement between the two head-speed variants.
- **Not used for**: I-4, exclusions, or any alignment decision. A6c is reported only.

## 8. Synthetic test plan and results (item 8) [N]

All tests are synthetic. No real recording is read; the loader test uses a temporary file.

The synthetic head (`simulate_head`):
- 600 s at 60 Hz;
- 60 nods on component 1 and 40 shakes on component 2;
- triangle gestures with half-periods of 8–12 frames;
- slow drift and 0.05° noise;
- offsets around (0, 0, 330) mm.

| Area | Test | Result |
|---|---|---|
| Pre-registration | Hash pinned; constants (0.1 s, 2° and 5°, shift 1, 66 columns, gesture columns) | pass |
| | All nine recordings listed; A6 excludes nothing; a 30 s lag gives a warning, never an exclusion | pass |
| | Real-data entry point refuses to run without a recorded review | pass |
| | Loader reads columns 30–32 and 63–65, leaves the file unchanged, rejects files without 66 columns | pass |
| Rotations | Orthonormal, det 1, Euler round trip (error < 1e-9) | pass |
| | Branch flip and ±720° wrap give the same rotation (geodesic < 1e-4°) | pass |
| **Wrap-around** | Two wraps → 2 wrap events, no fail frames, `representation_only` | pass |
| **Branch flips** | Flip over 3,000 frames → 2 flip events, no fail frames, `representation_only`; repaired angles equal the original | pass |
| Genuine motion | 400 °/s turn → `clean`, no flips | pass |
| Fit failure | 600-frame failure → masked (plus 6-frame margins), `partial_failure`, NaN in the repaired angles | pass |
| | Head offset +250 mm alone → masked | pass |
| | ≥ 50% failed → `mostly_failed` | pass |
| **Missing data** | NaN block → masked, `partial_failure`; detector gives no state inside a NaN neighbourhood | pass |
| Convention | Under a flip, xyz and zyx are smooth and the other four orders are not | pass |
| **Detector thresholds** | Vectorized detector equals the literal reproduction (2°/5° × shift 0/1 × 8 series, one containing NaN) | pass |
| | Shift 1 equals shift 0 moved one frame later; 60 episodes found | pass |
| | Slope 1.5 °/frame detected at 2° but not 5°; slope 4 detected at both; smooth sine not detected | pass |
| | Agreement metrics: identical gives κ = 1; a one-frame shift gives κ < 1 and episode F1 = 1 | pass |
| | A6b recovers the generating threshold and shift in all four cases | pass |
| | Over 10 flip positions, raw angles produce spurious episodes and repaired angles reproduce the labels exactly | pass |
| A6a | Aligned labels → `verified`, sensitive, consistent with the predicted shift | pass |
| | Author shift minus corrected shift = exactly 1 frame (nod and shake); \|corrected lag\| ≤ 1 frame | pass |
| **Offsets** | 0.2, 1.0 and 13.5 s → `warning`, lag recovered within 2.5 frames | pass |
| | Labels 0.5 s late after a mid-recording cut → `warning`, change between thirds 0.5 ± 0.1 s | pass |
| | Flip plus fit failure → still `verified` (masking works) | pass |
| | Fewer than 10 episodes → `untestable`; labels from another recording → not verified; insensitive → `inconclusive` | pass |
| | Negative-control rule | pass |
| **E7 negative control** | Pairs never use the same recording or session, cover every recording once, and are deterministic; a single session raises an error | pass |
| | Positive: all 5 matched recordings (3 sessions, unequal lengths) `verified`, for nods and shakes | pass |
| | Negative: all 5 donor-label controls not verified → `discriminates` True, for nods and shakes | pass |
| | The control can fail: a donor session holding a copy of the head file verifies → `discriminates` False | pass |
| | Unrelated labels, 12 seeds × nods and shakes: never `verified` | pass |
| | `a6a` alone equals the A6a part of `assess_gesture` | pass |
| A6c | VOR gaze at lags 0 and 0.5 s recovered by both variants; result unchanged when gaze columns are swapped; geodesic variant unaffected by flips | pass |

**Totals.** 51 A6 tests pass. The full suite has 412 passed (361 before A6). In an extra ad hoc run, 60 unrelated pairs (30 seeds × nods and shakes) gave 60 `inconclusive` and 0 `verified`. `ruff check` is clean. `ruff format --check`: only the 4 files that already failed before this work (gaze.py, matlab_gaze.py, test_gaze.py, test_matlab_gaze.py) still fail.

## 9. Outputs when approved [N]

`data/metadata/verification/multi_tpc_mocap_gesture_alignment.json` will hold aggregates only:
- the criteria hash;
- for each recording: the quality category, counts and masked share;
- for each recording and gesture: the A6a verdict, the A6b configuration table and the A6c lags;
- negative-control statuses.

No raw values and no per-frame arrays. A report, `MOCAP_GESTURE_ALIGNMENT_REPORT.md`, will follow.

## 10. Decisions requested from the reviewer

| # | Decision | Proposal |
|---|---|---|
| E1 | Quality thresholds: 15° geodesic step for a failure, 100 mm offset deviation, 30° jump, 10° flip tolerance, 6-frame margin | Approve as listed |
| E2 | Accept the authors' xyz order and the column 31/32 roles, with the convention scan as a consistency check | Approve, with the physical axes left unverified |
| E3 | A6a reports the predicted shift as ±1-frame consistency; A6b is the exact test | Approve |
| E4 | All nine flagged recordings are investigated and none is excluded | Approve (required by the brief) |
| E5 | A6b and A6c are report-only. Their results cannot change labels, exclusions or I-4 | Approve |
| E6 | The detector's blind spot for smooth gestures is noted in every Task D result | Approve |
| E7 | The negative control uses donor labels from a different session, next in sorted order, with truncation to the shorter series (§5) | Approve the pairing, and choose whether to pin it in the criteria (doing so changes the hash) |

## 11. Reviewer checklist

- [ ] [P] and [N] items are separated correctly, and the §5 A6 rule (warning > 0.1 s, never exclude) is kept unchanged.
- [ ] The rebuilt hash equals the value at the top of this document.
- [ ] The quality definitions separate wraps, flips, genuine motion and fit failures (§3; tests in §8).
- [ ] All nine recordings are included, with no exclusion route.
- [ ] The handling of the one-frame shift and the ±1-frame bias is sound.
- [ ] The A6b configurations and predictions were recorded before any real run.
- [ ] A6c makes no I-4 claim.
- [ ] No raw data changed; existing exclusions, A2 and A5-R are untouched.

## 12. Review record

None yet. Until a review is recorded here, A6 must not be run on real recordings.

## 13. Preserved decisions

- **A2** (AUDIO_CONTENT_PROTOCOL.md, hash 1c03224c…1cc7): pending independent review. Not changed.
- **A5-R** (GAZE_AUDIO_ALIGNMENT_REVISED.md, hash 1a902098…7041): pending independent review. Not changed.
- **A5** results (multi_tpc_gaze_alignment.json): not changed.
- **D8–D11**: as recorded in the verification protocol. Not changed.
