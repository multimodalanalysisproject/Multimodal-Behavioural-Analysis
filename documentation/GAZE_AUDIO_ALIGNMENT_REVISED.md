# A5-R: revised gaze-to-audio alignment protocol (post-hoc proposal)

> **Status: POST-HOC PROPOSAL, PENDING INDEPENDENT REVIEW.** Written 2026-12-21 under decision D11 (option 2), **after** the original A5 results were seen. A5-R has **not** been run on any real recording; only synthetic data has been used. The code refuses to run on real data until a reviewer is recorded (§8).
>
> Criteria fingerprint (SHA-256 of `criteria()` in `ml/src/mba_ml/data/gaze_alignment_revised.py`): `1a902098399c81f775422a0976ddc54733de2cc77657cb4bfe0e74fbe0377041`, pinned by a test.

Related: original plan [GAZE_AUDIO_ALIGNMENT_PLAN.md](GAZE_AUDIO_ALIGNMENT_PLAN.md) (criteria `7f8c9f0f…2890`), original results [GAZE_AUDIO_ALIGNMENT_REPORT.md](GAZE_AUDIO_ALIGNMENT_REPORT.md), protocol [MULTITPC_VERIFICATION_PROTOCOL.md §5](MULTITPC_VERIFICATION_PROTOCOL.md#5-audio-and-synchronization-i-1-i-2).

## 1. Purpose and what is preserved

The original A5 left 48 of 54 recordings unverified. D11 chose to design a stronger test rather than accept that result or relabel "unverified" recordings.

Preserved without change:
- **The original A5 criteria, code behaviour and results.** `multi_tpc_gaze_alignment.json` is untouched. The only code change to `gaze_alignment.py` is an optional `min_class_s` argument to `eta2_profile`. Its default is A5's 10 s, so A5's output and hash are unchanged, and a test pins both.
- **Unverified recordings stay unverified under A5.** A5-R does not relabel them. If A5-R is approved and run, its results are reported next to A5's as a separate, post-hoc check.
- **The three A5 exclusions** (03-11-2022 S1 PC_1, S1 PC_3, S2 PC_1) stay excluded whatever A5-R finds (`A5_EXCLUSIONS_RETAINED`). Changing them needs independent evidence and an approved protocol change.
- **Unchanged rules:** the protocol limits (warning > 0.1 s, exclusion > 0.5 s), the A4 entry condition, A5b, and the negative-control rule (02-11-2022 S2; if any of its recordings verifies, nothing verifies).

## 2. Why A5 could not score most windows

This investigation used the real recordings' **gaze-target labels and gaze validity only**, plus A5's published results. No alignment statistic under new criteria was computed. Script output is summarised below.

| Segment | Class minimum 10 s | 5 s | 2 s |
|---|---|---|---|
| 120 s windows (A5) | **44%** scorable | 61% | 75% |
| 240 s windows | 60% | **75%** | 85% |
| 300 s windows | 67% | 79% | 88% |
| 600 s windows | 79% | 88% | 92% |
| Thirds | **63%** | 77% | 85% |

This table averages per recording over all 57 recordings, including the negative control. Pooled over the 54 non-control recordings, A5 could score 42% of windows and 65% of thirds, which is the reported 58% and 35% not scorable.

Findings:
1. **Missing gaze is not the cause.** Valid gaze is 86–100% per recording, median 99.7%. The share of 120 s windows that are scorable is the same (44%) whether invalid gaze is counted or ignored. The limiting factor is the labels.
2. **The labels are dominated by one class.** The dominant class covers 59–100% of frames (median 90%). The second class has a median of 50 s of valid gaze per recording, and less than 60 s in 31 of 54 recordings. A 120 s window rarely contains 10 s of it.
3. **Some recordings cannot be tested at all.** Eight non-control recordings have less than 9 s of their second class in the whole file: 01-28-2022 S1, S3, S5, S6 PC_1; 03-04-2022 S1, S2, S3 PC_3; and 03-05-2022 S2 PC_3. No window length helps them, so A5-R calls them **untestable** rather than leaving the cause unstated.
4. **Label changes are frequent** (median 57 per minute), so wherever the classes exist there is plenty of timing information. Longer windows and a lower class minimum recover most of it.
5. **All three A5 exclusions came from one rule.** A5's "spread of clear window lags" excluded a recording whenever any two clear windows differed by more than 0.5 s. In each case one window with a ratio of 1.6–1.7, just above the 1.5 threshold, decided the outcome. The synthetic study (§5) reproduces this. A5 excluded perfectly aligned recordings in 10 of 10 runs with a stray window, and 8 of 10 with noisy windows.

**Disclosure.** The A5-R window length (240 s) and class minimum (5 s) were chosen with this real-data scorability table in view. The aggregation rules were designed knowing which recordings A5 excluded and why. Those choices are therefore data-dependent, like the A4 criteria under D9. That is why A5-R is labelled post hoc and needs independent review.

## 3. Design: what changes

| | A5 | A5-R |
|---|---|---|
| Statistic | eta² of 2-D gaze vs gaze-target labels; clear = peak ≥ 1.5 × largest value > 10 s away | Same |
| Window | 120 s, step 60 s | 240 s, step 120 s; for short recordings, one third (minimum 60 s) |
| Class minimum | 10 s valid gaze in each of 2 classes | 5 s |
| Window aggregation | Any two clear windows > 0.5 s apart → exclude | Windows are compared with the whole-file lag. Exclusion needs corroboration (§4.2). An isolated discordant window can block verification but never exclude. |
| Insufficient labels | "unverified" (cause not stated) | **untestable**, reported separately |
| Weak evidence | "unverified" | **inconclusive** |
| Sensitivity | Assumed | **Positive control:** a 1 s offset injected in memory into the recording's own gaze must be recovered at +1 s (± 0.1 s), or the recording cannot be verified |
| Drift | Spread of window lags | Theil–Sen slope of window lag over time (95% CI excluding zero) × duration |

## 4. Proposed acceptance criteria

### 4.1 Constants

| Constant | Value | Meaning |
|---|---|---|
| `SEARCH_S`, `CLEAR_MIN_RATIO` | 130 s, 1.5 | As A5 |
| `WARN_S`, `EXCLUDE_S` | 0.1 s, 0.5 s | Protocol limits, as A5 |
| `WINDOW_S`, `MIN_WINDOW_S` | 240 s, 60 s | Window = min(240 s, max(60 s, recording / 3)); step half a window |
| `MIN_CLASS_S` | 5 s | Valid gaze per class, two classes needed |
| `MIN_SCORABLE_WINDOWS` | 3 | Fewer → untestable |
| `CONCORDANT_S` | 0.1 s | A clear window within this of the whole-file lag supports it |
| `MIN_CONCORDANT_INDEPENDENT` | 2 | Supporting windows that do not overlap |
| `MIN_CONCORDANT_SHARE` | 2/3 | Of clear windows |
| `STRONG_RATIO` | 3.0 | An isolated discordant window at least this clear blocks verification |
| `DRIFT_MIN_WINDOWS`, `DRIFT_NEAR_S`, `DRIFT_ALPHA` | 4, 5 s, 0.05 | Drift trend uses clear windows within 5 s of the whole-file lag |
| `INJECTED_OFFSET_S` | 1.0 s | Positive control |

### 4.2 Decision per recording, in this order

"Discordant" means a clear window more than 0.5 s from the whole-file lag *L*. "Independent" means the windows do not overlap.

1. The whole file cannot be scored, or fewer than 3 windows can be scored → **untestable**.
2. The whole file has no clear peak → **inconclusive**.
3. **Exclude** if any of these holds:
   - |*L*| > 0.5 s and at least 2 independent windows agree with *L* (within 0.1 s);
   - at least 2 discordant windows agree with each other within 0.1 s and include an independent pair (a cut or segment shift);
   - a significant drift trend projects a change of more than 0.5 s over the recording;
   - the thirds differ by more than 0.5 s and a discordant window agrees with the third that moved.
4. **Inconclusive** if any of these holds:
   - |*L*| > 0.5 s without window support;
   - fewer than 2 independent windows agree with *L*;
   - fewer than 2/3 of clear windows agree with *L*;
   - an isolated discordant window has a ratio ≥ 3;
   - the thirds differ by more than 0.5 s without window support;
   - the injected 1 s offset is not recovered.
5. **Warning** if the largest of |*L*|, |median supporting-window lag|, the significant drift change and the change between thirds exceeds 0.1 s.
6. Otherwise **verified**.

### 4.3 Recording status

| Condition | Status |
|---|---|
| A4 not verified | not_eligible |
| One of the three A5 exclusions | **exclude** (retained) |
| A5-R exclude, or A5b contradicts | exclude |
| A5-R untestable or inconclusive | untestable / inconclusive (**not verified**) |
| A5-R warning or verified, A5b consistent or uninformative | warning / verified |
| Any negative-control recording verified | every "verified" becomes "inconclusive" |

## 5. Synthetic validation

Run with `uv run python -m mba_ml.data.gaze_alignment_revised --synthetic`. Output: `data/metadata/verification/multi_tpc_gaze_alignment_revised_synthetic.json`.

Setup: 900 s recordings, 10 seeds per scenario. The default labels have class shares 85/10/5% and 0.3–2 s dwells, close to a typical real recording. The "balanced" scenarios use 1/3 shares, where A5 has enough power.

| Scenario | Acceptable A5-R outcome | A5 (original) | A5-R |
|---|---|---|---|
| Aligned, balanced labels | verified | verified 10 | verified 10 |
| Aligned + one strong stray window at −40 s, balanced | verified / inconclusive | **exclude 10** | verified 10 |
| Aligned, typical labels | verified | unverified 6, verified 4 | verified 10 |
| Aligned + weak stray window | verified | unverified 8, **exclude 2** | verified 10 |
| Aligned + two noisy stretches | verified / inconclusive | **exclude 8**, unverified 2 | verified 10 |
| Aligned, sparse labels (97/2/1%) | not exclude | unverified 10 | untestable 8, verified 2 |
| Aligned, short session (236 s) | verified | unverified 10 | verified 10 |
| Offset 0.2 s | warning | unverified 6, warning 4 | warning 10 |
| Offset 0.6 s / 1 s / 13.5 s | exclude | exclude 10 each | exclude 10 each |
| 1 s cut in the middle | exclude | exclude 10 | exclude 10 |
| Drift 0.03% (0.27 s over the recording) | warning / verified | unverified 5, warning 5 | warning 10 |
| Drift 0.1% / 0.5% | exclude | exclude 10 each | exclude 10 each |
| Weak labels (99.5/0.4/0.1%) | untestable | unverified 10 | untestable 10 |
| Unrelated labels | inconclusive / untestable | unverified 10 | inconclusive 10 |

Summary:
- A5-R gave an acceptable outcome in 170 of 170 runs.
- It never verified a recording with an offset ≥ 0.6 s, a cut or drift ≥ 0.1%.
- It never excluded an aligned recording.
- A5 falsely excluded an aligned recording in 20 of 50 runs of the stray-window and noisy-window scenarios combined.

Tests: `ml/tests/test_gaze_alignment_revised.py` (41 tests). They cover:
- the pinned hashes of A5-R and A5;
- the retained exclusions;
- the refusal to run on real data without a recorded review;
- every scenario at seed 0, and the false-exclusion contrast over three seeds;
- every aggregation rule on constructed evidence (weak vs strong isolated window, overlapping vs independent corroboration, unsupported offset, untestable, insensitive, warning);
- the status table;
- end-to-end runs on a synthetic dataset, including the negative control and the rule that a passing control blocks every verification.

**Limits of this validation.** The scenarios and their acceptable outcomes were written by the same author as the criteria, at the same time. They show that the rules do what they were designed to do; they are not an independent calibration. Real faults may not look like these.

## 6. What A5-R gives up, and remaining limitations

- **Short local faults are diluted.** A stretch of wrong gaze shorter than about half a window (about 2 min) that leaves the rest aligned may not be detected (see the stray-window scenarios). A lasting cut or offset is still detected, because it shifts every later window. A reviewer should judge whether short spliced segments are a realistic fault in this release.
- **Release index, not hardware.** As with A5, A5-R checks that the released gaze and annotation files share an index. Its link to audio goes through A4, which is provisional under D9, with about 0.25 s of uncertainty plus the uncorrected +0.15 s label lead (D10).
- **The positive control only tests a whole-file offset.** It shows that the recording's evidence can resolve 1 s, not 0.1 s.
- **Untestable recordings stay unusable for gaze–audio claims.** At least the eight recordings in §2 will be untestable under any window length, because the label information is not there.
- **The selection is data-dependent (§2 disclosure).** The 03-04-2022 results are also not blind (see the A5 plan §6).

## 7. How the revised validation supports the reusable framework and the application domains

The project's architecture runs one analysis pipeline for every domain, with domain differences held in configuration (SYSTEM_ARCHITECTURE §3.3, REQUIREMENTS DOM-4). The project documents name the domains Interview Analysis, Investigation Analysis and **Clinical Assessment**. The "Hospital" domain is read here as the Clinical Assessment workflow: descriptive and non-diagnostic (REQUIREMENTS DOM-3).

**Reusable parts of A5-R for the feature extraction framework:**
- **A per-recording alignment status with a stated reason** (verified, warning, inconclusive, untestable, exclude). Each feature set can carry this status alongside its gaze-quality category, so downstream code filters on recorded evidence, not assumptions. This is the same pattern as the single shared gaze-quality rules in `gaze_quality.py`.
- **Content-based lag profiles with corroborated aggregation.** The method works for any pair of streams where one is expected to explain the other (gaze vs gaze-target labels, audio energy vs speaking labels, head motion vs gesture labels for A6). The windowing, independent-support, drift and positive-control logic does not depend on which modality is involved. A6 could reuse it with its own pre-registered constants.
- **Separate untestable and inconclusive statuses.** The framework can tell "no information to check" from "checked and unclear", and never turns either into "aligned".

**How this matters for the domains:**
- **Training data for every domain.** The gaze-and-speech models that the app would use are trained on Multi-TPC. A5 / A5-R decide which recordings are used for training, so models trained on misaligned data do not reach any domain.
- **Live app sessions are a different situation.** In the app, webcam and microphone come from one browser recording (MediaRecorder) and are resampled onto a common 30 Hz grid, so alignment comes from a shared clock, not from content. A5-R's content-based test is not needed to align them. Its reporting rules carry over, though:
  - **Interview:** per-question segments are like A5-R windows. A segment-level indicator should not let one noisy segment decide a session-level statement. Segments without enough signal should be labelled "not assessable", not given a number.
  - **Clinical Assessment ("Hospital"):** measures are descriptive only. Gaze–speech timing measures should appear only when the underlying model's training data passed alignment checks. A session or segment that is untestable should show as "not available", never imputed, in line with the non-diagnostic notice.
  - **Webcam input:** fusion on webcam input stays experimental and unvalidated (REQUIREMENTS FUS-8). Passing A5-R on eye-tracker data says nothing about webcam gaze.

## 8. Independent review and running

**Reviewer checklist:**
1. Are the A5-R changes in §3 justified by the analysis in §2, and is the data-dependent selection acceptable with disclosure?
2. Are the constants in §4.1 acceptable? A reviewer may change them before the run, but not after.
3. Is the dilution of short local faults (§6) acceptable for this release?
4. Do the synthetic scenarios cover the faults that matter?
5. Confirm that the three A5 exclusions stay excluded, or state the independent evidence needed to revisit them.

**After approval:** record the reviewer, date and any changed constants here. A changed constant changes the hash, which must then be pinned again. Then run:

```
cd ml && uv run python -m mba_ml.data.gaze_alignment_revised --reviewed-by "<reviewer>"
```

The run reads raw files without changing them and writes `data/metadata/verification/multi_tpc_gaze_alignment_revised.json`. Results go into a separate A5-R report, next to (not replacing) the A5 report. Every recording that A5-R verifies but A5 did not is labelled "verified under A5-R (post hoc)".

**Review record:** *none yet.*
