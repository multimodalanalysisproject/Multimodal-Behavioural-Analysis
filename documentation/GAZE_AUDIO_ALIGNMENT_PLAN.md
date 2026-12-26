# Multi-TPC gaze-to-audio alignment (check A5): pre-registered plan

**Status: criteria pre-registered 2026-12-21, before any A5 outcome was inspected. Run on 2026-12-21 with these criteria unchanged; results in [GAZE_AUDIO_ALIGNMENT_REPORT.md](GAZE_AUDIO_ALIGNMENT_REPORT.md).**
Criteria fingerprint (SHA-256 of `criteria()` in `ml/src/mba_ml/data/gaze_alignment.py`):
`7f8c9f0f7b63d48704fc1500ffafecbc0231e688df0371aaf37f76073ef02890`. A test pins this value, so any change to a criterion fails the test suite and must be recorded here as an amendment with its date and reason.

Related: [MULTITPC_VERIFICATION_PROTOCOL.md §5](MULTITPC_VERIFICATION_PROTOCOL.md#5-audio-and-synchronization-i-1-i-2), [AUDIO_ALIGNMENT_REPORT.md](AUDIO_ALIGNMENT_REPORT.md) (A4), [GAZE_QUALITY_REPORT.md](GAZE_QUALITY_REPORT.md).

## 1. Purpose

Task C uses one participant's gaze to predict their own speech onsets, whose labels come from the audio. A4 tied each participant's audio to the annotation timeline (to within about 0.25 s, with a systematic +0.15 s label lead, D10). A5 asks whether the **gaze file** sits on the same timeline: same start, no internal cut and no drift.

A5 runs **per recording** (session × slot), because each slot has its own files and, as A4 showed, its own clock.

## 2. What can be compared (preconditions)

These were computed from file metadata and the A4 report only, before A5 was designed to its final form. They bound what A5 can see; they do not show alignment.

| Question | Finding | Consequence |
|---|---|---|
| Timestamps | No gaze, mocap, annotation or prosody file carries timestamps. Only the word files carry audio times (hh:mm:ss.mmm). | Alignment can only be inferred from content. There is no direct clock comparison. |
| Gaze frame rate | 60 Hz is documented and cannot be measured from the files. | A5a's drift test (first vs last third, window spread) is the only check on it. |
| Gaze vs annotation length, A4-verified sessions | −4 to +6 frames, except 03-04-2022 (+807 to +906, cut at the A4 boundary) and 02-11-2022 S2 (−10,504, copied gaze). | Small differences do not prove a common start (protocol §5). A5a searches ±130 s with partial overlap so that a start offset can be found. |
| Audio boundaries | Rate always read from the WAV header. At 48 kHz one frame is exactly 800 samples; at 16 kHz (02-11-2022) it is 266.67, so frame edges fall between samples. Sample *i* belongs to frame ⌊*i*·60/rate⌋. | At 48 kHz frame and sample boundaries coincide. 16 kHz files only occur in 02-11-2022, which is the negative control or excluded. |
| Slot clocks | Inter-slot drift 59–104 ppm (A4, crosstalk). Over 15 min this is at most about 0.09 s. | Below the A5 warning limit, but alignment is not shared across slots: each recording is judged on its own. |
| Prosody | 24–29 rows shorter than the annotations, and in 01-28-2022 S3 and S5 equal to the audio length. | Prosody does not share the annotation index and is not used by A5. |

The function `timeline_preconditions` records these values per session in the A5 report.

## 3. Procedure

Gaze samples that are missing or exceed the approved 1000 °/s limit (`causal_validity_mask`) are left out. Lag sign: gaze frame = reference frame + lag; a positive lag means gaze events come later. Energy envelopes are computed in memory for this check and are not saved as features.

### 3.1 A5a: gaze vs the gaze-target labels (main test)

The authors' `P{n} Gaze` labels (values 0, 1, 2) were derived from the gaze. If the released gaze file and annotation file share a row index, the gaze angles separate the label classes best at lag 0.

- Statistic: **eta²**, the between-class share of the total 2-D gaze variance, at each lag. It uses both angles together, so the unresolved column order (I-4) does not matter. Missing samples are masked. A lag is scored only if at least two classes each have 10 s of valid gaze and the overlap covers at least 80% of the shorter series.
- Measured on the whole file, its first and last thirds, and 120 s windows every 60 s, searching ±130 s.
- A peak is **clear** if it is positive and at least 1.5 times the largest value more than 10 s away.

### 3.2 A5b: gaze vs own audio, through behaviour (screen)

People move their eyes more or less while they speak. A5b correlates log gaze speed with the log energy of the participant's own audio channel at each lag, averages the three slots of a session, and compares the session's peak lag with a **leave-one-session-out** reference built from the other sessions.

- A slot is included only with at least 10 s of labelled speech (`P{n} audio` ≠ 0).
- The sign of the coupling is fixed once, at dataset level, from the largest |r| of the pooled profile.
- The screen is **informative** only if the pooled profile has a clear peak within ±2 s of zero. Otherwise every session is "uninformative" and A5 rests on A5a alone.
- Negative-control sessions are evaluated but do not enter the reference.

A5b compares gaze with the audio directly, but the latency of the coupling is behavioural and varies, so it can only detect gross offsets.

## 4. Acceptance criteria (pre-registered)

| Constant | Value | Meaning |
|---|---|---|
| `SEARCH_S` | 130 s | Lag search range (as A4) |
| `WINDOW_S`, `WINDOW_STEP_S` | 120 s, 60 s | Sliding windows |
| `MIN_OVERLAP` | 0.8 | Overlap needed to score a lag |
| `MIN_CLASS_S` | 10 s | Valid gaze per class; at least two classes |
| `BACKGROUND_EXCLUSION_S` | 10 s | Background lags lie further than this from the peak |
| `CLEAR_MIN_RATIO` | 1.5 | Peak / largest background |
| `A5A_WARN_S` | 0.1 s | Protocol §5 warning limit |
| `A5A_EXCLUDE_S` | 0.5 s | Protocol §5 exclusion limit |
| `MIN_CLEAR_WINDOW_SHARE` | 0.8 | Share of windows with a clear peak |
| `A5B_MAX_REFERENCE_LAG_S` | 2 s | Pooled coupling must peak this close to zero |
| `A5B_MAX_DEVIATION_S` | 0.5 s | A session further than this from its reference contradicts |
| `MIN_SPEECH_S` | 10 s | Labelled speech needed for a slot to join A5b |
| `NEGATIVE_CONTROLS` | 02-11-2022 S2 | Gaze known to belong to another session |

### 4.1 A5a verdict per recording, applied in this order

1. First or last third has no clear peak → **unverified**.
2. max(|first-third lag|, |last − first|, spread of clear window lags) > 0.5 s → **exclude** (start offset, internal cut or drift).
3. Whole file not clear, or fewer than 80% of windows clear → **unverified**.
4. |whole-file lag| > 0.5 s → **exclude**.
5. Any of these lags > 0.1 s → **warning**.
6. Otherwise → **verified**.

### 4.2 A5b verdict per session

**contradicts** if the session's clear peak lies more than 0.5 s from its leave-one-out reference; **consistent** if within; **uninformative** if there is no clear peak, too little speech, or the screen as a whole is not informative. Only "contradicts" changes a status.

### 4.3 Recording status

| A4 | A5a | A5b | Status |
|---|---|---|---|
| not verified | – | – | not_eligible (not audited) |
| verified | exclude | any | **exclude** |
| verified | any | contradicts | **exclude** |
| verified | unverified | otherwise | **unverified** |
| verified | warning | otherwise | **warning** |
| verified | verified | consistent or uninformative | **verified** |

An unverified recording is not usable in the primary analysis; this follows the rule that nothing is reinstated without verified evidence.

### 4.4 Negative control

02-11-2022 S2 passes A4, but its gaze files are byte-identical copies of 01-28-2022 S2, so its gaze is known to be misaligned with its own audio. If **any** of its recordings ends up "verified", A5 cannot tell aligned from misaligned gaze: the report sets `discriminates: false` and every "verified" recording in the dataset is demoted to "unverified". The control stays excluded whatever happens (protocol §3).

A known risk: if the authors computed the 02-11-2022 S2 gaze labels from the copied files, A5a will follow the copy and the control will pass. That outcome is a correct finding, that A5a checks the release and not the recording. It blocks every A5 verification, and any replacement test needs a new, reviewed pre-registration.

## 5. What A5 cannot show

- **Not frame-accurate gaze–audio synchrony.** A5a holds by construction if the authors labelled the same file they released. It verifies that the released gaze and annotation files share an index (no cut, offset or drift between them), not that the eye tracker and microphones were synchronised in hardware.
- The link from gaze to audio is **transitive** (gaze ↔ annotations by A5a, annotations ↔ audio by A4) and inherits A4's uncertainty: about 0.25 s, plus the uncorrected +0.15 s label lead (D10).
- **A5b detects only gross offsets** (beyond 0.5 s from other sessions, and only when coupling is clear). A constant offset shared by every session is invisible to it.
- A4 itself is provisional (D9). A5 audits only A4-verified sessions, so if the A4 criteria are rejected the A5 audit shrinks to the conservative session pool.

## 6. Limitations and disclosures

- **Earlier exploratory look.** Before this plan, a gaze-label eta² test was run on 03-04-2022 during A4 to see where its extra gaze frames lay. It supported a common start in 8 of 9 slots. That test is a precursor of A5a and was seen before the criteria were set, so A5a results for 03-04-2022 are not blind.
- The A5 thresholds reuse protocol §5's limits (0.1 s, 0.5 s) and A4's search design. The clear-peak ratio (1.5), window share (0.8) and class minimum (10 s) were chosen before any A5 outcome was seen, but were not calibrated on independent data. Synthetic tests (§7) show they detect the faults they target, not how often they miss smaller ones.
- Gaze column order (I-4) is unresolved. Neither A5a (eta²) nor A5b (gaze speed) depends on it, so no A5 result informs the order decision.
- Per-slot clocks mean results are per recording. A session can be partly usable.

## 7. Tests

`ml/tests/test_gaze_alignment.py` (26 tests), all on synthetic data:

- the criteria hash is pinned, and the protocol limits and negative control are as stated here;
- eta² matches a direct computation, handles missing samples, is unchanged when the gaze columns are swapped, and needs two classes;
- the masked correlation matches numpy, and the lag sign is as documented;
- A5a: aligned → verified; extra gaze at the end → verified; 13.5 s offset at the start → exclude; 0.2 s offset → warning; a 1 s internal cut → exclude; 0.5% clock drift → exclude; unrelated labels → unverified;
- A5b: reference and verdicts, negative coupling sign, uninformative cases;
- the status table and preconditions;
- end to end: an aligned dataset with a control discriminates; a 3 s gaze lead → contradicts and exclude; a slot-offset session is not audited; no input file is changed; a control that verifies blocks every verification.

## 8. Running it

Only after this plan is reviewed:

```
cd ml && uv run python -m mba_ml.data.gaze_alignment
```

It reads raw files without changing them and writes `data/metadata/verification/multi_tpc_gaze_alignment.json`, with the criteria and their hash. Results go into a separate A5 report. Any deviation from this plan is reported as a deviation, not folded into the criteria.
