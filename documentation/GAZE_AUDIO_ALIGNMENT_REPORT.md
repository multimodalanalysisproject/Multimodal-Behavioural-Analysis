# Multi-TPC gaze-to-audio alignment (check A5): results

Run on 2026-12-21 with the pre-registered criteria of [GAZE_AUDIO_ALIGNMENT_PLAN.md](GAZE_AUDIO_ALIGNMENT_PLAN.md) (SHA-256 `7f8c9f0f7b63d48704fc1500ffafecbc0231e688df0371aaf37f76073ef02890`, unchanged). The full output is in `data/metadata/verification/multi_tpc_gaze_alignment.json`. No raw file was changed and nothing was trimmed.

## Summary

- **A5 mostly could not decide.** Of 54 audited recordings (18 A4-verified sessions × 3 slots, control excluded): **2 verified, 1 warning, 3 excluded, 48 unverified.**
- The main cause is **lack of statistical power, not evidence of misalignment**. 338 of 585 windows (58%) and 38 of 108 thirds could not be scored at all, because fewer than two gaze-target classes had 10 s of valid gaze in them.
- **The negative control behaved as intended** (`discriminates: true`). None of the three 02-11-2022 S2 recordings verified, and its A5b peak lies at −104 s.
- **A5b is informative and contradicts nothing.** The pooled coupling peaks at −0.10 s (ratio 3.57). 14 of the 18 sessions are consistent with the others (deviation ≤ 0.17 s), 4 are uninformative, and none contradicts.
- **All three exclusions rest on a single window each** (see §3). Under the pre-registered rules they stand.
- Under the plan, unverified recordings are not usable in the primary analysis, so **A5 as pre-registered leaves 3 usable recordings**. This needs a decision (D11, §5) before any Task C work.

## 1. Pre-run review

| Item | Result |
|---|---|
| Criteria vs protocol §5 | The warning (0.1 s) and exclusion (0.5 s) limits match. The order of the A5a decision rules in code matches plan §4.1. |
| Criteria hash | Computed value equals the documented one, and the pinned test passes. |
| Lag sign | Independent synthetic check: gaze 0.5 s late gives lag +0.5 s in both eta² and correlation profiles, as documented. |
| 60 Hz to audio mapping | Frames come from the WAV header's sample count (`data_bytes / block_align`). At 48 kHz every frame has exactly 800 samples; at 16 kHz frames alternate between 266 and 267 samples (mean 266.67), and sample *i* goes to frame ⌊60*i*/rate⌋. |
| Negative control | Could a copied file make the control pass and block the whole dataset? Only if the 02-11-2022 S2 gaze labels had also been derived from the copied gaze. They were not: 02-11-2022 S2's gaze labels agree with 01-28-2022 S2's at chance level (P1 0.787 vs chance 0.788, P2 0.834 vs 0.834, P3 0.755 vs 0.759). So they came from the original, unreleased gaze, and the control is valid. This compares label files only, not an A5 statistic. |

No critical issue was found, so A5 was run without changing any criterion.

## 2. Recording statuses

A5b column: status, session lag and deviation from its leave-one-session-out reference (−0.10 s for every session).

| Session | A5b | PC_1 | PC_2 | PC_3 |
|---|---|---|---|---|
| 12-15-2021 S2 | consistent (−0.08 s, 0.02) | **warning** (thirds −0.08/−0.02 s, window spread 0.12 s) | **verified** | unverified |
| 12-15-2021 S3 | consistent (−0.27 s, 0.17) | unverified (7/10 windows) | unverified (7/10) | unverified |
| 12-15-2021 S4 | consistent (−0.05 s, 0.05) | unverified (9/12) | unverified (3/12) | unverified |
| 01-28-2022 S1 | uninformative | unverified | unverified | unverified |
| 01-28-2022 S3 | consistent (−0.15 s, 0.05) | unverified | unverified | unverified |
| 01-28-2022 S5 | consistent (−0.12 s, 0.02) | unverified | unverified | unverified |
| 01-28-2022 S6 | consistent (−0.05 s, 0.05) | unverified | unverified (4/4 windows, a third unclear) | unverified |
| 03-04-2022 S1 | consistent (−0.23 s, 0.13) | unverified | unverified | unverified |
| 03-04-2022 S2 | consistent (−0.13 s, 0.03) | unverified | unverified | unverified |
| 03-04-2022 S3 | consistent (−0.18 s, 0.08) | unverified | unverified | unverified |
| 03-05-2022 S1 | uninformative | unverified | unverified | unverified |
| 03-05-2022 S2 | uninformative | unverified | unverified | unverified |
| 03-11-2022 S1 | consistent (−0.13 s, 0.03) | **exclude** (window spread 41 s) | unverified | **exclude** (window spread 0.58 s) |
| 03-11-2022 S2 | consistent (−0.20 s, 0.10) | **exclude** (window spread 98 s) | unverified | unverified |
| 03-11-2022 S3 | uninformative | unverified (11/15) | unverified | unverified |
| 03-12-2022 S1 | consistent (−0.05 s, 0.05) | unverified | unverified | unverified |
| 03-12-2022 S2 | consistent (−0.05 s, 0.05) | unverified | **verified** (12/13 windows, all lags 0.00 s) | unverified |
| 03-12-2022 S3 | consistent (−0.08 s, 0.02) | unverified | unverified (2/15) | unverified |
| 02-11-2022 S2 (control) | uninformative (−104 s) | unverified | unverified | unverified |

Not audited, because A4 did not verify them: 12-15-2021 S1, 01-28-2022 S2, S4 (slot offset, D8) and 02-11-2022 S3.

Unless noted, "unverified" means a first or last third had no clear peak, which in most cases is because it could not be scored at all.

## 3. Exclusions

Each exclusion rests on one window. In each of these recordings the thirds and the whole file peak within 0.04 s of zero.

| Recording | Clear windows | Deciding window |
|---|---|---|
| 03-11-2022 S1 PC_1 | 2 of 9 | 180 s window at −41.05 s (ratio 1.70); the other is at 0.00 s |
| 03-11-2022 S1 PC_3 | 7 of 9 | 360 s window at +0.55 s (ratio 1.61); the other six are within 0.03 s of zero |
| 03-11-2022 S2 PC_1 | 6 of 15 | 600 s window at +98.28 s (ratio 1.71); the other five are within 0.02 s |

The far-off windows (−41 s, +98 s) are not plausible as real cuts within a continuous recording, and their ratios are close to the 1.5 threshold. They look like spurious peaks that the window-spread rule does not guard against. The +0.55 s window in 03-11-2022 S1 PC_3 is in range for a real local cut, but it is supported by one weak window only. These are observations; the statuses stand as pre-registered.

## 4. Why A5a lacks power

- A 120 s window, or a third, is scored only if at least two gaze-target classes each have 10 s of valid gaze. The labels are dominated by one class (for example, 02-11-2022 S2 P2 is almost entirely class 0), so most windows fail this check before any lag is measured.
- Where a window can be scored, the class separation is often weak (ratios near 1.5).
- Descriptively, and not as a criterion: in 30 of 54 recordings the **whole-file** peak is clear and within ±0.1 s of zero. A5a is therefore mostly *uninformative* rather than contradicting a common index.
- A5b agrees with that reading, but only at the coarse level it can resolve: no session departs from the others by more than 0.17 s.

## 5. Decision D11

**Decided 2026-12-21: option 2.** The proposal is [GAZE_AUDIO_ALIGNMENT_REVISED.md](GAZE_AUDIO_ALIGNMENT_REVISED.md) (A5-R), post hoc and pending independent review. The results in this report are unchanged and remain the A5 record.

The pre-registered rule makes every unverified recording unusable in the primary analysis. That leaves 12-15-2021 S2 PC_1 and PC_2 and 03-12-2022 S2 PC_2, which is too few for Task C.

Options, none applied:

1. **Accept as is.** Task C moves down the decision ladder (protocol §8.2), because gaze-to-audio alignment cannot be verified for this dataset.
2. **Pre-register an amended A5** with more power, for example longer windows, a lower class minimum, a robust window-spread rule (such as a median or minimum count), or scoring on the whole file and thirds only. It would be chosen after seeing these results, so it carries the same data-dependent-selection limitation as D9. It needs independent review and would be reported as an amendment alongside these original results.
3. **Reclassify "unverified" as "not contradicted"** for recordings with a consistent A5b and no A5a exclusion, with a stated limitation. This changes the meaning of a pre-registered status, so it also needs review and would also be post hoc.

Whatever is chosen, these original results stay reported.

## 6. Limitations

All of [GAZE_AUDIO_ALIGNMENT_PLAN.md §5–6](GAZE_AUDIO_ALIGNMENT_PLAN.md#5-what-a5-cannot-show) applies, including:
- A5a checks the release index, not hardware synchrony.
- The gaze-to-audio link is transitive through A4, which is provisional under D9.
- A5b detects only gross, session-specific offsets.
- The A5b reference lag of −0.10 s (gaze speed changes slightly before speech energy) is behavioural. It is within the ±0.15 s label uncertainty (D10) and is not interpreted as an offset.
- 03-04-2022 results are not blind (earlier exploratory test).
