# Webcam Session B: live gaze inference and gaze noise (2026-12-26)

**Scope:** Phase 4, Task 3 (webcam inference, gaze stage) and Task 5 (webcam gaze noise). Procedure: [WEBCAM_TEST_SESSION_PROTOCOL.md](WEBCAM_TEST_SESSION_PROTOCOL.md) §9 (Session B) and [WEBCAM_GAZE_NOISE.md](WEBCAM_GAZE_NOISE.md) §4. Every number below comes from the session files listed in §5. Nothing was estimated or typed in from memory.

## Summary

| Item | Result |
|---|---|
| Sessions | Two. `webcamB_20261226_01` is kept as history and not used as evidence (§3). `webcamB_20261226_02` is the evidence session (§2) |
| Model | `registry:gaze_estimator/v1`, loaded through `active.json` (`{"gaze_estimator": "v1"}`, activated 2026-12-26) |
| Calibration | **None**: `calibration: null`, camera model `assumed_fov` (60° horizontal FOV, f = 1108.5 px at 1280×720). No printed board was available. The protocol allows this, and it is a limitation (§4) |
| Task 3, gaze on a live team-member recording | **Met.** Face-detected ratio 0.9995 (2,044 of 2,045 frames); gaze valid ratio 0.9702; all gaze values finite; mean gaze per target follows the target grid (§2.3) |
| Task 5, usability (≥ 12 of 18 fixations valid) | **Met**: 17 of 18 valid; `usable: true`; `valid_for_phase6: true` |
| Task 5, distance condition (WEBCAM_GAZE_NOISE.md §4.2: "the pipeline's PnP face distance is logged per frame and must stay in range", 50–70 cm) | **Not met.** Pipeline-estimated (logged) distance 718.7–785.8 mm in the fixation windows (0% of frames in 500–700 mm), from the uncalibrated camera model (§4) |
| Physical distance (independent, participant-measured; not a pipeline value) | About **594 mm** (two A4 sheet lengths, 2 × 297 mm), set before recording. Recorded separately; it does not replace the logged measure |
| Status of this session | **Provisional, uncalibrated experimental evidence.** Task 3: met. Task 5: **pending** (see §6) |
| Accuracy | **Not measured.** Screen geometry was not measured (`accuracy: null`) |

## 1. Setup and consent

- Participant: one consenting team member, wearing glasses. Consent, eyewear, approval and reasons are recorded in each session's `consent.txt`.
- Camera: MacBook Air built-in camera, 1280×720, live, no calibration.
- Screen: built-in display, presenter run at `--screen-px 2560 1664` (from `system_profiler`). Screen size in mm and the lens-to-screen offset were not measured.
- Script: `mba-gaze-noise/1`, SHA-256 `61e47614…a356171a`, 18 fixations (9 positions × 2), 59 s, `completed: true` in both sessions.
- Commands (as in the protocol, without `--calibration` and without `--model-version`, so the active version is used):
  - `python -m mba_ml.inference.webcam_gaze --camera 0 --width 1280 --height 720 --landmarker ~/mba-data/models/face_landmarker.task --output-dir <session dir>`
  - `python -m mba_ml.features.eye.gaze_noise present --screen-px 2560 1664 --output <session dir>/targets.json`
  - `python -m mba_ml.features.eye.gaze_noise measure --targets <session dir>/targets.json --session <session dir> --output <session dir>/noise.json`
- No video or images were saved.

## 2. Evidence session `webcamB_20261226_02`

Recorded 10:16:21–10:17:34. The presenter ran 10:16:33–10:17:33, and the pipeline was stopped with SIGINT 1 s after the last target (capture ends 0.02 s before the last target's scheduled end).

### 2.1 Pipeline (`quality.json`)

| Metric | Value |
|---|---|
| Frames received / analysed | 2,045 / 2,045 |
| Duration, effective frame rate | 68.675 s, 29.763 fps |
| Status counts | 1,984 `ok`, 39 `eyes_closed`, 21 `invalid_landmarks` (flagged `landmark_order_severe`), 1 `no_face`; no `pose_failed`, `implausible_distance` or detector errors |
| **Face-detected ratio** | **0.9995** (2,044 / 2,045); during the targets 1.0 (1,617 / 1,617) |
| Gaze valid ratio | 0.9702 |
| Gaps over 50 ms | 7, longest 0.329 s; 16 of 2,061 grid slots missing |
| Face distance (logged, assumed FOV) | median 725.2 mm, p05 686.4, p95 773.3 |
| Tracking guard | 137 verified checks; no lost or unconfirmed tracking |
| Blinks | 8; 0 long closures |
| `interrupted` | `true` (expected: stopped with SIGINT) |
| Estimator, calibration | `registry:gaze_estimator/v1`, `null` |

### 2.2 Gaze noise (`noise.json`)

Medians over the 17 valid fixations (settle 0.8 s, 2.2 s analysed per fixation).

| Quantity | Combined | Pitch | Yaw |
|---|---|---|---|
| Precision STD (deg) | 1.7051 | 1.0401 | 1.2747 |
| Precision RMS-S2S (deg) | 0.7949 | 0.5336 | 0.6182 |
| Lag-1 autocorrelation | | 0.8543 | 0.8642 |

| Data loss and timing | Value |
|---|---|
| Missing ratio (30 Hz grid from the first target onward) | 0.0154 (1,619 slots) |
| Gaps | 6; mean 0.1389 s, median 0.1167 s, p90 0.2167 s, max 0.2333 s |
| Effective frame rate | 29.958 fps |
| Fixations | 18 planned, 17 valid; 1 rejected `head_moved` (fixation 0, face motion 29.93 mm against the 20 mm limit); 0 `too_few_valid_frames`, 0 `too_few_samples` |
| Per-fixation STD range (valid and rejected) | 0.97–2.85° |
| Phase 6 `augmentation_parameters` | `sd_deg` pitch 1.0401, yaw 1.2747; `ar1_phi` pitch 0.8543, yaw 0.8642; `effective_fps` 29.958; `missing_ratio` 0.0154; `mean_gap_s` 0.1389. The file's axis note applies (Multi-TPC column order unresolved, I-4) |

### 2.3 Does the gaze respond to the targets? (diagnostic, not accuracy)

Mean `yaw_cam_deg` / `pitch_cam_deg` over each valid-window `ok` frame, averaged per target position (u, v = fraction of screen width, height):

| v \ u | 0.1 | 0.5 | 0.9 |
|---|---|---|---|
| 0.1 (top) | −3.57 / −7.32 | 1.07 / −7.93 | 1.04 / −10.39 |
| 0.5 | −5.37 / −8.68 | −1.32 / −8.91 | 1.35 / −10.82 |
| 0.9 (bottom) | −5.32 / −10.80 | −2.86 / −12.91 | 0.69 / −12.69 |

Spearman correlation over the 18 fixations: target u vs yaw 0.826; target v vs pitch −0.761. The gaze moves with the targets in both axes. The angular range is smaller than the screen subtends, and there is a top-row pitch/yaw asymmetry. Without screen geometry and calibration this is not an accuracy figure.

## 3. Session `webcamB_20261226_01` (history, not evidence)

Recorded 10:09–10:12 with the same setup. Kept unchanged.
- **Late stop.** The pipeline was launched as a background job from a non-interactive shell, which starts the process with SIGINT ignored. Python therefore installed no Ctrl-C handler, and the first SIGINT after the presenter (10:10:44) did nothing. The operator restored Python's default SIGINT handler in the running process with a debugger (`lldb`, `PyRun_SimpleString`), after the presenter had finished, and the second SIGINT stopped it cleanly. Capture ran 99.1 s past the last target. `measure` counts data loss from the first target to the end of capture, so the reported `missing_ratio` 0.185 and `mean_gap_s` 0.1294 include that period and do not represent the session (diagnostic within the target period: 0.0216).
- **Distance.** Logged distance 858.6–890.4 mm in every fixation window; the participant had not measured the distance.
- Tool result for the record: 18 of 18 valid, `valid_for_phase6: true`; precision STD 1.6915°, RMS-S2S 0.9994°; face-detected ratio 0.9779 over the whole capture.
- Consequence: a rerun was approved by the owner (§2). Session 02 was launched with `(trap - INT; exec python …) &`, which restores the default SIGINT disposition, and stopped 1 s after the last target.

## 4. Limitations

- **No calibration.** Head pose, face distance and the gaze normalisation use an assumed 60° FOV and zero distortion. WEBCAM_CALIBRATION.md calls this "for development only".
- **Distance condition.** In both sessions the logged distance is above the 50–70 cm range. In session 02 the participant set about 594 mm with two A4 lengths, and the logged median was 725 mm, about 1.22 times higher. Session 01 shows the same direction. This fits a real field of view wider than the assumed 60°, but that is an inference: no calibration was made, so the logged distance cannot be corrected and the condition stays **not met** as written. It can be closed by a calibrated rerun (WEBCAM_CALIBRATION.md), or by a written decision of the project owner on how to read the condition for uncalibrated sessions. The thresholds were not changed.
- **Accuracy not measured.** Screen width, height and lens offset were not measured.
- **One participant, one session, glasses on.** The noise estimate comes from 17 fixations of one person. The protocol's optional second session for the other eyewear condition was not run.
- **The CNN comparison of the MediaPipe mapping** (WEBCAM_GAZE_PIPELINE.md §2.2), listed by the protocol among Session B's Task 3 items, was not run. It needs no recording and is not part of the roadmap criterion.
- The tracking-guard thresholds remain untuned.

## 5. Files

All files are in `~/mba-data/processed/eye/webcam/`. They are local only and outside Git.

| Session | File | SHA-256 |
|---|---|---|
| 02 | `consent.txt` | `9b85662feb7bbcb9c0ef8af4787556369ef91f27eb51ddd16a5002c8c1e0e068` |
| 02 | `frames.csv` | `d859da46c0c956cf3cbb309b42fc16cf4984ec1680ecc236992923e8543eef43` |
| 02 | `features.csv` | `daf6813798fb95317e502e4d07b0781f995c50d9baa11bf236ec25b0e5059d03` |
| 02 | `quality.json` | `472ac24316ad25f83d3b1dc2d7d9a02d45774093e82880a7c32c9f9d22a6127a` |
| 02 | `targets.json` | `c0d0f8e57eed4e4239abc88e3b0c00b8311511806a9ba6b42f90a1c8bf82f59b` |
| 02 | `noise.json` | `45bd07b81ab86c5dea15518721073c8ec06ceb51cab7525a47f83831f5a6046e` |
| 01 | `consent.txt` | `6d0046a9b88336e7e9c52f61c7a8f391cd560313a100747ceca96c719d40f0cf` |
| 01 | `frames.csv` | `41821a7fe9e43d6d4d0f006363ed4ac5df6bc2951daf4e4a0e3c9903c24a3e90` |
| 01 | `features.csv` | `96a74979c371fbcd6d8874ce4db7f4b0013c6f6d07e59b2ecb4c0a1d4b6a30fa` |
| 01 | `quality.json` | `17c5235e524e8182f837af9ee9a771201ff278e626015873e25ef2921c7173e2` |
| 01 | `targets.json` | `03cf2ad2d189bce5d61e934dc65ed74437f901e3c34a9989ed2fa2fdfad55cb3` |
| 01 | `noise.json` | `8fb3131376bf56663ffa7ec6961739f187ff4feebbe8ed0626103587d66c8b1b` |

Pipeline logs (stderr): `~/mba-data/processed/eye/webcam/.webcamB_pipeline.log` (session 01) and `.webcamB_02_pipeline.log` (session 02).

## 6. Status and use (2026-12-26)

The owner cannot print a calibration board, so no calibrated rerun is planned. Session 02 stays the evidence session, as **provisional, uncalibrated experimental evidence**. All recordings and measurements in §2–§5 are unchanged.

- **Distance, two separate numbers.**
  - Pipeline estimate (logged PnP, assumed 60° FOV): 718.7–785.8 mm, median 725 mm.
  - Participant's physical measurement: about 594 mm (two A4 lengths).
  - Only the logged value is the protocol's measure, and it fails 50–70 cm. The physical value is context, not a pass.
- **Calibration:** none. Head pose, logged distance and gaze normalisation rely on an assumed field of view and zero lens distortion.
- **Accuracy:** not measured (no screen geometry; no calibration).
- **Task 5:** **pending**. The roadmap criterion ("Noise estimate recorded") names no calibration, but the project's fixed noise protocol (WEBCAM_GAZE_NOISE.md §4.2) requires the logged distance in range, and that is not met. The criterion was not changed.
- **Phase 6:** the parameters may be used provisionally as one labelled reference point in the gaze-degradation sensitivity analysis (WEBCAM_GAZE_NOISE.md §9), never as a validated webcam noise model.
