# Webcam Gaze Noise (Phase 4, Roadmap Task 5)

**Scope:** DEVELOPMENT_ROADMAP.md Phase 4, "Measure webcam gaze noise (for the Phase 6 augmentation)". This document fixes, before any data exists, how the noise of our webcam gaze estimator is measured, what is reported, and how Phase 6 uses it. Code: `mba_ml.features.eye.gaze_noise`. Tests: `ml/tests/test_gaze_noise.py` (synthetic series) and `ml/tests/test_gaze_noise_pipeline.py` (the real `webcam_gaze` CLI output from a scripted face and a random-weight model, read back by `measure`; no camera).

> **Webcam gaze noise: MEASURED on 2026-12-26 (session `webcamB_20261226_02`) as a PROVISIONAL, uncalibrated estimate. Task 5 is PENDING: the §4.2 logged-distance condition is not met, and no calibration is possible for now (no printer).** See §9 and [WEBCAM_SESSION_B_REPORT.md](WEBCAM_SESSION_B_REPORT.md).
>
> History (2026-12-24): before Session B no measurement existed and this banner read "NOT MEASURED". Every number in the tests is synthetic. A report built from synthetic data, from a `--no-gaze` session or from an unregistered model is never a webcam noise estimate. Nothing in the tests may be quoted as one.

## 1. Why Phase 6 needs this

Phase 6 runs a degradation experiment: it adds noise to the Multi-TPC eye-tracker gaze "at the level we measure for our webcam estimator" (SYSTEM_ARCHITECTURE.md §5.4; DATASET_ANALYSIS.md §6) and reports how much the fusion model loses. That is a sensitivity analysis. It does not show that the model transfers to webcam input, because webcam gaze differs from eye-tracker gaze in more than noise (bias, head-pose dependence, frame rate, failures).

The noise level must therefore be measured, not assumed. Until it is, Phase 6 can only run the degradation at a range of stated, hypothetical levels, labelled as such.

## 2. What is measured

The participant looks at known dots on the screen while `webcam_gaze` runs **with** a registered gaze model. Inside each fixation the true gaze is (nearly) constant, so variation in the estimate is estimator noise plus small eye movements (the estimate is an upper bound on estimator noise).

| Quantity | Definition | Unit |
|---|---|---|
| RMS-S2S | Root mean square of the angle between consecutive gaze samples within a fixation window, using only pairs no further apart than 1.5 × the frame interval. Also per axis (pitch, yaw) | degrees |
| STD | RMS angular deviation from the fixation's mean direction; also SD of pitch and of yaw | degrees |
| Lag-1 autocorrelation | Per axis, over consecutive samples only. Webcam noise is usually not white; this sets the AR(1) coefficient | none |
| Data loss | Share of 30 Hz grid slots in the fixation windows without gaze; gap lengths (median, p90, max, mean) | ratio, seconds |
| Effective frame rate | Frames analysed / duration | Hz |
| Accuracy (optional) | Mean angle between the estimate and the direction from the face centre to the target | degrees |
| Offset (optional) | Mean signed pitch and yaw error | degrees |

All gaze angles are camera-frame pitch and yaw from `frames.csv` (`pitch_cam_deg`, `yaw_cam_deg`; only frames with status `ok` count, and missing values are empty cells read as NaN), the same convention as the training labels (pitch = asin(−y), yaw = atan2(−x, −z)).

Session-level values are medians over valid fixations.

**Accuracy is approximate.** It needs the screen geometry (§4.3). The model assumes the screen lies in the camera's x-y plane, centred under the lens. A tilted laptop lid breaks that, so accuracy is reported, but it is not used for the Phase 6 noise level. Precision and data loss do not depend on the geometry.

## 3. Target script (fixed before any session)

| Item | Value |
|---|---|
| Script version | `mba-gaze-noise/1`, seed 20261224 |
| Grid | 3 × 3 at 10 %, 50 % and 90 % of screen width and height |
| Repeats | 2, shuffled with the fixed seed: 18 targets |
| Dwell | 3.0 s per target, after a 5.0 s introduction (59 s in total) |
| Settle | The first 0.8 s after each target appears is skipped (the saccade) |

`python -m mba_ml.features.eye.gaze_noise schedule` prints the script and its SHA-256. The presenter (`present`) draws a dot full screen in an OpenCV window and logs each onset on `time.monotonic()`. It never opens a camera. Esc aborts; an aborted log is marked `completed: false` and is never valid for Phase 6.

Alignment uses the pipeline's `quality.json` → `clock.origin_monotonic_s` (live camera only), the same mechanism as the blink test (WEBCAM_TEST_SESSION_PROTOCOL.md). A video file has no clock origin; `--offset-s` must then be given and is recorded.

## 4. Recording conditions

### 4.1 Preconditions (all needed; none are met today)

1. A gaze model trained, evaluated and registered under GAZE_MODEL_REGISTRATION.md, and activated by a person. `measure` refuses a model whose source does not start with `registry:` and a `--no-gaze` session.
2. A camera calibration from WEBCAM_CALIBRATION.md at the session resolution. Without it, the pipeline uses an approximate camera model and the report says so.
3. The participant's informed consent (WEBCAM_TEST_SESSION_PROTOCOL.md §2) and the project owner's separate explicit approval to use the camera. This session is **Session B** in that protocol.

### 4.2 Conditions

- The setup of WEBCAM_TEST_SESSION_PROTOCOL.md §3 (laptop, 1280×720, lighting); record it in the session notes.
- Face 50–70 cm from the camera, head still but not restrained.
- Glasses: record whether they are worn. A second session with the other condition is optional.
- The pipeline (`--camera 0 --width 1280 --height 720`) writes only `frames.csv`, `features.csv` and `quality.json`; it has no option to store video or images.

### 4.3 Screen geometry (for accuracy only)

Measure with a ruler:
- visible screen width and height in mm;
- the distance from the lens centre down to the top edge of the visible screen (`--camera-offset-mm`);
- screen resolution in pixels (the presenter's `--screen-px`).

Give `measure` all of `--screen-mm`, `--screen-px` and `--camera-offset-mm`, or none; partial geometry exits with code 2.

### 4.4 Procedure, step by step (Session B)

| Item | Value |
|---|---|
| Fixation targets | 9 dots (3 × 3 grid at 10 %, 50 % and 90 % of screen width and height), black dot on grey, full screen |
| Repetitions | Each position twice (18 fixations), order shuffled with seed 20261224. One session; an optional second session only for the other glasses condition |
| Duration | 5.0 s introduction + 18 × 3.0 s = 59 s of targets. The first 0.8 s of each target is excluded (saccade); 2.2 s per fixation is analysed |
| Distance | Face 50–70 cm from the camera; the pipeline's PnP face distance is logged per frame and must stay in range |
| Lighting | Even room light from in front or above; no window, lamp or screen glare behind the participant; no direct sunlight on the face; the same lighting for the whole session (note it in the session notes) |
| Head | Still but not restrained; a fixation where the face centre moves more than 20 mm is rejected (§5) |

1. Confirm the preconditions (§4.1): registered model, calibration if available, consent, camera approval.
2. Start the pipeline (live camera, gaze model on):
   `python -m mba_ml.inference.webcam_gaze --camera 0 --width 1280 --height 720 --landmarker <face_landmarker.task> --model-version <registered version> [--calibration <calibration.json>] --output-dir <session dir>`
3. In a second terminal, start the presenter:
   `python -m mba_ml.features.eye.gaze_noise present --screen-px <W> <H> --output <session dir>/targets.json`
   The participant follows each dot with their eyes and keeps their head still.
4. After the presenter finishes, stop the pipeline (Ctrl-C). It writes `frames.csv`, `features.csv` and `quality.json`; no images or video.
5. Measure the screen with a ruler (§4.3), then run:
   `python -m mba_ml.features.eye.gaze_noise measure --targets <session dir>/targets.json --session <session dir> --screen-mm <W> <H> --screen-px <W> <H> --camera-offset-mm <D> --output <session dir>/noise.json`

**How the noise is calculated.** Within each valid fixation window (onset + 0.8 s to the next onset), using only `status == ok` frames:
- precision **STD** is the RMS angle between each sample and the window's mean gaze direction;
- **RMS-S2S** is the RMS angle between consecutive samples that are at most 1.5 frame intervals apart;
- **lag-1 autocorrelation** is computed per axis on consecutive samples;
- **data loss** is the share of empty 30 Hz grid slots.

The session values are medians over valid fixations. Phase 6 uses the per-axis SD, AR(1) coefficient, effective frame rate, missing ratio and mean gap (§7). Until a valid Session B report exists, the noise value stays **NOT MEASURED**.

## 5. Quality checks

A fixation is rejected, with the reason recorded, when:
- fewer than 70 % of its grid frames carry gaze (`too_few_valid_frames`);
- it has fewer than 30 gaze samples (`too_few_samples`);
- the face centre (`face_center_x/y/z_mm`, from the PnP head pose) moved more than 20 mm from its median within the window (`head_moved`).

A session is **usable** only if at least 12 of the 18 fixations are valid. The report is **valid for Phase 6** only if the session is usable, the target log is complete, and the model is a registered one. Otherwise `valid_for_phase6` is false and the numbers stay in the development record.

These thresholds are set here, before any data, and change only with a written reason in this document.

## 6. Report (`mba-webcam-gaze-noise/1`)

`python -m mba_ml.features.eye.gaze_noise measure --targets targets.json --session <dir> [--screen-mm W H --screen-px W H --camera-offset-mm D] --output noise.json`

| Key | Content |
|---|---|
| `source` | `live webcam session`, or `UNREGISTERED MODEL - development only` |
| `valid_for_phase6` | See §5 |
| `session` | Directory, estimator source, camera model, calibration, face-detected ratio |
| `target_log` | Path, completion, script version and SHA-256 |
| `alignment` | Clock origin and where it came from |
| `fixations` | Planned, valid, rejections by reason, per-fixation metrics and windows |
| `precision` | Medians of STD, RMS-S2S (combined and per axis), lag-1 per axis |
| `accuracy` | Median accuracy and offsets, or null without geometry |
| `data_loss` | Missing ratio and gap statistics |
| `effective_fps`, `usable`, `usable_rule`, `settings` | As named |
| `augmentation_parameters` | The Phase 6 noise model (§7) |

## 7. Phase 6 use

`augmentation_parameters` holds:
- `sd_deg` per axis (from the per-axis SD);
- `ar1_phi` per axis (lag-1 autocorrelation);
- `effective_fps`;
- `missing_ratio` and `mean_gap_s`.

`gaze_noise.degrade_gaze` applies them to a Multi-TPC gaze series:
1. causal resampling to the webcam frame rate (nearest earlier sample);
2. per-axis stationary AR(1) noise with the measured SD and coefficient;
3. gaps from a two-state Markov chain with the measured missing ratio and mean gap length.

**Axis caveat (I-4).** The Multi-TPC gaze column order is unresolved. Until it is, Phase 6 applies the larger of the two SDs to both columns, as `axis_note` in the report says.

The degradation result is reported as sensitivity to noise of this size, never as webcam performance.

## 8. Limitations

- One participant, one laptop, one lighting condition: the estimate describes that setup, not webcams in general.
- Fixational eye movements and small head motion are counted as noise, so the estimate is conservative (too high).
- Accuracy depends on approximate geometry (§2).
- The noise model (AR(1) plus Markov gaps) does not capture head-pose-dependent bias or failure bursts tied to blinks; these remain differences between webcam and eye-tracker gaze.

## 9. Result (2026-12-26)

Session `webcamB_20261226_02`: one consenting team member wearing glasses, MacBook Air built-in camera at 1280×720, registered and active model `gaze_estimator/v1`, **no calibration** (`calibration: null`, assumed 60° FOV), no screen geometry. Full record: [WEBCAM_SESSION_B_REPORT.md](WEBCAM_SESSION_B_REPORT.md). The methods, settings and thresholds above were not changed.

| Check (§4.2, §5) | Result |
|---|---|
| Target log complete, registered model | Yes (`completed: true`; `registry:gaze_estimator/v1`) |
| Fixations valid (≥ 12 of 18) | **17 of 18** (1 `head_moved`, 29.93 mm); `usable: true`; `valid_for_phase6: true` |
| 1280×720 | Yes |
| Face 50–70 cm, using the logged PnP distance | **Not met**: 718.7–785.8 mm in all fixation windows (median 725 mm), from the uncalibrated camera model |
| Physical distance, measured independently by the participant (not a pipeline value) | About **594 mm** (two A4 sheet lengths, 2 × 297 mm), set before recording. This is not the protocol's logged measure and does not satisfy §4.2 |
| Glasses recorded | Yes (glasses on) |
| Lighting, head still | Even frontal room light, participant-reported; head motion checked per fixation by `measure` |

| Measured noise (medians over 17 valid fixations) | Value |
|---|---|
| Precision STD | 1.7051° (pitch 1.0401°, yaw 1.2747°) |
| Precision RMS-S2S | 0.7949° (pitch 0.5336°, yaw 0.6182°) |
| Lag-1 autocorrelation | pitch 0.8543, yaw 0.8642 |
| Missing ratio | 0.0154 |
| Mean gap | 0.1389 s (6 gaps; max 0.2333 s) |
| Effective frame rate | 29.958 fps |
| Accuracy | **Not measured** (no screen geometry) |

Session `webcamB_20261226_01` (same day) is kept as history but is not the estimate. It was stopped 99 s late, which inflated its data-loss figures, and its logged distance was 859–890 mm. See WEBCAM_SESSION_B_REPORT.md §3.

**Provisional use for Phase 6 (decided 2026-12-26 from the existing rules; no criterion changed).**
- `noise.json` of session 02 meets this document's own Phase 6 rule (§5: usable, target log complete, registered model), so `valid_for_phase6: true` stands.
- The distance condition (§4.2) is not part of that rule. Its failure therefore blocks **formal Task 5 acceptance**, not the use of the parameters as a **provisional reference point**.
- Phase 6's gaze-degradation experiment is a sensitivity analysis over a range of noise levels (DEVELOPMENT_ROADMAP.md Phase 6), not a claim of webcam transfer. Session 02's parameters (`sd_deg` pitch 1.0401 / yaw 1.2747, `ar1_phi` 0.8543 / 0.8642, `effective_fps` 29.958, `missing_ratio` 0.0154, `mean_gap_s` 0.1389) may mark one point on that range, labelled **"provisional, uncalibrated, one participant with glasses, 17 fixations"**.
- Do not use them as the only noise level or as a validated webcam noise model. Apply the larger SD to both axes while the Multi-TPC axis order is unresolved (I-4).
- Not quantified: how much the uncalibrated camera model (assumed 60° FOV; logged distance about 1.22 × the physical distance) changes these precision values. Within-fixation spread is a relative measure and is expected to be less sensitive than accuracy, but that has not been measured.

Task 5 stays **pending**. A printed calibration board is not available (owner, 2026-12-26), so no calibrated session is planned for now. The 50–70 cm condition is unchanged.
