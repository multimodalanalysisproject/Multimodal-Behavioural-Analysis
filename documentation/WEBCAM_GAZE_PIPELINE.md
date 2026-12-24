# Webcam Gaze Pipeline (Phase 4)

> **Status (2026-12-24): infrastructure implemented; face detection and blinks checked live with `--no-gaze`; gaze on webcam input not yet checked.**
> - No webcam footage has been stored: live frames are processed in memory only.
> - The MediaPipe model is downloaded and verified (§2.1); the mapping was measured on 600 MPIIFaceGaze images (§2.2).
> - No gaze model has been trained or registered.
> - The pipeline refuses to start without an evaluated `gaze_estimator` version in the registry, unless the explicit `--no-gaze` mode is used (§6.1). That mode loads no gaze model and leaves every gaze field empty.
> - Live Session A ([WEBCAM_TEST_SESSION_PROTOCOL.md](WEBCAM_TEST_SESSION_PROTOCOL.md)) was run on 2026-12-24 (`webcamA_20261224_02`, `--no-gaze`) and passed: face-detected ratio 0.9901 (neutral 0.9955), cued-blink recall 0.9, long closures 3 of 3, 0 blinks in the eyes-open windows. Gaze inference on webcam input remains unverified until Session B, which needs a registered model.

The pipeline runs the eye part of the system on webcam video. It turns frames into gaze angles, blink events and causal gaze features, plus a quality report, in the same convention as the gaze CNN's training data (MPIIFaceGaze, [MPIIFACEGAZE_REVIEW_DECISIONS.md](MPIIFACEGAZE_REVIEW_DECISIONS.md)).

## 1. Data flow

```
frame (BGR) ─► MediaPipe Face Landmarker (478 points)
             ├─► 6 MPIIFaceGaze points ─► checks ─► PnP head pose + face centre
             │                                      └─► normalisation rotation (V1 settings)
             │                                           └─► 224×224 crop ─► gaze CNN ─► pitch/yaw (normalised)
             │                                                                  └─► de-normalise ─► pitch/yaw (camera)
             └─► eye aspect ratio (EAR) ─► eyes closed? / blinks
per-frame table ─► uniform time grid ─► causal gaze features (I-VT) + blink features
                                     └─► quality report
```

| Step | Code |
|---|---|
| Landmarks, mapping, checks, mapping validation | `ml/src/mba_ml/features/eye/face_landmarks.py` |
| Head pose, face centre, camera model, PnP validation | `ml/src/mba_ml/features/eye/head_pose.py` |
| Chessboard camera calibration, calibration JSON, loader | `ml/src/mba_ml/features/eye/camera_calibration.py` ([WEBCAM_CALIBRATION.md](WEBCAM_CALIBRATION.md)) |
| Normalisation and crop | `mpiifacegaze_prep.normalization_rotation`, `warp_matrix`, `warp_face`, reused unchanged |
| Gaze CNN interface | `ml/src/mba_ml/inference/gaze_estimator.py` |
| EAR and blinks | `ml/src/mba_ml/features/eye/blink.py` |
| Cued-blink logger and scorer for the test session | `ml/src/mba_ml/features/eye/blink_validation.py` ([WEBCAM_TEST_SESSION_PROTOCOL.md](WEBCAM_TEST_SESSION_PROTOCOL.md)) |
| Pipeline, grid, features, quality, CLI | `ml/src/mba_ml/inference/webcam_gaze.py` |
| Tests (synthetic, mocked MediaPipe, random or stub weights) | `ml/tests/test_webcam_features.py`, `ml/tests/test_webcam_gaze.py`, `ml/tests/test_blink_validation.py` (synthetic EAR only) |

## 2. MediaPipe → MPIIFaceGaze mapping

| MPIIFaceGaze point (image order, non-mirrored) | Anatomy (subject's side) | MediaPipe index |
|---|---|---|
| 1 | right eye, outer corner | 33 |
| 2 | right eye, inner corner | 133 |
| 3 | left eye, inner corner | 362 |
| 4 | left eye, outer corner | 263 |
| 5 | right mouth corner | 61 |
| 6 | left mouth corner | 291 |

**Not assumed equivalent.** The correspondence is anatomical. MediaPipe's mesh vertices and the dataset's annotated corners come from different definitions, and they may differ systematically (for example, where exactly an "eye corner" sits).

- **Checked on every frame** (`check_six_points`):
  - all points are finite and inside the image;
  - the outer eye corners are at least 40 px apart;
  - the image is not mirrored (selfie view puts the subject's right eye on the image right);
  - the dataset's own V8 landmark-order rule passes. "Severe" rejects the frame; "minor" and "moderate" are kept and flagged.
- **Measured offline** (`mapping_validation_report`, §2.2): the offset of each mapped point from the annotation, and its effect on the crop alignment.

### 2.1 Model file

| | |
|---|---|
| Source | `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task` (`float16/latest` currently serves the same object) |
| Location | `~/mba-data/models/face_landmarker.task` (outside git) |
| Size | 3,758,596 bytes |
| MD5 | `b0e7274907a1644404fef66b28dd6d85` (matches the storage object's `x-goog-hash`, `md5=sOcnSQehZEQE/vZrKN1thQ==`) |
| **SHA-256 (pinned)** | **`64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`** |
| Contents | `face_detector.tflite`, `face_landmarks_detector.tflite`, `geometry_pipeline_metadata_landmarks.binarypb`, `face_blendshapes.tflite` |
| Verified | 2026-12-24, mediapipe 1.4.0 |

Google publishes no SHA-256 for this file. The SHA-256 above was computed by us after the size and MD5 matched Google's storage metadata. It is pinned as `face_landmarks.FACE_LANDMARKER_SHA256`. The measurement CLI refuses any other file unless `--allow-unpinned-model` is passed, and the committed report records the hash it used.

### 2.2 Measured mapping (`data/metadata/verification/mediapipe_mpii_mapping.json`)

**Method.** The full method is in the report's `methodology` field.
- **Sample:** 40 images per participant, 600 in total, seed 20261224. The sample's image-ID SHA-256 is `fe977623…c210`. It includes 15 V9-excluded images, which are also reported separately.
- **Detection:** MediaPipe in **IMAGE mode**, so each image is processed independently (§2.3).
- **Offsets:** compared with the dataset annotations; usable sets only.
- **Crop alignment:** head pose from the annotated points and from the mapped points, both with the participant's calibrated camera, then compared.

| Result | Value |
|---|---|
| Face detected | 598 / 600 (99.67%) |
| Usable six-point set | **596 / 600 (99.33%)**; 581 / 585 (99.32%) excluding V9-excluded images |
| Rejections | `no_face` 2 (p12 day02/0022 and day02/0211, very dark); `outside_image` 2 (p08 day06/0037, p09 day18/0224) |
| V8 ordering | 0 severe, 0 moderate, 0 minor |
| Webcam pose checks on the mapped points | 596 / 596 pass (reprojection, distance) |

| Point offset vs annotation | Median px (eye-span fraction) | p95 px (fraction) | Max px (fraction) |
|---|---|---|---|
| right eye outer (33) | 3.0 (0.017) | 7.4 (0.038) | 12.8 (0.111) |
| right eye inner (133) | 7.1 (0.040) | 11.9 (0.057) | 18.4 (0.141) |
| left eye inner (362) | 8.4 (0.048) | 12.9 (0.064) | 16.0 (0.078) |
| left eye outer (263) | 2.6 (0.014) | 7.2 (0.037) | 23.3 (0.203) |
| mouth right (61) | 4.5 (0.025) | 10.0 (0.050) | 22.0 (0.098) |
| mouth left (291) | 4.8 (0.026) | 10.0 (0.053) | 18.8 (0.164) |

| Crop alignment, mapped vs annotated points | Median | p95 | p99 | Max |
|---|---|---|---|---|
| Normalisation rotation change (°) | 0.58 | 1.81 | 2.55 | 17.08 |
| Face-centre shift (mm) | 7.2 | 22.2 | 32.2 | 45.6 |
| Face-distance (crop scale) change | 1.4% | 4.4% | 6.8% | 8.3% |

The rotation change is above 2° for 2.7% of usable images and above 5° for one: p12 day04/0123 (17.1°, max offset 0.20 spans), which is not V9-excluded. Per participant, the median rotation change is 0.41–0.95° and the p95 is 1.0–2.8°. All 15 participants are listed in the report.

**Reading.**
- The mapping is consistent: nearly every face is found, and there are no ordering problems.
- The inner eye corners (133, 362) are systematically about 0.04–0.05 eye spans from the annotated inner corners. The outer corners are about 0.015 spans off. This is a definition difference, not noise.
- The face-centre shift is mostly along the line of sight:
  - depth: median 7.0 mm, p95 22.1 mm, which is the 1.4% crop-scale change;
  - sideways: median 1.2 mm, p95 2.6 mm, about 2–4 px in the 224 px crop (measured in a one-off read-only check, not stored in the report).
  - So webcam crops are slightly mis-scaled relative to training, but barely displaced.
- Whether this costs gaze accuracy can only be measured once a CNN is trained (feed it crops from both landmark sets).
- **Provisional status:** the mapping is accepted for webcam inference provisionally. That is pending the CNN comparison above, calibration (§7) and checks of gaze on live webcam input (Session B). Live Session A (2026-12-24) found a face in 99.0% of 8,318 frames, with 9 frames rejected as invalid landmarks (8 of them by the severe landmark-order rule); it did not test gaze.

### 2.3 Running modes and stale tracking

MediaPipe's VIDEO mode tracks: each result seeds the next search. A first measurement fed the 600 unrelated still images through VIDEO mode, and the carried-over state corrupted it:
- 143 faces were missed, all of which IMAGE mode finds;
- 15 landmark sets were 0.25–0.80 eye spans off but still passed every check.

A direct probe confirmed it: after one participant's image, VIDEO mode missed a shifted face that IMAGE mode found exactly. Hence:

- **Still images and verification:** `MediaPipeFaceLandmarker(..., running_mode="image")`. Each call is independent.
  - `mapping_validation_report` refuses any detector that does not declare IMAGE mode.
  - A real-model regression test (`test_real_image_mode_carries_no_state_between_unrelated_images`, run with `MBA_REAL_DATA_TESTS=1`) checks two things. First, an image's result is bit-identical whether or not another face came first. Second, a shifted face is found where it is, and a blank image after a face gives no face.
- **Consecutive webcam frames:** VIDEO mode, wrapped in `GuardedFaceLandmarker`, which is what the CLI uses.
  - **When it checks:** the tracker's result is compared with an independent IMAGE-mode detection of the same frame:
    - on re-acquisition;
    - on a jump of more than 0.5 eye spans since the previous frame;
    - every 15 tracked frames (0.5 s at 30 fps);
    - whenever the tracker finds no face.
  - **Outcomes,** added to the frame's flags and counted in the quality report's `tracking_guard`:
    - `tracking_verified`;
    - `stale_tracking_corrected`: disagreement above 0.15 eye spans; the independent result is used and the tracker is reset;
    - `tracking_lost_recovered`: the tracker missed a face that the independent detection found; the tracker is reset;
    - `tracking_unconfirmed`: the tracker saw a face the independent detection did not; the frame is dropped.
  - **Measured disagreement (logged from 2026-12-24).** `frames.csv` → `guard_disagreement_rel`: on a frame where a check compared two valid six-point sets (`tracking_verified` or `stale_tracking_corrected`), the largest distance between corresponding points of the tracked and the independent result, divided by the independent result's outer-eye-corner span (unit: eye spans; 0.15 is the decision threshold). Empty on every other frame: no check was due, either side had no face, or either side's points were unusable. It is recorded for later threshold review only; the decision is unchanged. The quality report summarises it as `guard_disagreement_rel` (`n_compared`, median, p95, max), or null without a guard. Files from before 2026-12-24, including Session A, lack the column; no values are reconstructed for them.
  - **What the guard does NOT catch.** Each limitation has a test that demonstrates it.
    - A stale track that does not jump passes unflagged between routine checks, for up to 14 frames (about 0.47 s).
    - Drift below 0.15 eye spans is never flagged.
    - If both detectors agree on the wrong face (another person, a face-like pattern), nothing is flagged. The check is consistency, not truth.
    - A miss by the independent detection rejects a correct track (a false rejection).
  - **Cost and tuning:** each check doubles the detection cost for that frame. The 0.15 and 0.5 thresholds come from still images (independent detections vs annotations: p95 0.067 spans, max 0.20) and have not been tuned on webcam data. Live Session A recorded only the flags (636 checks: 549 verified, 5 corrected, 3 unconfirmed); from 2026-12-24 `frames.csv` also records the measured disagreement (`guard_disagreement_rel`, §6), so later sessions can inform tuning. Session A has no such values and none are reconstructed.

## 3. Head pose and face centre

- **Face model.** The pipeline uses the 6-point model fitted by least squares to the dataset's clean annotated poses (`mpiifacegaze_v6_headpose.json`, `model_mm`; a test pins it). The face centre is `fc = R · mean(model) + t`, which reproduces the dataset's fc to within 0.024 mm on every image checked.
- **PnP.** Both planar (IPPE) solutions are refined on the full model, and the one with the lower reprojection error is kept. A solution is rejected if:
  - the face is behind the camera;
  - the face points away from the camera (R₂₂ ≤ 0; the real annotations have R₂₂ ≥ 0.51). This matters because a mirrored image of the near-planar face fits a turned-away pose almost perfectly;
  - the reprojection RMS exceeds 6% of the outer-eye-corner span. On the dataset this ratio has median 1.0%, 99th percentile 4.3% and maximum 4.8%.
- **Measured limit** (`data/metadata/verification/webcam_headpose_pnp.json`: 625 real images, read-only). The six points are almost coplanar (±0.6 mm depth), so head yaw and pitch are ambiguous. The normalisation, which uses only the head's x-axis and the face centre, is not.

| PnP vs the dataset's annotated pose | Median | 95th percentile | Max |
|---|---|---|---|
| Head rotation (°) | 2.65 | 44.65 | 71.84 |
| **Normalisation rotation (°)** | **0.11** | **0.56** | 2.03 |
| Face centre (mm) | 2.1 | 6.8 | 15.6 |
| Camera-frame gaze if the CNN were perfect (°) | 0.03 | 0.26 | 0.77 |

**Consequence:** the head pose is used for normalisation only. Its yaw and pitch must not be reported as head-orientation features.

**Face-centre position in `frames.csv`.** `face_center_x_mm`, `face_center_y_mm` and `face_center_z_mm` hold the PnP face centre in the camera frame (x right, y down, z forward), next to `face_distance_mm`; they are empty when there is no pose. The face centre is well determined (2.1 mm median, 6.8 mm p95 against the annotations, table above), unlike the head angles. It is used to reject fixations with head movement in the noise measurement ([WEBCAM_GAZE_NOISE.md](WEBCAM_GAZE_NOISE.md) §5) and as the eye position for the approximate accuracy there. It is not a behavioural feature.

## 4. Gaze CNN interface

- **Loading from the registry.** `GazeEstimator.from_registry()` loads only a version that is evaluated, with metrics, a checkpoint and a config. Today the registry has no active version and `v1` is a not-evaluated skeleton, so it refuses, as intended.
- **Preprocessing.** It is identical to the training loader: uint8 RGB → [0, 1] → ImageNet mean/std. A test checks the two are equal tensor for tensor.
- **Normalisation parameters.** They come from the registered version's `config.yaml` (`normalisation`) when present, otherwise from V1 in the decisions file. A crop of the wrong size is rejected. If V1 is revised before training, the webcam path follows automatically.
- **Output.** Gaze is pitch and yaw in the normalised frame. It is de-normalised with `g_cam = R_normᵀ · g_norm`. Features use camera-frame angles, because the normalised frame moves with the head.

## 5. Blinks and eyes closed

- **EAR.** Computed with the standard 6-point formula on the face-mesh eye contours (right eye 33/160/158/133/153/144, left eye 362/385/387/263/373/380). The mean of the two eyes is used.
- **Eyes closed.** A frame with EAR below 0.2 gets status `eyes_closed`, and gaze is not estimated: the CNN cannot see the eyes.
- **Blink.** A closed run of 50–500 ms. It is confirmed at the first open frame afterwards, which is the earliest a causal detector can know. A longer run is reported as `long_closure`: the per-frame flag is set on every frame of the run past 500 ms. A frame with no EAR ends any run.
- **Assumption.** The 0.2 threshold is a common default. It varies with the person, eye shape and camera angle. In live Session A it passed the cued-blink acceptance (recall 0.9), but the participant's median EAR was 0.245, close to the threshold, and 20 uncued closures over 500 ms could not be checked without footage. It stays at 0.2 until more sessions exist.

## 6. Features, sampling and quality

- **Sampling.** Webcam frames arrive irregularly. They are placed on a uniform grid at the configured rate (default 30 Hz) by their own timestamps; an empty slot is a missing sample. Nothing is interpolated. Then:
  - `causal_gaze_features` runs with column order `pitch_yaw` (known here, unlike Multi-TPC): speed, dispersion, I-VT fixations (30°/s, 100 ms) and shift events;
  - blink features run on the same grid.
  Tests check that features on a prefix of a recording equal the first rows of features on the whole recording.
- **Per-frame statuses** (first failure wins): `frame_unavailable`, `timestamp_not_increasing`, `frame_size_mismatch`, `detector_error`, `no_face`, `invalid_landmarks`, `pose_failed`, `implausible_distance` (face centre outside 200–1500 mm), `eyes_closed`, `ok`. A failing frame never stops the run, and Ctrl-C ends it cleanly with what was processed.
- **Quality report:**
  - **face-detected ratio:** frames with a face / frames analysed (the Phase 4 acceptance measure);
  - gaze-valid ratio;
  - counts per status;
  - effective frame rate;
  - gaps (frame intervals above 1.5 × the nominal interval), with the longest;
  - missing grid slots;
  - reprojection error and face distance;
  - flags, including crops partly outside the frame (coverage < 0.8, V7 semantics, report-only);
  - the tracking guard's counts (`tracking_guard`) and its measured disagreement (`guard_disagreement_rel`, §2.3);
  - blinks and blinks per minute;
  - `long_closures`: the number of distinct closures longer than 500 ms, one per continuous closed run however long it lasts (`blink.count_long_closures`, the same onset rule the session scorer uses), and `long_closure_slots`, the grid slots those closures cover. Before 2026-12-24 `long_closures` held the slot count (see PHASE_4_CHECKLIST.md §3e);
  - the camera model and the model source.

### 6.1 `--no-gaze` mode (explicit opt-in)

It is for checking face detection and blinks before a gaze model exists.
- **No gaze model.** The registry is not read, and no model is loaded or run. `--model-version` is refused with it.
- **What runs:** MediaPipe detection, the tracking guard, head pose and face distance, EAR, eyes-closed and blink detection, the grid and the quality report.
- **Status:** a frame that passes every check gets `landmarks_ok` instead of `ok`. All other statuses are unchanged.
- **Empty gaze fields:** every gaze column in `frames.csv` is empty, and `features.csv` holds blink features only, with no gaze features.
- **The report says so:**
  - `"mode": "no_gaze"` and `"gaze_model_used": false`;
  - `estimator` reads "none (--no-gaze): no gaze model was loaded; all gaze fields are empty";
  - `gaze_valid_ratio` is null;
  - `landmarks_ok_ratio` is added.
- **Crop coverage** is still computed with the approved V1 settings read from the decisions file. No crop is made or passed to any model.
- **Default behaviour without the flag:**
  - it is unchanged: an evaluated model is required, and the tool refuses with exit 3 otherwise;
  - the report has the same fields, plus `clock` below.

**Clock (both modes).** `quality.json` has a `clock` entry.
- For a live camera, `origin_monotonic_s` is the capture start on the machine's `time.monotonic()` clock. Frame timestamps are seconds from that start.
- This places the test session's cue log (`blink_validation cue`) on the frame time axis.
- For a video file it is null.

## 7. Webcam calibration assumptions and limitations

| Assumption | Default | Effect if wrong |
|---|---|---|
| Pinhole camera, square pixels, principal point at the image centre | `CameraModel.from_fov` | Small for typical webcams. |
| Horizontal field of view | **60°** (uncalibrated webcam) | Measured on synthetic geometry (true 60°, faces up to ±150 mm off-axis): **assuming 55° or 65° gives about 1° median normalisation error (max about 1.9°) and ±10% distance error; 50° or 70° gives about 2° (max about 3.9°) and +23% / −17%.** This error goes straight into camera-frame gaze, and the crop scale changes too. |
| No lens distortion | `dist_coeffs = 0` | Grows towards the image edges. A calibration provides distortion coefficients, but crops are still warped without undistortion, as in training (V1). |
| Frames are not mirrored | — | Mirrored frames are detected and rejected (`mirrored_input`). Turn off any selfie or mirror setting. |
| Resolution | any; the frame size must match the camera model | At 640×480 the normalisation error under 1 px landmark noise is about twice that at 1280×720 (synthetic: median 0.49° vs 0.24°). Use 1280×720 or higher. |
| Camera fixed relative to the screen during a session | — | Not used yet. Needed later for screen-coordinate gaze. |

**Recommendation:** calibrate each webcam once per resolution with a chessboard, following [WEBCAM_CALIBRATION.md](WEBCAM_CALIBRATION.md) (`camera_calibration calibrate`). Pass the result with `--calibration` before measuring webcam accuracy or the Phase 6 noise estimate.
- The pipeline refuses a calibration file that is for another image size, is malformed, or has quality verdict `fail`.
- The quality report records which calibration was used (file SHA-256, RMS, verdict).
- The assumed-FOV model is for development only.

**Other limitations:**
- MediaPipe landmarks differ from the dataset's annotation definition (§2.2). The offsets are measured on dataset images, which are mostly dark and all 1280×720 laptop-camera frames. The effect on gaze accuracy is not yet measured.
- The stale-tracking guard reduces, but does not eliminate, tracking errors (§2.3).
- Head yaw and pitch from 6 points are ambiguous (§3).
- Accuracy on webcam video is unknown until a model is trained and the noise measurement is done.
- Lighting, glasses and occlusion are not modelled.

## 8. Commands for later (not run)

```
# 1. (Done 2026-12-24.) Download the MediaPipe face landmarker model (Google, Apache-2.0); keep it outside git, then verify:
mkdir -p ~/mba-data/models
curl -fL -o ~/mba-data/models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
shasum -a 256 ~/mba-data/models/face_landmarker.task  # must be 64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff

# 2. (Done 2026-12-24.) Measure the mapping on MPIIFaceGaze images (IMAGE mode, read-only;
#    writes data/metadata/verification/mediapipe_mpii_mapping.json):
uv run python -m mba_ml.features.eye.face_landmarks --model ~/mba-data/models/face_landmarker.task
#    The real-model regression test:
MBA_REAL_DATA_TESTS=1 uv run pytest tests/test_webcam_features.py -k real_image_mode

# 3. Re-check PnP on the annotations (read-only; rewrites webcam_headpose_pnp.json):
uv run python -m mba_ml.features.eye.head_pose

# 4. (Done 2026-12-24: Session A, webcamA_20261224_02, passed.) Live test session without a gaze model
#    (--no-gaze), with consent and the owner's approval:
#    see WEBCAM_TEST_SESSION_PROTOCOL.md §5 (pipeline in one terminal, cue logger in another).

# 5. After a gaze model is trained, evaluated and registered (needs consent and the owner's approval):
#    the live Session B with fixation targets is in WEBCAM_TEST_SESSION_PROTOCOL.md §9 and
#    WEBCAM_GAZE_NOISE.md (gaze noise for Phase 6). For a recorded video instead:
#    (camera.json from WEBCAM_CALIBRATION.md, at the same resolution as the video; for a live
#    camera use --camera 0 --width 1280 --height 720 instead of --video)
uv run python -m mba_ml.inference.webcam_gaze --video <recording.mp4> \
  --landmarker ~/mba-data/models/face_landmarker.task --calibration <camera.json> \
  --output-dir ~/mba-data/processed/eye/webcam/<session>
```

Run from `ml/`, with `MBA_DATA_DIR` set.
