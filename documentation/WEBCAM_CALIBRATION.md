# Webcam Camera Calibration (Phase 4)

> **Status (2026-12-24): tooling implemented and tested on synthetic data only.** No camera has been calibrated, no calibration image has been taken, and the capture helper has never been run.

The webcam gaze pipeline needs the camera's intrinsics: focal length, principal point and lens distortion. Without them it assumes a 60° horizontal field of view. A 5° error in that guess gives about 1° of gaze error, and a 10° error about 2° ([WEBCAM_GAZE_PIPELINE.md](WEBCAM_GAZE_PIPELINE.md) §7). A one-off chessboard calibration per camera and resolution removes that error.

| Item | Where |
|---|---|
| Code | `ml/src/mba_ml/features/eye/camera_calibration.py` |
| Tests (synthetic corners and rendered boards, no camera) | `ml/tests/test_camera_calibration.py`; CLI integration in `ml/tests/test_webcam_gaze.py` |
| Pipeline use | `python -m mba_ml.inference.webcam_gaze --calibration camera.json` |

## 1. Consent and data handling

Calibration images should show only the chessboard. In practice a hand, a face or a room may be in the frame, and then the image is personal data.

- **Before taking any image:** everyone who may appear in the frame gives informed consent. This follows the project rule that consent comes before any capture (REQUIREMENTS SESS-2, NFR-8). Record who consented and when, in the calibration notes (§5).
- **Keep people out of the frame where possible.** Use a stand or clamp for the board, or hold it at the edges, and point the camera away from faces, screens and documents.
- **What is stored:**
  - **images:** still images only, never video, outside git: `~/mba-data/calibration/webcam/<camera_label>/images/`;
  - **calibration JSON:** the images' file names and SHA-256 hashes, never their pixels or local paths.
- **Deletion:** after a calibration with verdict `pass` or an accepted `warn`, the images can be deleted. The JSON is enough to use the calibration, and the hashes show which images were used. Delete them at once if anyone withdraws consent.
- **The capture helper** (§3, option B) refuses to start without `--consent-confirmed`. It saves a frame only when SPACE is pressed and the full board is visible.

## 2. The board

- **Pattern:** a printed chessboard of **10 × 7 squares**, which has **9 × 6 inner corners** (`--cols 9 --rows 6`). The commands count inner corners, not squares.
- **Generating it** (no camera involved):

  ```
  python -m mba_ml.features.eye.camera_calibration board --cols 9 --rows 6 --square-mm 20 \
      --output ~/mba-data/calibration/webcam/board_9x6_20mm.png
  ```

  It writes a PNG with its DPI (default 300) recorded, so 100% printing gives the stated size, and refuses to overwrite an existing file. It prints the exact square size at 100% (rounded to whole pixels), the print size with a one-square white margin, whether that fits A4 and US Letter in landscape, the file's SHA-256, and a self-check that the rendered board is detected. **20 mm squares** give 240 × 180 mm, which fits both pages. 25 mm squares give 300 × 225 mm, which does not fit A4 landscape. Any other generator, such as OpenCV's `pattern.png`, also works.
- **Printing:**
  - print at 100% scale, with no "fit to page";
  - **measure one square with a ruler** and use that value for `--square-mm`, for example `25.0`. A wrong square size does not change the intrinsics, only the board distances shown in the report. Measure it anyway.
- **Flatness:** glue the print to something rigid (foam board, clipboard, glass). A bent board is the most common cause of a bad calibration.
- **Finish:** matte paper with a white border at least one square wide. Avoid glare.

## 3. Collecting images

**Use the same camera and the same resolution as the recordings.** Webcams crop or scale the sensor differently in different modes, so intrinsics measured at 1920×1080 are wrong at 1280×720. The pipeline refuses a calibration whose image size differs from the frames. Use 1280×720 or higher ([WEBCAM_GAZE_PIPELINE.md](WEBCAM_GAZE_PIPELINE.md) §7). Turn off autofocus and digital zoom if the camera allows it, and turn off any mirror or selfie setting.

- **Option A: any stills tool.** It must save frames at exactly the recording resolution, with no mirroring and no beautify or HDR filter.
- **Option B: the capture helper** (OpenCV, the same capture path as the pipeline):

  ```
  python -m mba_ml.features.eye.camera_calibration capture --camera 0 --width 1280 --height 720 \
      --cols 9 --rows 6 --output-dir ~/mba-data/calibration/webcam/<camera_label>/images \
      --consent-confirmed
  ```

  The preview draws the detected corners. Press SPACE to save a still (only when the board is detected) and Q to quit. It stops with an error if the camera delivers a different resolution from the one requested.

**Which views to take:** 20–30 sharp images.
- **Covering the image:** the board's corners should reach every part of the image, including all four corners and the edges. That is where distortion is largest. The coverage check splits the image into 3 × 3 cells and wants corners in all nine.
- **Tilted:** tilt the board up to about 30–45° left, right, up and down. Fronto-parallel views alone cannot separate focal length from distance; the tilt check fails below 10° and warns below 20°.
- **At several distances:** roughly 30–80 cm, including the distance a user's face will be at.
- **Sharp and well lit:** no motion blur. Hold still or use a stand.
- **Whole board visible:** in every image. Partly visible boards are skipped.

## 4. Running the calibration

```
python -m mba_ml.features.eye.camera_calibration calibrate \
    --images ~/mba-data/calibration/webcam/<camera_label>/images \
    --cols 9 --rows 6 --square-mm 25.0 --label <camera_label> \
    --output ~/mba-data/calibration/webcam/<camera_label>/camera_1280x720.json
```

**What it does:**
1. **Reads the folder.** It reads every image in it and never modifies them.
2. **Skips unusable images.** An image is skipped if it is unreadable, has a different size from the first one, or does not show the whole board. Skipped images are listed in the JSON with the reason.
3. **Finds the corners.** It uses `cv2.findChessboardCornersSB`, falling back to `findChessboardCorners` plus `cornerSubPix`.
4. **Calibrates.** It runs `cv2.calibrateCameraExtended` with the distortion model (k1, k2, p1, p2, k3). k3 is fixed at 0 by default; `--free-k3` frees it, for wide-angle lenses only.
5. **Writes the JSON.** It also prints the verdict.

**Exit codes:**
- 0: verdict `pass` or `warn`.
- 1: verdict `fail` (the JSON is still written, for diagnosis).
- 2: error, such as no images or fewer than 4 usable views.

**Quality checks** (`QualityThresholds`). These limits are common calibration practice, not values measured in this project:

| Check | Fail | Warn | Typical cause when it trips |
|---|---|---|---|
| Usable views | < 10 | < 15 | Too few images, or the board not fully visible |
| RMS reprojection error | > 1.0 px | > 0.5 px | Bent board, blur, wrong `--cols` / `--rows` |
| Worst single view | — | > 1.0 px, or > 2 × median **and** > 0.3 px (listed as outlier views) | One blurred or misdetected image: delete it and rerun |
| Image coverage (3 × 3 cells with corners) | < 6/9 | < 9/9 | The board never reached the image corners or edges |
| Largest board tilt | < 10° | < 20° | Board always facing the camera |
| Tilt variety (horizontal and vertical ranges) | — | < 15° | Board tilted only one way |
| Principal-point offset from the centre | > 25% | > 10% of the image size | Poorly constrained solution |
| Aspect ratio \|fx/fy − 1\| | > 10% | > 3% | Poorly constrained solution, or anamorphic scaling |
| Horizontal FOV | outside 30–120° | — | Wrong board size, or a non-webcam lens |
| Focal-length uncertainty std(f)/f | > 3% | > 1% | Too few or too similar views |
| Principal-point uncertainty std(c)/size | > 5% | > 2% | Too few or too similar views |

**Holdout validation (advisory, `holdout_validation` in the JSON).** The RMS above is measured on the same views the solver fitted, so it can look good for an over-fitted solution. With at least 10 usable views, every fifth view (indices 4, 9, …) is held out. The camera is recalibrated on the rest, and each held-out board is posed with `solvePnP` and its reprojection error measured. It reports `warn` if:
- the held-out median RMS exceeds max(2 × the full-calibration RMS, 0.5 px);
- or fx, fy, cx or cy moves by more than 2% (of the value, or of the image size for cx and cy);
- or a held-out board cannot be posed.

With fewer than 10 views it reports `not_assessable`. These limits are this project's heuristic, so the check never changes the main verdict. A `warn` means: inspect the listed views, retake images and recalibrate. Record any accepted holdout warning in the notes.

**Verdicts:**
- `pass`: use the calibration.
- `warn`: usable. Read the `problems` list, and preferably fix the cause and recalibrate. Record any accepted warning in the notes.
- `fail`: the pipeline refuses it.

### 4.1 Session checklist

Before capture:
- [ ] The project owner has approved camera use for this session (separately from any other approval).
- [ ] Everyone who may appear in the frame has consented (§1); recorded in the notes.
- [ ] Board printed at 100%, one square measured with a ruler, board glued flat.
- [ ] Camera at the recording resolution (1280×720); mirror, beautify, HDR and digital zoom off.

After capture:
- [ ] 20–30 views covering the corners and edges, tilted both ways, at 30–80 cm.
- [ ] `calibrate` run with the measured `--square-mm`; verdict `pass`, or `warn` with each problem accepted in the notes.
- [ ] `holdout_validation` read; any `warn` investigated.
- [ ] Notes file written (§5); images deleted, or the reason for keeping them recorded.
- [ ] The calibration is used with `--calibration` in the Task 3 test session.

## 5. The calibration file (schema `mba-camera-calibration/1`)

| Field | Content |
|---|---|
| `schema`, `created_utc`, `camera_label`, `opencv_version`, `method` | Identification |
| `image_size` | `[width, height]` the calibration is valid for |
| `camera_matrix`, `dist_coeffs`, `distortion_model` | The intrinsics, in OpenCV convention |
| `rms_px`, `intrinsics` (fx, fy, cx, cy and their standard deviations) | Fit quality |
| `derived` | Horizontal and vertical FOV, the largest distortion shift at the image border (px), coverage, largest tilt |
| `board` | `cols`, `rows`, `square_mm` |
| `views_used`, `views_rejected`, `per_view` | Per image: file name, SHA-256, RMS error (OpenCV's and recomputed), tilt, board distance, outlier flag |
| `quality` | `verdict`, every check with its value, status and limits, `problems`, `outlier_views`, `thresholds` |
| `holdout_validation` | Advisory: verdict (`pass`, `warn` or `not_assessable`), problems, held-out and calibration view counts, held-out RMS (median, max), intrinsics change |

Keep a short notes file beside it (`notes.md`) recording:
- the camera model and serial or label;
- the computer, and the resolution and any camera settings;
- who took the images and whose consent was recorded;
- any accepted `warn`;
- whether the images were deleted.

## 6. Use in the webcam pipeline

```
python -m mba_ml.inference.webcam_gaze --camera 0 --width 1280 --height 720 \
    --calibration ~/mba-data/calibration/webcam/<camera_label>/camera_1280x720.json \
    --landmarker ~/mba-data/models/face_landmarker.task --output-dir <dir>
```

**What `load_calibration` checks:** it refuses the file (exit 2, nothing written) if:
- the schema is wrong;
- any intrinsic is non-finite or malformed;
- the camera matrix is implausible;
- the image size differs from the delivered frames;
- the verdict is `fail`.

**Requested resolution:** `--width` and `--height` request that resolution from a live camera. If the camera ignores the request, the size check catches the mismatch.

**What the quality report records:** the calibration file's name, SHA-256, label, date, RMS, verdict and number of views (`calibration`), and `camera.source = "calibrated"`. Without `--calibration` it records `calibration: null` and the assumed-FOV model, which is for development only.

**How the intrinsics are used:**
- **PnP:** head-pose estimation uses the full camera matrix and the distortion coefficients.
- **Crops:** they are still warped from the distorted image without undistortion, as in training (V1). Distortion therefore still affects crops near the image edges. The calibration's `derived.max_distortion_px` shows how large that effect can be for the camera.

## 7. Limitations

- **Tested on synthetic data only.** That means projected corners with noise and known distortion, plus anti-aliased renderings of a board (without distortion). No real camera has been calibrated with this code.
- **Thresholds are conventions, not measurements.** The quality limits are common practice. How calibration quality translates into gaze accuracy for this pipeline has not been measured.
- **One calibration per camera, resolution and capture mode.** Changing any of them, or changing zoom or focus, needs a new calibration. Autofocus webcams may change the focal length slightly between sessions.
- **The capture helper is untested.** It needs a camera and a person, and only its consent refusal is tested.
- **The holdout check is a heuristic.** Its limits are not established practice, which is why it is advisory only.
- **Board quality.** The calibration cannot detect a wrong `--square-mm` (only distances scale), and it detects a bent board only indirectly, through a high RMS.
