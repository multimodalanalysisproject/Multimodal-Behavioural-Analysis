# MPIIFaceGaze Preprocessing: Review Decisions V1–V9

> **Status: RECORDED 2026-12-21 by the project owner.**
> - **2026-12-24: V1 approved** by the project owner with unchanged settings: 960 px focal length, 600 mm distance, 224×224 crop, no lens undistortion. Three known deviations and the uncertainties are recorded (§2 V1, record `data/metadata/verification/mpiifacegaze_v1_signoff.json`). The V1 and decisions hashes were re-pinned. (Provisionally approved since 2026-12-21.)
> - **2026-12-24: V2 confirmed.** The project owner reviewed the original and normalised review sheets of all 15 participants (30 sheets) and recorded the visual review as passed (§2 V2, record `data/metadata/verification/mpiifacegaze_v2_review.json`); 7 dark tiles could not be judged and are recorded as not assessed. The decisions file was re-pinned. At the time of this review V1 was still provisional: the sheets were reviewed against the provisional V1 entry (hash `f4f9924d…`, kept unchanged in the V2 record). V1 was approved later the same day (bullet above), with the same settings.
> - V3–V8 and V6b are approved as listed in §1. **V6 was revised on 2026-12-21** after the head-pose investigation: the 8 images are now excluded, not retained.
> - **2026-12-23:** both V6b images (p13 day10/0125, V2 sheet tile #17; p12 day05/0356) were investigated with the same criteria. Each is a genuine landmark defect that also corrupts the dataset's head pose, and neither crop is affected. **The owner decided to keep both retained and flagged under V6b: p13 day10/0125 first, then p12 day05/0356 on the same basis.** No exclusion, decisions file or pinned hash changed (§2 V6b).
> - **2026-12-23: V9 approved** for open issue O1 (gaze targets outside the calibrated screen). It excludes 1,007 more images from primary training and evaluation: all 985 images of the 18 affected p07 days, the first 5 images of p02 day21, and the 17-image session-start segment of p10 day05. The exclusion list grows from 18 to **1,025** IDs, leaving **36,642** images for use. No label is rescaled or rewritten. The 1920 × 1080 correction for p07 is a **sensitivity-analysis hypothesis only**, never primary ground truth. The decisions and exclusion files were re-pinned; V1, the split and `labels.csv` are unchanged (§2 V9).
>
> What this does and does not change:
> - Raw data and `data/splits/eye/mpiifacegaze_lopo.json` are unchanged.
> - `labels.csv` was regenerated once, with approval, to add the V8 flags (§2 V8). Every label value is unchanged; the previous file is archived with its SHA-256.
> - Exclusions are recorded, but only take effect when data is loaded.
> - Coverage is report-only.
> - **The full crop dataset has not been generated.** Since 2026-12-24 the gate passes (V1 approved, V2 confirmed); generation and training each still need an explicit run.

Machine-readable copies, pinned by SHA-256 in `ml/tests/test_mpiifacegaze_decisions.py`:
- decisions: `data/metadata/mpiifacegaze_decisions.json`
- exclusion list: `data/metadata/mpiifacegaze_exclusions.json`
- V8 report: `data/metadata/verification/mpiifacegaze_landmark_order.json`

This document records image IDs only. Images and other licensed content stay in the review package at `~/mba-data/interim/eye/mpiifacegaze/visual_check/review_package/` (see `REVIEW.md` there, including its §7 correction), which is never committed.

Related documents:
- [PREPROCESSING_STRATEGY.md §1](PREPROCESSING_STRATEGY.md#1-mpiifacegaze)
- implementation: `ml/src/mba_ml/features/eye/mpiifacegaze_prep.py` (validation, V8) and `ml/src/mba_ml/features/eye/mpiifacegaze_crops.py` (exclusions, coverage, gated crop writer)

## 1. Summary

| # | Decision | Recorded outcome | Status |
|---|---|---|---|
| V1 | Normalisation settings | 960 px focal length, 600 mm distance, 224 px crop, no undistortion | **Approved** (2026-12-24; 3 deviations recorded) |
| V2 | Gaze arrows match visible eye direction (sign convention, §1.2) | Visual review passed (all 15 participants, 30 sheets) | **Confirmed** (2026-12-24) |
| V3 | p01 day14: 7 images at 320×240 | Exclude | Approved |
| V4 | p13 day03/0070: boundary landmark | Retain, flagged | Approved |
| V5 | 3 severe landmark-order defects | Exclude | Approved |
| V6 | 8 images with swapped mouth corners | Exclude from primary training and evaluation; annotations preserved (revised from "retain, flagged") | Approved |
| V6b | 2 images with coincident mouth corners | Retain, flagged (both reconfirmed as KEEP on 2026-12-23 after the head-pose investigation) | Approved |
| V7 | Crop coverage | 0.8, report-only. **Exactly 0.8 passes; only values below 0.8 fail.** | Approved; not enforced |
| V8 | Landmark-order rule in the integrity checks | Three severity classes; precedence severe > minor > moderate; "minor" means the mouth corners are **≤ 3 px** apart in x | Approved; implemented |
| V9 | O1: gaze targets outside the calibrated screen | Exclude 1,007 images: p07's 18 affected days (985), p02 day21 start (5), p10 day05 start (17). Labels not rescaled; the 1920 × 1080 correction is a sensitivity hypothesis only | Approved (2026-12-23) |

V3, V5 and V6 exclude 18 of the 37,667 annotated images, and V9 excludes 1,007 more: 1,025 in all, leaving 36,642 for use.

## 2. Decisions

### V1: normalisation settings (approved 2026-12-24)

- **Approved:** focal length 960 px, distance 600 mm, crop 224×224, no lens undistortion. Approved by the project owner on 2026-12-24, after the V1 sign-off report; provisionally approved since 2026-12-21 with the same values. They apply to training crops, evaluation and webcam inference. Record: `data/metadata/verification/mpiifacegaze_v1_signoff.json`.
- **Sources:**
  - ETH-XGaze `demo.py` (authors' code): `focal_norm = 960`, `distance_norm = 600`, `roiSize = (224, 224)`, no `cv2.undistort`.
  - ETH-XGaze `normalization_example.py`: face setting 960 px, 300 mm, 448×448; undistortion disabled (`is_distor = False`).
  - The MPIIFaceGaze paper (Zhang et al., CVPRW 2017, §3.2 and §4.2) defines the normalised camera only symbolically and uses 448×448 input; the dataset page gives 448×448 and no values.
  - GazeHub's rectification tool defaults to 960 px and 600 mm.
- **Same field of view as the official release:** the crop covers 224 × 600 / 960 = **140 mm** of face, the same as the authors' 448 px setting (448 × 300 / 960 = 140 mm), at half the resolution. Only the virtual camera distance differs (600 vs 300 mm), which slightly changes perspective.
- **Evidence:**
  - Over all 37,667 images, the median absolute eye-line tilt in the crop is 0.12–0.36° per participant.
  - The landmark centroid is 0.6–1.4 px from the crop centre.
  - The outer eye-corner distance is 131.9–147.3 px.
  - All 300 crops on the sheets are upright, centred and at a consistent scale.
- **Undistortion:** the calibrated distortion moves the annotated landmarks by 0.21 px (median), 1.71 px (95th percentile), 3.12 px (99th) and at most 8.2 px, measured on the 1280×720 source images.
  - It is not known whether the dataset's landmarks and head poses were computed on distorted or undistorted images.
  - Skipping undistortion keeps the images in the same pixel space as the annotations, which is what the authors' code does.
- **Known deviations (recorded with the approval):**
  1. 224 px instead of the paper's 448 px, covering the same 140 mm of face.
  2. Settings taken from the authors' code, not stated in the paper.
  3. The unknown pixel space of the annotations.
- **Uncertainties:**
  - Focal length: None worth noting. 960 is the authors' value in every face-normalisation code path found.
  - Distance: The paper gives no value for the distance. 600 mm with 224 px comes from the authors' later ETH-XGaze code, not from the MPIIFaceGaze paper itself.
  - Crop size: The original paper and the official normalised release use 448x448. At 224 px each eye is about half as many pixels wide. That may cost some accuracy, but it has not been measured. 448 px would take about 4x the compute and storage (about 22 GB instead of 5.5 GB).
  - Undistortion: Neither the paper nor the dataset page says whether the landmarks and head poses were computed on distorted or undistorted images. The paper's warp uses only the camera matrix. Camera calibrations (Camera.mat, including distortion coefficients) are provided, so the choice is deliberate, not forced. The effect was measured on the source images, not on the crops.
- **Face centre (not part of V1):** the dataset's `fc`, the average 3D location of the six-landmark face model, as in the paper (§4.2) and on the dataset page.
- **Before the sign-off** (2026-12-21 to 2026-12-24) the settings were provisional and used for review sheets, tests and planning only; the code gate refused crops and training (§3 item 5).
- **If V1 is ever revised,** all crops must be regenerated and V2 reviewed again on new sheets.
- **Effect on labels:** none. The gaze labels depend only on the normalisation rotation (head pose and face centre), not on V1.
- **Gate:** open since 2026-12-24 (V1 approved, V2 confirmed). Generating the full crop set (36,642 crops, about 5.5 GB) and training are separate, explicit runs.

### V2: gaze-arrow direction (confirmed 2026-12-24)

- **What had been checked before the review:** wherever a sideways look is clearly visible (p02 #2, #7, #13; p03 #11, #13, #19; p14 #3, #4, #9, #12, #13), the arrow points the same way. On every sheet, the arrow on the original image and on the normalised crop point the same way. This numeric agreement only shows that the code is self-consistent.
- **Human review:** on 2026-12-24 the project owner reviewed the original and normalised sheets of all 15 participants (p00–p14, 30 sheets, 20 tiles each) against the four checks on the review page: arrow direction, eye correspondence, face alignment and crop orientation. They recorded: "V2 visual inspection is complete. I reviewed the images and they look good."
- **Record:** `data/metadata/verification/mpiifacegaze_v2_review.json`. It holds the SHA-256 of all 30 sheets, re-verified against the review page on the same day, plus the page and index hashes and the normalisation settings the sheets were made with.
- **Scope:** V2 confirms the gaze-arrow convention for the V1 settings as recorded (960 px, 600 mm, 224 px, no undistortion). **It does not sign off V1.** If V1 is revised, V2 must be reviewed again on new sheets; a test ties the record to the V1 hash.
- **Dark tiles (limit of the evidence):** 15 tiles flagged as dark were re-examined as shown on the sheets before recording. **7 cannot be judged** (p06 #4, #17, #18; p07 #12; p10 #19; p11 #2; p13 #9) and are recorded as not assessed, not as passed. **4 can be judged for the vertical direction only** (p06 #14; p11 #18; p13 #10, #11: lowered lids match a downward arrow). **4 are fully judgeable** (p07 #2, p11 #1, p11 #19, p13 #1). No tile contradicts its arrow. Each participant keeps at least 17 assessable tiles. Details are in the record (`dark_tile_reconciliation`).
- **Note:** p07 tiles #2, #3, #4, #13 and #15 show images that V9 excluded on 2026-12-23, after the sheets were made. The page's statement that no excluded image is in the sample predates V9.

### V3: exclude the 7 p01 day14 images at 320×240

- **Images:** p01 day14/0086, 0087, 0088, 0091, 0100, 0108, 0124. The other 23 day14 images are 1280×720 and are not affected.
- **Evidence:**
  - The head pose was fitted with the 1280×720 intrinsics to landmarks measured in 320×240 pixels.
  - So the face centre is placed 1.70–1.80 m from the camera, against a p01 median of 0.49 m.
  - Moving the face centre to the typical distance changes the label by 4–16°.
  - The crops are 4× lower in resolution.

### V4: retain p13 day03/0070, flagged

- **Evidence:**
  - The mouth-corner landmarks are on the last image row (y = 719 and 720).
  - The projected face centre agrees with the landmark centroid to within about 4 px, so the head pose is consistent with the annotation.
  - Both eyes are fully visible, and about 10% of the crop at the bottom is black.
- **Effect:** the row stays in `labels.csv` with its existing flag `landmark_outside_image`.

### V5: exclude the 3 severe landmark-order defects

| Image | Defect | Crop |
|---|---|---|
| p10 day08/0058 | Eye-corner order broken; a mouth corner at eye height | Rotated about 79° |
| p07 day18/0124 | A mouth corner at eye height | Tilted about 23° |
| p08 day21/0081 | All 4 eye corners on one eye (36 px apart instead of about 140) | Shifted and enlarged |

The head pose was fitted to these landmarks, so the normalised gaze label is unreliable as well as the crop.

### V6: exclude the 8 swapped-mouth-corner images (revised 2026-12-21)

- **Decision (project owner, 2026-12-21):** exclude all 8 from primary training and evaluation through the documented exclusion list (`decision: "V6"`).
- **Annotations are preserved.** The head poses are not replaced with estimated values; the rows stay in `labels.csv` with their `landmark_order_moderate` flag.
- **Previously:** retain, flagged, pending investigation. The investigation below led to the change.

- **Images:** p08 day07/0115, day10/0288, day19/0034, day22/0319, day23/0053, day26/0023, day39/0217, day46/0056.
- **Defect:** the two mouth corners are in the opposite left/right order to the eye corners. The crops tilt by up to 7°: 4.6°, 7.0°, 4.1°, 4.0°, 5.5°, 1.4°, 3.5° and 4.1° respectively.
- **Investigation needed:**
  1. Whether the swap changes the fitted head pose, measured by refitting with the corners swapped back.
  2. How much the normalised label changes as a result.
  3. Whether all 8 come from one recording condition. All are p08, across 8 different days.

#### V6 investigation result (2026-12-21, read-only)

Details: `data/metadata/verification/mpiifacegaze_v6_headpose.json` (IDs and numbers only).

- **Method:** estimated the dataset's 6-point face model from clean annotated poses (centre 22.86 mm from the head origin; the dataset gives 22.865 mm). Refitted each pose with `cv2.solvePnP`, starting both from the annotated pose and from EPnP.
- **Noise floor on clean images:** rotation median 1.8°, p95 6.4°. Absolute numbers below are approximate.
- **The dataset's head pose was fitted to the swapped landmarks.** For 7 of 8 images the annotated pose turns the face 51–58° from the camera (p08 clean: median 17°, p99 39°). It reprojects with an RMS error of 41–66 px (p08 clean: median 2.2 px).
- **With the mouth corners swapped back, the fit is plausible:** RMS 1.3–7.3 px, face 14–30° from the camera. The head rotation changes by 38–72°; the two solver starts differ on some images, which shows a pose ambiguity.
- **Label impact is small:**
  - the camera-space gaze direction changes by ≤ 2.4°;
  - the normalised pitch/yaw label changes by 0.9–4.1°;
  - the normalised head pose, and therefore the crop orientation, is wrong by tens of degrees.
- **Exception, day26/0023:** no landmark ordering fits well (RMS 23–30 px), and swapping changes the pose by only about 5° and the label by 0.2°. Its landmarks are unreliable in general, not just swapped.
- **Outcome:** the owner chose to exclude them (see the decision above). No head pose was corrected.

### V6b: retain the 2 coincident-mouth-corner images, flagged

- **Images:** p12 day05/0356 and p13 day10/0125. In each, the two mouth corners are less than 3 px apart.
- **Effect:** crop tilt ≤ 1.4°. p13 day10/0125 appears on the p13 sheet (#17) and looks normal.
- **Recorded:** retain, flagged. These were added to the original V1–V8 list on 2026-12-21.

#### V6b investigation (2026-12-23, read-only)

Both V6b images were checked against the same criteria with one script (`scripts/v6b_check.py` in the review package). Results are recorded with IDs and numbers only:
- `data/metadata/verification/mpiifacegaze_v6b_p13_day10_0125.json`
- `data/metadata/verification/mpiifacegaze_v6b_p12_day05_0356.json`

Images and landmark coordinates are in the review package under `p13_day10_0125/` and `p12_day05_0356/`. For each image, the SHA-256 of the JPEG and of the participant's annotation file was checked before and after the runs, and all were unchanged.

**Criteria:**
1. Re-read the annotation row, re-apply the V8 rule, and check that the landmarks are inside the image.
2. View the image with the landmarks overlaid.
3. Rebuild the 224×224 crop with the provisional V1 settings and rank its eye-line tilt within the participant.
4. Check whether a 6-point PnP on the annotated landmarks reproduces the dataset's head pose.
5. Rank the annotated pose's face-to-camera angle and reprojection RMS within the participant, using the V6 face model.
6. Refit the pose three ways, each started from both the annotated pose and EPnP/SQPnP: eye corners plus point 5, eye corners plus point 6, and eye corners only.
   - A refit counts as plausible if its face-to-camera angle is within the participant's 99th percentile.
   - Refits on the eye corners only are ill-conditioned (the four points are nearly collinear) and are not used as evidence.

| | p13 day10/0125 (sheet tile #17) | p12 day05/0356 (not on the p12 sheet) |
|---|---|---|
| V8 rule | *minor* (mouth dx 0 px, dy 11 px); all points inside 1280×720 | *minor* (mouth dx −2 px, dy 21 px); all points inside 1280×720 |
| Mouth width / eye span | 0.065, lowest of 1,498 (median 0.55) | 0.12, lowest of 1,601 (median 0.59) |
| Visual | Points 1–4 correct. Points 5 and 6 are both on the image-left mouth corner. Mouth fully visible; nothing explains the placement. | Points 1–4 correct. Point 6 is on the image-left mouth corner; point 5 is about 21 px above it, on the upper lip. The hand covers the image-right side of the mouth. |
| Crop eye tilt | 0.05° (p13 99th percentile 1.8°); upright and centred | −1.43° (p12 99th percentile 2.47°); upright and centred |
| Dataset pose reproduced by 6-point PnP | 0.003° | 0.010° |
| Annotated pose: face to camera | 50.2°, the most turned in p13 (median 18.0°, 99th percentile 30.6°) | 53.0°, the most turned in p12 (median 20.6°, 99th percentile 32.9°) |
| Annotated pose: reprojection RMS | 24.6 px, worst in p13 (median 2.6 px) | 28.6 px, worst in p12 (median 2.1 px) |
| Refit, eye corners + point 5 (plausible) | RMS 4.8 px; face 15–25° from camera; rotation change 45–62°; label change 1.5–2.0° | RMS 7.3 px; face 21° from camera; rotation change 38°; label change 1.8° |
| Refit, eye corners + point 6 (implausible pose) | Face 63° from camera; label change 5.9° | Face 66° from camera; label change 5.5° |
| Normalisation rotation change | 0.9–3.1° | 2.1–5.9° |

**Findings, both images:**
- **The flag is genuine, not a false positive.** In each image both mouth landmarks are on or near one mouth corner, and the other corner is not annotated.
- **The V8 rule fired correctly**, and *minor* is its defined class for this geometry.
- **The crop is fine.** The normalisation rotation changes by only a few degrees, so both crops are upright and centred.
- **The head pose is not fine.** This is the same failure class as V6:
  - The dataset's pose was fitted to the defective points.
  - It is the most turned and the worst-reprojecting pose of the participant.
  - The normalised head pose stored with the crop is wrong by tens of degrees.
- **Gaze-label impact:** 1.5–2.0° under the plausible refit (V6: 0.9–4.1°). With only one mouth corner annotated, the refit is weakly constrained. The other single-point refit gives 5.5–5.9°, but with a face turned more than 60° from the camera, which is implausible.

**Differences:**
- In p12 the missing corner is hidden by the hand, which plausibly explains the error. In p13 the mouth is fully visible.
- p12 day05/0356 is not on the p12 sheet, so it has no bearing on V2.

**Corrections:**
- The original V6b evidence ("crop tilt ≤ 1.4°, looks normal") holds for the crops, but the head pose was not checked at the time.
- The first p13 version of this note (also 2026-12-23) reported only the point-5 refit. The point-6 refit was added when the same criteria were applied to p12.

**Decisions (project owner, 2026-12-23):**
- **p13 day10/0125: KEEP**, retained under V6b. The `landmark_order_minor` flag is preserved, and the image is **not** added to the exclusion list.
- **p12 day05/0356: KEEP**, retained under V6b on the same basis as p13 day10/0125. The `landmark_order_minor` flag is preserved, and the image is **not** added to the exclusion list. This was recorded as a separate decision after the p12 verification.
- **The verification records are preserved unchanged.** The `decision` and `open` fields of `mpiifacegaze_v6b_p12_day05_0356.json` were written before the p12 KEEP decision; this section is the record of that decision.
- Both decisions match the recorded V6b outcome. `mpiifacegaze_decisions.json`, `mpiifacegaze_exclusions.json` and every pinned hash are therefore unchanged. The exclusion list still holds 18 IDs: V3 7, V5 3, V6 8.
- **V2 remains pending.** The arrow on p13 tile #17 is off by about 2°, which does not change its visible direction. Nothing here confirms V2.
- **Training note:** both images are flagged, so evaluation can report them separately (T4). Any later use of the normalised head pose as an input or target should account for these two poses.

### V7: crop-coverage threshold of 0.8, report-only

- **Definition (v2):**
  - The dataset blacks out everything outside a rectangle around the face, with pixel value 0.
  - The usable area is the bounding rectangle of rows and columns in which more than 1% of pixels are non-zero.
  - Coverage is the share of the 224×224 crop that maps into that rectangle.
- **Effect of a 0.8 threshold:** 26 of 37,667 images fall below it (minimum 0.725). Their p01 and p13 cases don't overlap with V3 or V5.

  | Participant | Images |
  |---|---|
  | p00 | 3 |
  | p02 | 2 |
  | p03 | 6 |
  | p06 | 1 |
  | p08 | 13 |
  | p13 | 1 |

- **Correction:** the earlier figure of 36 images used a brightness cut-off that counted dark faces as background. It is superseded (see `REVIEW.md` §7).
- **Recorded:** report-only. Coverage is computed and reported per crop, and no image is dropped. Exactly 0.8 passes; only values below 0.8 fail.

### V8: landmark-order rule in the integrity checks

- **Rule (approved):**
  1. The four eye corners must be strictly ordered in x (left to right, or right to left).
  2. Both mouth corners must lie below all four eye corners.
  3. The mouth corners must be ordered in x the same way as the eye corners.
- **Severities (approved):**
  - *severe:* rule 1 or 2 fails;
  - *moderate:* only rule 3 fails;
  - *minor:* the mouth corners are at most 3 px apart in x (≤ 3 px). This takes precedence over *moderate*: with coincident corners the x order is noise, and p12 day05/0356 would otherwise be classed as moderate.
- **On the current data:** this flags exactly the 13 images in V5, V6 and V6b. V5 and V6 images are flagged and also excluded; V6b images are flagged and kept.
- **Implemented** as `landmark_order_severity` in `validate_participant`. A read-only run over the annotations reproduces exactly the 13 IDs above (`mpiifacegaze_landmark_order.json`).
- **Rerun 2026-12-21 (approved):** preprocessing was rerun with the V8 checks, labels only (no review sheets, no crops). Record: `data/metadata/verification/mpiifacegaze_labels_v8_rerun.json`.
  - The previous `labels.csv` (SHA-256 `efafc01de100ec1c4e6726d6090c39f5fc41e1642bdaf174632f79c160c1eebc`) is archived read-only, with the old preprocessing metadata and split file, in `~/mba-data/interim/eye/mpiifacegaze/archive/pre_v8_rerun_2026-12-21/`. The new file's SHA-256 is `e8220e8c9e15782aa9e5139da712f5e261029d4f358b2289d24219bad780473e`.
  - All 37,667 rows are kept. Every column except `integrity_flags` is byte-identical, so no gaze label changed.
  - Exactly 13 rows gained a flag, and they are the 13 reviewed images with the reviewed severity. All earlier flags are kept; flagged rows went from 8 to 21.
  - The split file was not rewritten. Preprocessing now refuses to overwrite an existing split that differs (`write_split_once`). Its SHA-256 is unchanged.
  - No raw file was modified.
  - Participants passing integrity went from 13 to 9, because images with landmark-order flags now count as failures (p07, p08, p10, p12 join p01 and p13).

### Open issue O1: gaze targets outside the calibrated screen (2026-12-23, read-only; decided as V9 below)

Found while investigating the two largest normalised-yaw values: p02 day21/0024 (44.9°) and p10 day05/0011 (43.4°). Details: `data/metadata/verification/mpiifacegaze_offscreen_targets.json` (IDs and numbers only). Images and scripts are in the review package under `yaw_outliers/` and `scripts/`. The raw files and `labels.csv` were only read, and their checksums were unchanged.

- **Cause of both outliers.** The annotated on-screen gaze point lies far outside the screen size in `screenSize.mat`:
  - p02: x = 2809 px on a 1280-px-wide screen;
  - p10: x = 3035 px on a 1440-px-wide screen.

  `gt` is computed consistently from these points (error ≤ 1e-6 mm). So the 3D target is about 460–490 mm to the side, while the monitor spans only ±145 mm.
- **Not a normalisation or landmark problem.** The camera-frame yaw is just as large (45.3°, 39.6°). Both images have normal landmarks, no V8 flag, a low reprojection error (0.97 px, 1.75 px) and a typical face-to-camera angle.
- **Visual check (supporting only).** The eyes look toward image-left, which matches the label's sign. But the heads are near-frontal, and the eyes don't look rotated by 40–45°.
- **Not caught by the integrity checks.** They test `gt` against the screen point, not whether the point is on the screen.
- **Extent over all 37,667 images:** 243 off-screen points, none of them already excluded.

| Participant | Off-screen | Pattern |
|---|---|---|
| p02 | 5 | The first 5 images of day21. Every later day21 image is on-screen. |
| p10 | 10 | 10 of the first 17 images of day05. Every later day05 image is on-screen. |
| p07 | 228 | Spread over 18 of 56 days, which hold 985 images. |
| all others | 0 | Maxima stop at the last pixel of the screen. |

- **p07 likely has a resolution mismatch (supported, not confirmed).** On the affected days the points reach 1906 × 1079, which fits a 1920 × 1080 display recorded as 1440 × 900.
  - On the 14 days with more than 20% off-screen points, the whole distribution is stretched, not just the tail. The x quartiles are 509 / 944 / 1399 against 324 / 668 / 1043 on clean days; 1920 ÷ 1440 is 1.33. The y quartiles are 260 / 500 / 762 against 218 / 438 / 667; 1080 ÷ 900 is 1.2.
  - If so, the **on-screen** points on those days are also mis-scaled, and they can't be identified one by one.
  - If 1920 × 1080 were the true scale, the label would change by a median of 4.8° (95th percentile 8.7°, maximum 10.0°) over the 985 images on affected days. This is a sensitivity estimate only; no label was corrected.
- **Why it matters:**
  - p07 is a test participant in one LOPO fold and a training participant in the other folds.
  - Up to about 35% of p07's labels may be off by several degrees, which is about the size of a typical gaze-estimation error.
  - The p02 and p10 starts of session have an unknown scale.
- **Options for the owner. None has been applied:**
  - (a) retain and flag the 243 off-screen images, and report them separately in evaluation;
  - (b) exclude the 243;
  - (c) exclude whole affected segments: the p02 and p10 session starts, plus the p07 days;
  - (d) add an on-screen rule to the integrity checks.

  (b) and (c) change the exclusion list and its pinned hash. (a) and (d) change `labels.csv` flags through an approved rerun.

  The owner chose (c); see V9. The investigation record `mpiifacegaze_offscreen_targets.json` is kept unchanged as the evidence of 2026-12-23, so its `status` field still reads "open".

### V9: exclude the off-screen gaze-target segments (O1) (approved 2026-12-23)

**Decision (project owner, 2026-12-23):** exclude 1,007 images from primary training and evaluation, in addition to the 18 from V3, V5 and V6.

| Participant | Excluded | Scope | Why the whole segment |
|---|---|---|---|
| p07 | 985 | Every image of the 18 days with gaze points beyond the calibrated 1440 × 900 screen: day02 (24), day04 (82), day06 (57), day07 (24), day11 (36), day12 (98), day13 (13), day14 (27), day15 (48), day17 (23), day19 (81), day21 (13), day23 (22), day38 (88), day47 (145), day50 (84), day55 (86), day56 (34) | 228 of these images are off-screen, but the whole distribution on these days is stretched, so in-range images of the same day can't be trusted one by one |
| p02 | 5 | day21/0008, 0014, 0019, 0020, 0024: the first 5 images of day21, all off-screen | The frame is not identifiable; every later day21 image is on-screen |
| p10 | 17 | day05/0001–0019 (0012 and 0017 don't exist): the session-start segment, 10 of them off-screen | The frame is not identifiable; in-range images of the segment share it; every later day05 image is on-screen |

- **Labels and raw data are not changed.** No gaze label is rescaled, corrected or rewritten. `labels.csv`, the raw annotations, the calibration files and the LOPO split are unchanged; the exclusion only takes effect when data is loaded, like V3, V5 and V6.
- **The 1920 × 1080 correction is a hypothesis.** It is the only standard frame consistent with every affected p07 day, but no metadata confirms it. It may be used **only** as a sensitivity analysis (for example, re-including p07's 985 images with rescaled labels in a separately reported run). It is never primary ground truth.
- **p07 stays usable.** p07 has 2,843 images; 1,858 are on its 38 clean days, and 1,857 are used, because V5 already excludes p07 day18/0124 (on a clean day). p07's LOPO test fold (fold 7) keeps 1,857 test images, and every fold keeps at least 1,000 test and validation images and over 25,000 training images.
- **Counts after V9:** 1,025 excluded IDs (V3: 7, V5: 3, V6: 8, V9: 1,007), so 36,642 of 37,667 images are used. Per participant: p02 2,911, p07 1,857, p10 2,176.
- **Records.**
  - Every V9 entry in `mpiifacegaze_exclusions.json` has decision `"V9"` and a reason beginning `O1:`. The reason gives the participant, day and scope, states that labels are not rescaled, and points to the O1 record. The p07 reasons also state that 1920 × 1080 is a sensitivity-analysis hypothesis only.
  - The original 18 entries and their reasons are unchanged, and a test pins them by hash.
  - A `revisions` list in the file records both additions.
  - `mpiifacegaze_decisions.json` has a `V9` entry; V1 is unchanged.
- **Regenerated:** `data/metadata/verification/mpiifacegaze_gaze_range.json` (36,642 rows), and the numbers quoted in `RESEARCH_TASK_DEFINITION.md` and the gaze model card.

## 3. How the decisions are applied

Status on 2026-12-21: items 1–4 are implemented and applied (item 4 rerun with approval); item 5 is blocked by V2.
Status on 2026-12-24: V2 confirmed and V1 approved; item 5 passes the gate and has not been run.

1. **Exclusion list:** a new file `data/metadata/mpiifacegaze_exclusions.json` listing image IDs, the reason and decision number for each, and the date. It holds IDs only and can be committed. Its SHA-256 is pinned in a test.
2. **Applied when data is loaded:** `labels.csv` keeps every row. The dataset loader drops excluded IDs and keeps flagged ones.
3. **Splits:** unchanged. The LOPO split is by participant, so dropping rows changes no fold. `rows_per_participant` in the split file keeps the pre-exclusion counts; post-exclusion counts are reported separately.
4. **V8:** add the rule and its tests, then rerun the validation. The rerun regenerates `labels.csv` with new flags but the same labels.
5. **Crops:** generate the full set only after V1 is signed off and V2 confirmed. Coverage is recorded for every crop.
   - **Gate made consistent (2026-12-24).** The code used to accept a *provisionally* approved V1, which contradicted this document. `crop_generation_allowed` now requires V1 = `"approved"` **and** V2 = `"confirmed"`. Training uses the same gate. No decision changed.
   - **Driver:** `uv run python -m mba_ml.features.eye.mpiifacegaze_crops --all` (add `--dry-run` first). Before anything is written, it checks the gate, the exclusion list and the 36,642 total. It then writes `<data>/processed/eye/mpiifacegaze/pXX.npz` and `preprocess_meta.json`, which records the decision, V1, exclusion and split hashes, the normalisation parameters, per-participant counts, array shapes and dtypes, file hashes and provenance. Until the V1 sign-off a dry run refused with exit code 3; since 2026-12-24 the gate passes, so a dry run reports the plan (exit 0) and a real run writes the crops.

## 4. Tests T1–T10

Implemented in `ml/tests/test_mpiifacegaze_decisions.py`. All pass, except T6's raw-data variant, which is skipped by default (see §6).

| # | Covers | Test (synthetic unless stated) |
|---|---|---|
| T1 | V3, V5, V6, V9 | The exclusion list matches its schema; the original 18 entries are pinned unchanged; every ID exists in the annotations; there are no duplicates; each entry has a reason and decision number; the SHA-256 is pinned |
| T2 | V3, V5, V6, V9 | Exclusions are applied at load time only; the `labels.csv` bytes are unchanged; the row count goes from 37,667 to 36,642 (checked on metadata, not raw data) |
| T3 | V3, V5, V6, V9 | No excluded ID appears in any fold's train, validation or test set; the split file's hash is unchanged |
| T4 | V4, V6b | Flagged-but-kept rows stay in training and carry their flags; evaluation can report them separately |
| T5 | V8 | Rule cases: correct order passes; reversed (right-to-left) order passes; swapped eye corners fail; mouth above eyes fails; swapped mouth corners give *moderate*; coincident mouth corners give *minor*; equal x values on the boundary behave as defined |
| T6 | V8 | Regression: on the real data the rule flags exactly the 13 recorded IDs, checked against committed metadata so CI needs no raw data |
| T7 | V7 | Coverage: a crop fully inside the image gives 1.0; a known half-plane gives about 0.5; **a dark but non-zero face counts as content** (guards against the v1 bug); isolated non-zero JPEG pixels in the blackout are ignored; a value of exactly 0.8 is kept; report-only mode drops nothing |
| T8 | V1, V2 | Approved settings are pinned by hash; full crop generation refuses to run unless V1 is approved and V2 confirmed; crops are deterministic (same bytes for a synthetic input) |
| T9 | V1 | If undistortion is ever enabled, landmarks and the face centre are undistorted consistently with the image |
| T10 | Crop output | End-to-end on synthetic participants: the per-participant `.npz` has the §1 layout (uint8 crops, labels, head pose, source path), exclusions are applied, and the writer streams within a memory bound |
| V9 | V9 | The V9 IDs match the approved scope (p07 days and per-day counts, p02 and p10 segments), the O1 record's p07 days, and the raw annotations (raw-data variant, `MBA_REAL_DATA_TESTS=1`); p07 keeps 1,857 rows and every LOPO fold stays usable |
| Rerun | V8 rerun | The rerun record shows identical label columns, exactly the 13 reviewed flags, an unchanged split hash and no raw change; `write_split_once` never rewrites an existing split |

T5 and T7 also need definitions you approve: the exact severity rule in V8, and whether the 0.8 boundary includes 0.8.

## 5. Sign-off

| Decision | Outcome | Recorded by | Date |
|---|---|---|---|
| V1 | Provisionally approved | Project owner | 2026-12-21 |
| V1 | Approved: 960 px, 600 mm, 224×224, no undistortion; 3 deviations and the uncertainties recorded | Project owner | 2026-12-24 |
| V2 | Confirmed: visual review passed, all 15 participants, original and normalised sheets (30); 7 dark tiles not judgeable and 4 vertical-only, recorded as such | Project owner | 2026-12-24 |
| V3 | Approved: exclude 7 | Project owner | 2026-12-21 |
| V4 | Approved: retain, flagged | Project owner | 2026-12-21 |
| V5 | Approved: exclude 3 | Project owner | 2026-12-21 |
| V6 | Approved: exclude 8, annotations preserved (revised from "retain, flagged") | Project owner | 2026-12-21 |
| V6b | Approved: retain 2, flagged | Project owner | 2026-12-21 |
| V6b (p13 day10/0125) | Reconfirmed after the head-pose investigation: keep, flagged, not excluded | Project owner | 2026-12-23 |
| V6b (p12 day05/0356) | Reconfirmed after the same head-pose investigation: keep, flagged, not excluded (matches p13 day10/0125) | Project owner | 2026-12-23 |
| V7 | Approved: 0.8 report-only, ≥ 0.8 passes | Project owner | 2026-12-21 |
| V8 | Approved: severe > minor > moderate, minor ≤ 3 px | Project owner | 2026-12-21 |
| V9 (O1 off-screen gaze targets) | Approved: exclude 1,007 (p07 985 on 18 days, p02 5, p10 17); labels not rescaled; 1920 × 1080 a sensitivity-analysis hypothesis only | Project owner | 2026-12-23 |

## 6. Remaining blockers and open items

| Item | Blocks | Needed |
|---|---|---|
| ~~V2 visual confirmation of gaze direction~~ | Resolved 2026-12-24: confirmed by the project owner; decisions hash re-pinned. | — |
| ~~V1 is provisional~~ | Resolved 2026-12-24: approved by the project owner; V1 and decisions hashes re-pinned. | A later revision needs regenerated crops and a new V2 review. |
| Full crop set and LOPO training | Model evaluation and registration | Run `mpiifacegaze_crops --all` (after `--dry-run`), then training, each as an explicit step. |
| O1: gaze targets outside the calibrated screen (found 2026-12-23) | Resolved by V9 on 2026-12-23 (option (c)). | Optional: a sensitivity analysis with p07's 985 images re-included under the 1920 × 1080 hypothesis must be reported separately and is never primary. |
| Secondary analysis of excluded images (optional) | — | V6 excludes the 8 images from *primary* training and evaluation. Any secondary or sensitivity analysis that includes them needs its own decision. |
| T6 raw-data variant | — | Runs only with `MBA_REAL_DATA_TESTS=1`. It passed on 2026-12-21 and is read-only. |
