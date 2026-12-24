# Model card: gaze_estimator v1

> **Status: NOT EVALUATED.** No model has been trained for this version, and there are no weights or results. Every result field below says "not yet evaluated" until a real LOPO run is registered with `mba_ml.inference.registry.register_gaze_estimator`. Numbers in this card must be copied from `metrics.json` and never entered by hand.
>
> **Training status (2026-12-24):** V1 was approved and V2 confirmed on 2026-12-24 ([MPIIFACEGAZE_REVIEW_DECISIONS.md](../../../documentation/MPIIFACEGAZE_REVIEW_DECISIONS.md)), and the production crops were generated and verified. Training is no longer blocked by the decisions. The first authorised LOPO run (`20261224T101247Z`) was stopped at 0 of 45 runs and is marked unusable, so no result exists yet. Registration needs every check in [GAZE_MODEL_REGISTRATION.md](../../../documentation/GAZE_MODEL_REGISTRATION.md) to pass, and activation needs this card completed.

## 1. Model details

| Field | Value |
|---|---|
| Name and version | `gaze_estimator` v1 |
| Task | Appearance-based gaze estimation (Task A1, [RESEARCH_TASK_DEFINITION.md](../../../documentation/RESEARCH_TASK_DEFINITION.md)) |
| Input | Normalised face crop: 224 × 224 RGB, ImageNet mean and SD ([PREPROCESSING_STRATEGY.md §1](../../../documentation/PREPROCESSING_STRATEGY.md)) |
| Output | Gaze (pitch, yaw) in degrees, in the normalised camera frame. Convention: pitch = asin(−y), yaw = atan2(−x, −z). |
| Architecture | ResNet-18 with a two-output linear regression head (`mba_ml.models.gaze_net`), initialised from torchvision ImageNet weights |
| Training code | `mba_ml.training.train_gaze`, config `ml/configs/gaze_resnet18.yaml` |
| Config hash, code commit | Not yet evaluated (copied from `metrics.json` → `evaluation`) |
| Deployed weights | Not yet decided; a human decision is required before registration. The LOPO run produces one checkpoint per fold and seed, and those numbers describe the protocol, not one set of weights. The options are `final_all_participants` (one model trained on all 15 participants with the LOPO configuration; the LOPO result is the estimate of its accuracy) or `lopo_fold_checkpoint` (one fold × seed checkpoint from the evaluated run; its own held-out participant is the only data it was not trained on). The choice is recorded in `metrics.json` → `weights.selection` and `weights.description`. |

## 2. Intended use

- **For:** estimating gaze direction from a frontal face crop, as one input to the eye-feature pipeline of the application.
- **Not for:**
  - identifying people;
  - clinical or diagnostic decisions;
  - judging attention, honesty or performance;
  - any use that the MPIIFaceGaze licence excludes (commercial use).
- **Webcam input** differs from the training data in camera, distance, lighting and people. Accuracy on webcam input is **not** measured by this evaluation.

## 3. Training data

| Field | Value |
|---|---|
| Dataset | MPIIFaceGaze v1.0, doi:10.18419/DARUS-3240. Licence CC BY-NC-SA 4.0, non-commercial scientific use only. |
| Size | 37,667 annotated images from 15 participants (p00–p14). 36,642 are used after 1,025 recorded exclusions (V3: 7, V5: 3, V6: 8, V9: 1,007). p07 contributes 1,857 images. |
| Kept but flagged | V4 (1 image) and V6b (2 images). They are reported separately in evaluation. |
| Known label issue | **O1, decided as V9 (2026-12-23):** 243 annotated gaze targets lie outside the calibrated screen (p02: 5, p07: 228, p10: 10). V9 excludes 1,007 images from training and evaluation: every image of the 18 affected p07 days (985), the first 5 images of p02 day21, and the 17-image session-start segment of p10 day05. Labels are not rescaled. A 1920×1080 correction for p07 is a sensitivity-analysis hypothesis only. |
| Normalisation | Zhang et al. data normalisation (V1, approved 2026-12-24): 960 px focal length, 600 mm distance, 224 px crop, no undistortion. Registration copies these values into `config.yaml` → `normalisation` from the crops' `preprocess_meta.json`, and the webcam pipeline reads them from there. |

## 4. Evaluation protocol

[MODEL_EVALUATION_PLAN.md](../../../documentation/MODEL_EVALUATION_PLAN.md) §1, §2 and §4:
- **Folds:** leave-one-participant-out, 15 folds, from `data/splits/eye/mpiifacegaze_lopo.json`. Each fold holds out 2 training participants for early stopping.
- **Seeds:** 13, 42 and 2024 for every fold.
- **Test data:** each test participant is predicted once, with the weights chosen on validation data.
- **Primary metric:** mean angular error per held-out participant, then mean ± SD across participants.
- **Also reported:** median angular error; pitch and yaw MAE; per-participant and per-seed results.
- **Baseline:** always predicting the mean training gaze.

## 5. Results

**Not yet evaluated.**

| Metric | Model | Baseline (mean training gaze) |
|---|---|---|
| Mean angular error, mean ± SD across participants (°) | not yet evaluated | not yet evaluated |
| Median angular error (°) | not yet evaluated | not yet evaluated |
| Pitch MAE / yaw MAE (°) | not yet evaluated | not yet evaluated |
| Flagged images (V4, V6b), mean angular error (°) | not yet evaluated | — |

Per-participant results: not yet evaluated (see `metrics.json` → `metrics.model.per_participant`).

## 6. Limitations and risks

- **Few people:** 15 participants, recorded on laptops in everyday settings. Per-participant spread is expected to be large, and results may not hold for other people, cameras or lighting.
- **Label quality:**
  - The O1 off-screen targets, excluded under V9 (above). p07 is evaluated on its 1,857 clean-day images only.
  - The head poses of the V6b images were fitted to defective landmarks.
  - Labels depend on the dataset's head poses and face centres.
- **Domain gap:** the application uses webcam crops from MediaPipe landmarks, not the dataset's annotations. Webcam accuracy needs its own measurement (Phase 4, webcam noise estimate).
- **Range:** normalised pitch in the training data is almost always below 0° (1st–99th percentile −25.6° to 1.2°), and yaw is within about ±22° (`data/metadata/verification/mpiifacegaze_gaze_range.json`). Predictions outside this range are extrapolation.

## 7. Citation

- Bulling, A. (2023). MPIIFaceGaze. DaRUS, V1. https://doi.org/10.18419/DARUS-3240
- Zhang, X., Sugano, Y., Fritz, M., Bulling, A. (2017). It's Written All Over Your Face: Full-Face Appearance-Based Gaze Estimation. CVPRW, 2299–2308.
- Zhang, X., Sugano, Y., Fritz, M., Bulling, A. (2019). MPIIGaze: Real-World Dataset and Deep Appearance-Based Gaze Estimation. IEEE TPAMI 41(1), 162–175.

## 8. Version history

| Date | Change |
|---|---|
| 2026-12-23 | Skeleton and template created. Not trained, not evaluated. |
| 2026-12-24 | Training-status and normalisation text brought up to date after the V1/V2 approval (V1 no longer marked as pending). Deployed-weights options and registration requirements added. Still not trained, not evaluated. |
