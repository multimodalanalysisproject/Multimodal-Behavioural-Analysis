# Model card: gaze_estimator v1

> **Status: EVALUATED** (registered 2026-12-24T15:26:42+00:00). The numbers in this card are generated from `metrics.json` by `mba_ml.inference.model_card`.
>
> **Evaluation:** LOPO run `run2_clean_4ce317b` (15 runs), registered after every check in GAZE_MODEL_REGISTRATION.md passed (16 checks).

## 1. Model details

| Field | Value |
|---|---|
| Name and version | `gaze_estimator` v1 |
| Task | Appearance-based gaze estimation (Task A1, [RESEARCH_TASK_DEFINITION.md](../../../documentation/RESEARCH_TASK_DEFINITION.md)) |
| Input | Normalised face crop: 224 × 224 RGB, ImageNet mean and SD ([PREPROCESSING_STRATEGY.md §1](../../../documentation/PREPROCESSING_STRATEGY.md)) |
| Output | Gaze (pitch, yaw) in degrees, in the normalised camera frame. Convention: pitch = asin(−y), yaw = atan2(−x, −z). |
| Architecture | `resnet18_frozen_layer4_spatial_head` (`mba_ml.models.gaze_spatial`): torchvision ImageNet ResNet-18 up to layer4, **fully frozen** (eval mode, BatchNorm statistics fixed), then a spatial head: 1×1 conv 512→64, ReLU, Dropout2d 0.1, flatten, dropout 0.3, linear 3136→64, ReLU, linear 64→2. No global average pooling. Per-channel map standardisation and label standardisation (fitted on training participants) are stored in the checkpoint. 11,410,242 parameters, of which only the head was trained. |
| Training code | `mba_ml.training.gaze_spatial_head`, config `ml/configs/gaze_resnet18_spatial_head.yaml`. This is the **revised, compute-reduced method** approved 2026-12-24 ([GAZE_FROZEN_HEAD_METHOD.md](../../../documentation/GAZE_FROZEN_HEAD_METHOD.md)), not the approved fine-tuning plan (`train_gaze`, `gaze_resnet18.yaml`), which has not been run. |
| Config hash, code commit | `e88afc6f7f7805792e62be1a2a8ff6cd8f32634dc25073d10dff8789164b8aa4`, `4ce317bd9a0b22324ade994d165fbdaebac8c409` (uncommitted changes: False) |
| Deployed weights | `final_all_participants`: one model trained on all participants with the LOPO configuration; the LOPO metrics estimate this training procedure, not this exact network. Final head trained on all 15 MPIIFaceGaze participants (36,642 images) for 9 epochs (median over the 15 LOPO folds of validation-selected best epoch + 1), seed 13. Frozen ImageNet ResNet-18 trunk (layer4 maps, eval mode) + spatial head (H1), revised compute-reduced method. From run run2_clean_4ce317b, commit 4ce317b, clean working tree. Expected accuracy is the LOPO result (9.49 +/- 2.21 deg mean angular error), not this model's training error. File `model.pt`, SHA-256 `0a5361b0cdce9d859e567d27b0956b2cdc061c46d85205c58e0951e914b9039d`. |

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

[MODEL_EVALUATION_PLAN.md](../../../documentation/MODEL_EVALUATION_PLAN.md) §1, §2 and §4, with the deviations of the revised method:
- **Folds:** leave-one-participant-out, 15 folds, from `data/splits/eye/mpiifacegaze_lopo.json`. Each fold uses 12 training participants and 2 validation participants (cyclic rule). Zero participant overlap is asserted.
- **Seeds:** **one seed (13)**, not the planned 13, 42 and 2024.
- **Training:** cached float16 layer4 maps of the frozen trunk; no augmentation. AdamW (lr 1e-3, weight decay 0.01), batch 256, at most 50 epochs, early stopping on validation mean angular error with patience 5. Standardisation is fitted on training participants only.
- **Head selection:** a validation-only pilot on folds 0, 5 and 10 compared three pre-specified heads (mean validation error H1 8.16°, H2 8.24°, H3 8.23°; validation baseline 10.42°). H1 was frozen before the full LOPO. No test error was computed in the pilot.
- **Earlier attempt:** Run 1 (frozen pooled features + MLP, 10.80 ± 2.02°) did not clearly beat the baseline and is not deployed.
- **Test data:** each test participant is predicted once, with the weights chosen on validation data.
- **Primary metric:** mean angular error per held-out participant, then mean ± SD across participants.
- **Also reported:** median angular error; pitch and yaw MAE; per-participant and per-seed results.
- **Baseline:** always predicting the mean training gaze.

## 5. Results

Generated by `mba_ml.inference.model_card` from `metrics.json`; do not edit these numbers by hand. LOPO run `run2_clean_4ce317b`: 15 runs (15 held-out participants × 1 seeds). Errors in degrees (°); mean ± SD across participants of each participant's seed-averaged error (MODEL_EVALUATION_PLAN.md §4).

| Metric | Model | Baseline (mean training gaze) |
|---|---|---|
| Mean angular error, mean ± SD across participants (°) | 9.49 ± 2.21 | 11.28 ± 1.43 |
| Median angular error, mean ± SD across participants (°) | 8.95 ± 2.26 | 11.04 ± 1.41 |
| Pitch MAE / yaw MAE, mean ± SD across participants (°) | 5.31 ± 1.94 / 6.93 ± 1.44 | 5.51 ± 0.64 / 9.09 ± 1.23 |
| Flagged images (V4, V6b), mean angular error (°) | 8.29 ± 2.41 (2 participants) | — |

Per-participant mean angular error (°, mean over seeds):

| Participant | Model | Baseline |
|---|---|---|
| p00 | 9.72 | 11.37 |
| p01 | 6.49 | 10.75 |
| p02 | 12.01 | 10.55 |
| p03 | 15.55 | 14.76 |
| p04 | 9.37 | 11.99 |
| p05 | 7.71 | 10.96 |
| p06 | 9.60 | 11.44 |
| p07 | 9.18 | 9.30 |
| p08 | 9.88 | 11.91 |
| p09 | 9.71 | 10.44 |
| p10 | 7.05 | 10.48 |
| p11 | 7.66 | 9.88 |
| p12 | 8.57 | 10.13 |
| p13 | 8.85 | 11.49 |
| p14 | 11.01 | 13.77 |

These figures are leave-one-participant-out results on MPIIFaceGaze. They do not measure accuracy on webcam input (§2, §6).

**Pre-registered success rule** (fixed before the full LOPO; values copied by script from `success_rule.json` of run `run2_clean_4ce317b`). The paired improvement over the baseline is 1.79°, 95% CI [0.92, 2.66] (Student t, df 14). The model beats the baseline for 13 of 15 participants; p02 and p03 are worse than the baseline.

| Condition | Result |
|---|---|
| Mean test error at least 1.0° below the baseline | **pass** |
| 95% CI of the paired per-participant improvement excludes zero | **pass** |
| Beats the baseline for at least 12 of 15 participants | **pass** |
| Mean error lower than Run 1 (10.80°) | **pass** |

**Provenance:** the clean rerun `run2_clean_4ce317b` was made from commit `4ce317b` with a clean working tree. It reproduced the original Run 2 (`run2_lopo_seed13`, uncommitted code) bit for bit: every per-participant metric and the final weights are identical.

## 6. Limitations and risks

- **Revised method, not the approved one:** the backbone is frozen ImageNet ResNet-18, so it never adapts to faces or gaze. Accuracy (about 9.5°) is well below what fine-tuned models reach on this dataset. Suitable for coarse gaze direction, not precise screen points.
- **Single seed:** one training seed (13), so there is no estimate of seed-to-seed variance. The ± values are spread across participants only.
- **No augmentation:** the cached features were never colour-jittered or blurred, so the model may be more sensitive to lighting and blur.
- **Overfitting:** mean error at the best epoch is 5.52° on training participants, against 8.99° on validation and 9.49° on test. The best epoch varies from 0 to 28 across folds.
- **Deployed weights:** one head trained on all 15 participants for 9 epochs, with no held-out data. Its accuracy is estimated by the LOPO result above, not measured directly.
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
| 2026-12-24 | Registered from LOPO run `run2_clean_4ce317b` (commit 4ce317b, clean); card generated from metrics.json by `mba_ml.inference.model_card`. Architecture, training-code and protocol text corrected by hand for the revised frozen-backbone method; success rule, provenance and limitations added. Not active. |
| 2026-12-26 | Activated (`active.json` `{"gaze_estimator": "v1"}`; rollback `{}`). Live webcam Session B, uncalibrated, one participant (glasses): gaze precision STD 1.71°, RMS-S2S 0.79°, missing ratio 0.0154 (`webcamB_20261226_02`, documentation/WEBCAM_SESSION_B_REPORT.md). Webcam accuracy not measured. Weights and metrics unchanged. |
