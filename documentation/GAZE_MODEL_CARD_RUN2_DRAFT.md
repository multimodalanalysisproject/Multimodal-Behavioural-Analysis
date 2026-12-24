# DRAFT model card: gaze_estimator, Run 2 candidate (NOT REGISTERED)

> **Draft for review.** This model is not registered and not active. The numbers below come from `/Users/santhoshchintapenta/mba-data/runs/gaze_estimator_spatial_head/run2_lopo_seed13` (`aggregate.json`, `results.jsonl`, `success_rule.json`, `final/final.json`); this file was generated from them by script, not typed by hand. Webcam gaze noise: **NOT MEASURED**. Webcam gaze accuracy: **NOT MEASURED**.

## 1. Model details

| Field | Value |
|---|---|
| Task | Appearance-based gaze estimation (Task A1) |
| Input | Normalised face crop, 224 × 224 RGB, ImageNet mean and SD (V1: 960 px, 600 mm, no undistortion) |
| Output | Gaze (pitch, yaw) in degrees, normalised camera frame (pitch = asin(−y), yaw = atan2(−x, −z)) |
| Architecture | `resnet18_frozen_layer4_spatial_head`. ImageNet ResNet-18 up to layer4, **fully frozen** (eval mode, BatchNorm statistics fixed), then a spatial head: 1×1 conv 512→64, ReLU, Dropout2d 0.1, flatten, dropout 0.3, linear 3136→64, ReLU, linear 64→2. No global average pooling. Per-channel map standardisation and label standardisation are stored as buffers. |
| Method | **Revised, compute-reduced method** (approved 2026-12-24), not the approved fine-tuning plan. Features are cached once (float16 layer4 maps). See GAZE_FROZEN_HEAD_METHOD.md. |
| Training code, config | `mba_ml.training.gaze_spatial_head`, `ml/configs/gaze_resnet18_spatial_head.yaml` (config sha256 `e88afc6f7f780579…`) |
| Code state | commit `8e9877a41552`, **uncommitted changes: True** |
| Deployed weights (proposed) | `final_all_participants`: one head trained on all 15 participants (36,642 images) for **9 epochs** (median over folds of best epoch + 1), seed 13. File `final/model.pt` (backbone, head and standardisation together), sha256 `cf0f4fc906954978…`. Its expected accuracy is the LOPO result below. Its own training error is not an accuracy estimate. |

## 2. Training data
MPIIFaceGaze v1.0 (CC BY-NC-SA 4.0, non-commercial). 15 participants, 36,642 images after the 1,025 recorded exclusions. Approved crops (`preprocess_meta.json` sha256 `537d0bf1…`). No augmentation.

## 3. Evaluation protocol
Leave-one-participant-out over 15 folds from the committed split file (each fold: 12 training, 2 validation in cyclic order, 1 test). **One seed (13)**, not three. Standardisation is fitted on training participants only. Early stopping (patience 5, at most 50 epochs) uses validation mean angular error. The test participant is predicted once. Baseline: always predict the training-set mean gaze.

Head selection: a validation-only pilot on folds 0, 5 and 10 compared 3 pre-specified heads (H1 8.16°, H2 8.24°, H3 8.23° mean validation error; validation baseline 10.42°). H1 was chosen and frozen before the full LOPO. No test error was computed in the pilot.

## 4. Results (Run 2 LOPO, 15 folds, seed 13)

| Metric | Model | Baseline |
|---|---|---|
| Mean angular error, mean ± SD across participants (°) | **9.49 ± 2.21** | 11.28 ± 1.43 |
| Median angular error, mean ± SD (°) | 8.95 ± 2.26 | 11.04 ± 1.41 |
| Pitch MAE (°) | 5.31 ± 1.94 | 5.51 ± 0.64 |
| Yaw MAE (°) | 6.93 ± 1.44 | 9.09 ± 1.23 |
| Flagged images (V4, V6b; 3 images, 2 folds), mean angular error (°) | 6.59, 10.00 | — |

Paired improvement over the baseline: 1.79°, 95% CI [0.92, 2.66] (t, df 14). Beats the baseline for 13 of 15 participants.

Pre-registered success rule (fixed before the full LOPO):

| Condition | Result |
|---|---|
| mean at least 1deg below baseline | pass |
| ci95 of paired improvement excludes zero | pass |
| beats baseline for at least 12 of 15 | pass |
| mean lower than run1 | pass |

Per participant:

| Participant | Test images | Best epoch | Epochs run | Run 2 (°) | Baseline (°) | Run 1 (°) |
|---|---|---|---|---|---|---|
| p00 | 2927 | 1 | 7 | 9.72 | 11.37 | 9.75 |
| p01 | 2897 | 0 | 6 | 6.49 | 10.75 | 8.29 |
| p02 | 2911 | 3 | 9 | 12.01 | 10.55 | 10.10 |
| p03 | 2929 | 7 | 13 | 15.55 | 14.76 | 16.05 |
| p04 | 2860 | 28 | 34 | 9.37 | 11.99 | 8.43 |
| p05 | 2870 | 11 | 17 | 7.71 | 10.96 | 9.53 |
| p06 | 2877 | 1 | 7 | 9.60 | 11.44 | 11.12 |
| p07 | 1857 | 23 | 29 | 9.18 | 9.30 | 10.21 |
| p08 | 2758 | 10 | 16 | 9.88 | 11.91 | 11.79 |
| p09 | 2719 | 21 | 27 | 9.71 | 10.44 | 11.01 |
| p10 | 2176 | 24 | 30 | 7.05 | 10.48 | 9.69 |
| p11 | 2262 | 12 | 18 | 7.66 | 9.88 | 11.10 |
| p12 | 1601 | 7 | 13 | 8.57 | 10.13 | 9.55 |
| p13 | 1498 | 8 | 14 | 8.85 | 11.49 | 11.37 |
| p14 | 1500 | 0 | 6 | 11.01 | 13.77 | 13.95 |

## 5. Disclosed history and deviations
- **Approved method not run.** Full fine-tuning (3 seeds × 15 folds, augmentation) was not feasible on the MacBook within the time limit, and has 0 of 45 runs.
- **Run 1** (frozen pooled 512-d features + MLP): 10.80 ± 2.02°, which did not clearly beat the baseline (11.28 ± 1.43°; 10 of 15 participants). It is kept unchanged and not proposed.
- **Pilot:** three heads, validation only. Details are in §3.
- **Deviations from the approved plan:** frozen backbone; cached float16 maps; no augmentation; one seed; a different head, optimiser settings (AdamW lr 1e-3, wd 0.01, batch 256) and early stopping (≤50 epochs, patience 5); head chosen by pilot.
- The LOPO and the final model were produced from uncommitted code.

## 6. Limitations
- **Overfitting:** mean training error at the best epoch is 5.52°, against 8.99° on validation and 9.49° on test. The best epoch varies from 0 to 28 across folds.
- **Uncertainty:** one seed, so there is no seed-variance estimate. 15 participants only.
- **Accuracy:** about 9.5° is far coarser than eye-tracker gaze, and much worse than published fine-tuned models on this dataset (roughly 4–5°). It suits coarse direction (screen region, looking away), not precise points.
- **Hard participants:** p03 (15.55°) and p02 (12.01°) are worse than the baseline.
- **Webcam:** webcam accuracy and noise are NOT MEASURED. The domain gap from MPIIFaceGaze (a laptop camera in 2013–2014) to the project webcam is untested.
- **Input dependence:** the model depends on the head-pose normalisation and the MediaPipe landmark pipeline.
