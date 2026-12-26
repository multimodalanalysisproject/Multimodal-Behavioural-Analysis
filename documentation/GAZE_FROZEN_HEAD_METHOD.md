# Gaze estimator: revised, compute-reduced method (frozen ResNet-18 + MLP head)

Status (2026-12-24):
- **Run 1** (pooled features): complete. It did not clearly beat the baseline and is not proposed.
- **Run 2** (layer4 spatial maps): complete and **met its pre-registered success rule**.
- A clean rerun from commit `4ce317b` reproduced Run 2 bit for bit (R2.7).
- The final model is **registered as `gaze_estimator/v1`** and was **activated on 2026-12-26** (live webcam results: WEBCAM_SESSION_B_REPORT.md).
- Draft model card: GAZE_MODEL_CARD_RUN2_DRAFT.md.

Approved by the project owner on 2026-12-24, to fit LOPO on a MacBook Air M4 with no spending.
The approved fine-tuning plan (`ml/configs/gaze_resnet18.yaml`, MODEL_EVALUATION_PLAN.md) is
unchanged and remains the reference method. Its LOPO has not been run (0/45).

- Config: `ml/configs/gaze_resnet18_frozen_head.yaml` (sha256 of the parsed config
  `39e88c6e681e…`).
- Code: `ml/src/mba_ml/training/gaze_frozen_head.py`, `ml/src/mba_ml/models/gaze_frozen.py`.
- Features: `~/mba-data/processed/eye/mpiifacegaze_features_resnet18/` (`features_meta.json`,
  `verification.json`).
- Run: `~/mba-data/runs/gaze_estimator_frozen_head/lopo_seed13/` (`run.json`, `results.jsonl`,
  `aggregate.json`, `folds/foldXX/{checkpoint.pt, predictions.npz, metrics.json, epochs.csv}`).

## 1. What is unchanged

- Dataset, labels, exclusions (re-applied by `GazeCropDataset`), the 36,642 verified crops,
  V1/V2 normalisation (960 px, 600 mm, 224 px, no undistortion) and ImageNet pixel scaling.
- The committed split file: 15 folds, each with 1 test, 2 validation (next two participants in
  cyclic order) and 12 training participants. Zero overlap is asserted per fold and per row.
- Model selection on validation mean angular error only. The test participant is predicted once.
- Primary metric (mean angular error per participant, then mean ± SD) and the mean-gaze baseline.
- Output format: (pitch, yaw) in degrees in the normalised camera frame. L1 loss in degrees.

## 2. Deviations from the approved method

| # | Approved method | Revised method | Consequence |
|---|---|---|---|
| D1 | ResNet-18 fully fine-tuned | ImageNet ResNet-18 **fully frozen**, eval() (BatchNorm frozen), `torch.inference_mode()` | The backbone never adapts to faces or gaze. |
| D2 | Image → CNN → 2 outputs | Pooled **512-d features cached once**, then MLP head 512→256→ReLU→dropout 0.1→2 | Head trains in seconds. Global pooling discards spatial layout. |
| D3 | Colour jitter + blur augmentation | **No augmentation** (features are fixed). No flip in either method. | Less robustness to lighting and blur. |
| D4 | 3 seeds {13, 42, 2024} | **1 seed (13)** | No seed-variance estimate. |
| D5 | 20 epochs, patience 3, batch 64, lr 1e-4 | **Up to 50 epochs, patience 5**, batch 256, AdamW lr 1e-3, wd 1e-4 | Head-appropriate settings, fixed before the run, same for every fold. |
| D6 | — | Feature and label standardisation, fitted on the 12 training participants only | Stored with the head. |
| D7 | Deployment weights: undecided | Final head on all 15 participants for the median best epoch count (planned, not done) | Its expected performance is the LOPO result. |

## 3. Run 1 results (actual)

Elapsed: benchmark 1.6 s for 500 images (316 images/s, projected 119 s); extraction **101.9 s**
(MPS); verification about 1 min (CPU); LOPO head training, 15 folds, **10.5 s** (CPU). No
thermal warning at any point.

Feature checks: 36,642 rows, the per-participant counts match the crop files minus exclusions
(none present), no NaNs, labels identical to the crop files when looked up by image path, sample
order identical to the dataset, cached MPS features match a CPU recompute (minimum cosine
0.9999998, max relative difference 4.1e-6).

| Participant | Test samples | Best epoch (0-based) | Epochs run | Mean angular error (°) | Baseline (°) |
|---|---|---|---|---|---|
| p00 | 2927 | 0 | 6 | 9.75 | 11.37 |
| p01 | 2897 | 2 | 8 | 8.29 | 10.75 |
| p02 | 2911 | 2 | 8 | 10.10 | 10.55 |
| p03 | 2929 | 6 | 12 | 16.05 | 14.76 |
| p04 | 2860 | 2 | 8 | 8.43 | 11.99 |
| p05 | 2870 | 4 | 10 | 9.53 | 10.96 |
| p06 | 2877 | 2 | 8 | 11.12 | 11.44 |
| p07 | 1857 | 1 | 7 | 10.21 | 9.30 |
| p08 | 2758 | 1 | 7 | 11.79 | 11.91 |
| p09 | 2719 | 2 | 8 | 11.01 | 10.44 |
| p10 | 2176 | 0 | 6 | 9.69 | 10.48 |
| p11 | 2262 | 2 | 8 | 11.10 | 9.88 |
| p12 | 1601 | 1 | 7 | 9.55 | 10.13 |
| p13 | 1498 | 1 | 7 | 11.37 | 11.49 |
| p14 | 1500 | 0 | 6 | 13.95 | 13.77 |

- Model: **10.80 ± 2.02°** (mean ± SD over 15 participants). Median angular error 10.20 ± 1.96°.
- Baseline: **11.28 ± 1.43°**.
- The model is better than the baseline for 10 of 15 participants. The paired difference is
  −0.49 ± 1.35°. **This does not clearly beat the baseline.**
- Convergence: every fold stopped early (6–12 of 50 epochs). The best epoch was 0–2 in 12 folds.

## 4. Diagnosis (training and validation participants only; no further test use)

1. The head fits the training participants (training L1 falls from about 6.0° to about 5.0° per
   angle) while validation error barely moves (best validation error 9.1–13.1°, against a
   validation baseline of 10.0–13.4°).
2. Closed-form ridge regression, with the penalty chosen per fold on validation, reaches a mean
   validation error of 10.55°. It reaches only 8.7–10.5° even on its own training rows. The
   pooled features contain little linearly usable gaze information.
3. A linear classifier identifies the participant from the same features with 99.7% accuracy
   (chance 6.7%). The pooled ImageNet features encode identity and appearance, not eye direction.
   Global average pooling removes where the iris sits in the crop.

Conclusion: the limitation is the representation (D1 and D2), not the head's hyperparameters.
Tuning the head would not fix it.

## 5. Next options (require approval; none started)

- **A. Frozen spatial features:** cache the frozen layer4 maps (7×7×512, float16, about 1.8 GB)
  instead of pooled vectors, and train a small head that keeps the spatial layout. Estimated time
  is a few minutes of extraction plus minutes of training. The backbone stays frozen.
- **B. Partial fine-tuning:** cache frozen layer3 maps (14×14×256, float16, about 3.7 GB) and
  train layer4 plus the head. This is closer to the approved method, but on this Mac it is likely
  to take more than 60 minutes for 15 folds.
- Any new variant is a new, pre-specified run under a new run id. Run 1 is kept as recorded.

---

# Run 2: frozen ResNet-18 layer4 spatial maps + spatial head

Approved 2026-12-24 (option A). Run 1 files are unchanged (hash list taken before Run 2).

- Config: `ml/configs/gaze_resnet18_spatial_head.yaml`.
- Code: `ml/src/mba_ml/training/gaze_spatial_head.py`, `ml/src/mba_ml/models/gaze_spatial.py`.
- Maps: `~/mba-data/processed/eye/mpiifacegaze_maps_resnet18_layer4/` (`pXX_maps.npy` float16
  (N, 512, 7, 7), `pXX_meta.npz`, `maps_meta.json`, `verification.json`).
- Runs: `~/mba-data/runs/gaze_estimator_spatial_head/` (`pilot/pilot.json`, `run2_lopo_seed13/`).

## R2.1 Deviations relative to Run 1

The deviations D1, D3, D4, D6 and D7 of Run 1 still apply. D2 and D5 change:

| # | Run 1 | Run 2 |
|---|---|---|
| D2′ | Pooled 512-d vector, MLP 512→256→2 | Layer4 maps 512×7×7 **before pooling**, cached as float16. Head: 1×1 conv 512→64, ReLU, Dropout2d 0.1, flatten (3136), dropout 0.3, linear 3136→64, ReLU, linear 64→2. **No global average pooling.** Per-channel map standardisation and label standardisation are fitted on training participants only. |
| D5′ | lr 1e-3, wd 1e-4, batch 256, ≤50 epochs, patience 5 | lr 1e-3, **AdamW weight decay 0.01**, batch 256, ≤50 epochs, patience 5 |
| D8 | — | Head chosen by a validation-only pilot (below). The test participant was never predicted. |

## R2.2 Input check

Gaze arrows drawn on extreme-label crops from p00, p05, p10 and p14, with enlarged eye regions for
p00, p05, p14 and p08:
- Negative pitch shows the eyes looking down.
- Positive yaw shows the irises toward the left of the image, negative yaw toward the right.

The crops are Zhang head-pose normalised (virtual camera at 600 mm, f = 960 px, roll removed,
224 px RGB). The labels are in that same normalised camera frame. Residual head yaw and pitch
remain (`head_rvec_norm`). No mirroring. No problem found.

## R2.3 Extraction (actual)

- Benchmark: 500 images in 1.37 s (366 images/s). Projected 103 s, 1.84 GB, peak RSS 1.0 GB.
- Free disk was 41 GiB, so extraction started automatically.
- Extraction: 102.6 s on MPS, peak RSS 1.51 GB, 1.7 GB on disk.
- Verification passed:
  - 36,642 rows, with per-participant counts equal to the crop files minus exclusions;
  - labels identical to the crop files when looked up by image path;
  - sample IDs identical to Run 1;
  - no NaNs, maximum activation 25.4 (no float16 overflow);
  - averaging the maps reproduces the Run 1 features within 7.7e-4 absolute (1.2e-4 of the
    maximum).

## R2.4 Pilot (validation only, fixed before any result)

- Folds 0, 5 and 10 (every fifth fold from fold 0). Validation participants: p01/p02, p06/p07,
  p11/p12.
- Three heads: H1 = 64 conv channels, dropout 0.1/0.3, wd 0.01; H2 = 32 channels, dropout
  0.2/0.5, wd 0.05; H3 = 128 channels, dropout 0.1/0.3, wd 0.01.
- Selection by lowest mean validation error. Gate: the validation baseline minus the validation
  error must be at least 1.0°.

| Head | Mean validation error | Mean validation baseline | Margin | Gate |
|---|---|---|---|---|
| **H1** | **8.156°** | 10.416° | 2.26° | pass |
| H2 | 8.237° | 10.416° | 2.18° | pass |
| H3 | 8.227° | 10.416° | 2.19° | pass |

H1 was selected and frozen in the config before the full LOPO. Pilot time: 305 s.

## R2.5 Success rule (fixed before the full LOPO; not to be changed)

Run 2 succeeds only if all of the following hold:
1. The mean test error is at least 1.0° below the baseline mean.
2. The 95% CI (two-sided Student t, df 14) of the paired per-participant improvement
   (baseline − model) excludes zero.
3. The model beats the baseline for at least 12 of 15 participants.
4. The mean error is lower than Run 1's 10.796°.

## R2.6 Full LOPO results (actual, frozen config H1, seed 13)

Elapsed: LOPO 491.9 s on MPS (peak RSS 3.3 GB, no thermal warning); final head 25 s.
`run2_lopo_seed13/` takes 17 MB; the maps cache takes 1.7 GB.

| Participant | Test samples | Baseline (°) | Run 1 (°) | Run 2 (°) | Run 2 best epoch (0-based) |
|---|---|---|---|---|---|
| p00 | 2927 | 11.37 | 9.75 | 9.72 | 1 |
| p01 | 2897 | 10.75 | 8.29 | 6.49 | 0 |
| p02 | 2911 | 10.55 | 10.10 | 12.01 | 3 |
| p03 | 2929 | 14.76 | 16.05 | 15.55 | 7 |
| p04 | 2860 | 11.99 | 8.43 | 9.37 | 28 |
| p05 | 2870 | 10.96 | 9.53 | 7.71 | 11 |
| p06 | 2877 | 11.44 | 11.12 | 9.60 | 1 |
| p07 | 1857 | 9.30 | 10.21 | 9.18 | 23 |
| p08 | 2758 | 11.91 | 11.79 | 9.88 | 10 |
| p09 | 2719 | 10.44 | 11.01 | 9.71 | 21 |
| p10 | 2176 | 10.48 | 9.69 | 7.05 | 24 |
| p11 | 2262 | 9.88 | 11.10 | 7.66 | 12 |
| p12 | 1601 | 10.13 | 9.55 | 8.57 | 7 |
| p13 | 1498 | 11.49 | 11.37 | 8.85 | 8 |
| p14 | 1500 | 13.77 | 13.95 | 11.01 | 0 |

- Run 2: **9.49 ± 2.21°** (median angular error 8.95 ± 2.26°). Baseline 11.28 ± 1.43°.
  Run 1: 10.80 ± 2.02°.
- Paired improvement over the baseline: 1.79°, 95% CI [0.92, 2.66]. Beats the baseline for 13 of
  15 participants (not p02 or p03).
- Against Run 1: better for 13 of 15 participants. Paired improvement 1.31°, 95% CI [0.51, 2.11].
- Training vs validation at the best epoch (mean over folds): 5.52° training, 8.99° validation,
  9.49° test. There is a clear generalisation gap (overfitting to the training participants).
  Weight decay, dropout and early stopping keep the validation error from rising. The best epoch
  varies from 0 to 28 across folds.

Success rule (R2.5), evaluated once (`success_rule.json`):

| Condition | Result |
|---|---|
| Mean test error ≥ 1.0° below the baseline (1.79°) | pass |
| 95% CI of the paired improvement excludes 0 ([0.92, 2.66]) | pass |
| Beats the baseline for ≥ 12 of 15 (13) | pass |
| Mean below Run 1's (9.49 < 10.80) | pass |

**Run 2 succeeded.**

Final model: one head on all 15 participants (36,642 images), 9 epochs (median of best epoch + 1
over the 15 folds), seed 13. It is exported with backbone, head and standardisation in
`run2_lopo_seed13/final/model.pt` (sha256 `cf0f4fc9…`; summary in `final.json`). On 192 real crops
from p00, p07 and p14, the exported model run on images agrees with the head run on the cached
float16 maps within 0.007°. Its expected accuracy is the LOPO result. Its training error is not
reported as accuracy.

## R2.7 Clean rerun from committed code, and registration (2026-12-24)

**Commit.** `4ce317b` holds the 69 Phase 4 files: source, configs, tests, metadata and docs. No datasets, features or checkpoints are included, and the Phase 3 Multi-TPC work is excluded. It is not pushed.

**Clean rerun.**
- Run `run2_clean_4ce317b` was made from a clean git worktree of `4ce317b`. `run.json` and `final.json` record `code: {commit: 4ce317bd…, dirty: false}`.
- It used the same config (sha `e88afc6f…`, head H1), seed 13 and split as Run 2, and the maps cache re-verified with the committed code (36,642 rows, no problems).
- The pilot and extraction were not repeated: their output paths are shared with the original Run 2, which had to stay unchanged.
- LOPO took 489.3 s (15 of 15 folds); the final head took 26.7 s. There was no thermal warning, and peak RSS was 3.2 GB.
- **Identical to Run 2 bit for bit:** every per-participant mean, median, pitch and yaw error differs by 0.0, the best epochs and epoch counts are identical, and the final weights' maximum difference is 0.0.
- The success rule was re-evaluated on the clean run: all four conditions pass (9.49 ± 2.21°; improvement 1.79°, CI [0.92, 2.66]; 13 of 15; below Run 1).
- The original Run 2, Run 1 and the caches are byte-identical before and after (179 files).

**Registration.**
- `gaze_estimator/v1` was registered from `run2_clean_4ce317b/final/model.pt` with `final_all_participants`.
- SHA-256 `0a5361b0cdce9d859e567d27b0956b2cdc061c46d85205c58e0951e914b9039d`, the same for the run file and the registered copy.
- 16 of 16 checks passed, and again on the registered file.
- The registered model loads through the registry and the estimator, and its predictions match the run's export exactly.
- The model card is complete (no `model_card_problems`) and discloses the revised method, the single seed, the frozen backbone, Run 1, the pilot and the limitations.
- **Activated 2026-12-26** (owner-approved): `active.json` is `{"gaze_estimator": "v1"}`. Until then it was `{}`. Rollback: restore `{}`.
