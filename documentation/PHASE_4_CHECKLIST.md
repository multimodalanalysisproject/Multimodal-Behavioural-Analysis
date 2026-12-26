# Phase 4 Checklist: Eye-Tracking Model

> **Owner decision (2026-12-26):** Phase 4 development is frozen as completed for project progress, with Task 5's formal distance validation recorded as a **pending research limitation**. Task 5 is **not** complete; Phase 4 stands at **5 of 6** tasks.
>
> **Status on 2026-12-26: 5 of 6 tasks complete; Task 5 PENDING. Phase 4 is NOT fully complete.** `gaze_estimator/v1` was activated on 2026-12-26. Live Session B ran on a team member: gaze on real webcam video works (Task 3 complete). A **provisional, uncalibrated** webcam gaze noise estimate was measured (`webcamB_20261226_02`, 17 of 18 fixations valid, `valid_for_phase6: true`). Task 5 is **pending**: the noise protocol's logged-distance condition (50–70 cm) is not met (pipeline estimate 719–786 mm; the participant separately measured about 594 mm physically). No calibration is possible for now (no printer). The roadmap gate itself is met. See [WEBCAM_SESSION_B_REPORT.md](WEBCAM_SESSION_B_REPORT.md).
>
> History: on 2026-12-24 the gate was not met (2 of 6 tasks complete; no gaze model trained).

This checklist tracks the six Phase 4 tasks in [DEVELOPMENT_ROADMAP.md](DEVELOPMENT_ROADMAP.md) (Phase 4: Eye-Tracking Model). The task names and acceptance criteria are copied word for word. The tasks are unnumbered in the roadmap and keep that order here; they are not historical step numbers. A task is marked complete only when its acceptance criterion is met with the evidence listed.

**Roadmap gate:** "evaluated gaze model plus a working eye pipeline on real webcam video."

## Summary

| # | Roadmap task | Acceptance criterion (roadmap) | Status |
|---|---|---|---|
| 1 | MPIIFaceGaze normalisation and preprocessing | Visual check of normalised crops, unit tests for the gaze vector to pitch/yaw conversion | **Complete** |
| 2 | Train the gaze CNN (LOPO) | Mean angular error per fold, plus mean ± SD, reported | **Complete (revised method)**: 15-fold LOPO of the approved revised frozen-backbone method, Run 2, **9.49 ± 2.21°** against a baseline of 11.28 ± 1.43°. Reproduced bit for bit from commit `4ce317b` (`run2_clean_4ce317b`). The approved fine-tuning plan (45 runs) has not been run (0 of 45). See §2 |
| 3 | Webcam inference: MediaPipe → normalisation → gaze, plus EAR blinks | Works on a test recording of a team member. The face-detected ratio is reported. | **Complete (2026-12-26)**: face detection and EAR blinks work live (Session A, §3e; face-detected ratio 0.9901). Gaze works live with the registered, active v1 (Session B `webcamB_20261226_02`, §3g; face-detected ratio 0.9995, 2,044 of 2,045 frames; gaze valid 0.9702). Uncalibrated (assumed 60° FOV) |
| 4 | Gaze feature builder (velocity, dispersion, shift events, approximate I-VT) | Unit tests on synthetic signals with known answers | **Complete** |
| 5 | Measure webcam gaze noise (for the Phase 6 augmentation) | Noise estimate recorded | **Pending (provisional estimate recorded, 2026-12-26)**: Session B `webcamB_20261226_02`, uncalibrated: precision STD 1.71°, RMS-S2S 0.79°, missing ratio 0.0154; `valid_for_phase6: true`. Not accepted: the WEBCAM_GAZE_NOISE.md §4.2 logged-distance condition fails (719–786 mm; physical about 594 mm, participant-measured, recorded separately). No calibration available; accuracy not measured. Usable provisionally for Phase 6 as a labelled reference point (§5) |
| 6 | Register `gaze_estimator/v1` with a model card | In the registry with its metrics | **Complete**: registered 2026-12-24 from `run2_clean_4ce317b` (`final_all_participants`, SHA-256 `0a5361b0…039d`), 16 of 16 checks passed, model card complete. **Activated 2026-12-26** (`active.json` `{"gaze_estimator": "v1"}`; rollback: restore `{}`). See §6 |

Status terms:
- **Complete:** the acceptance criterion is met.
- **Partly complete:** the code exists and is tested, but the acceptance criterion is not yet met.
- **Pending:** can proceed, but has not been done.
- **Blocked:** cannot proceed until another item is finished.

Test results quoted below come from 2026-12-24, with the real-data tests enabled: `MBA_REAL_DATA_TESTS=1 .venv/bin/python -m pytest -q -p no:cacheprovider <files>`.
- When the checklist was created, the full suite gave 716 passed, 0 skipped.
- After the §3c additions it gives **744 passed, 0 skipped**.
- After the §3d, §5 and §6 additions it gives **781 passed, 0 skipped** (without the real-data tests: 775 passed, 6 skipped). Ruff check passes; `ruff format --check` flags only the 3 files it flagged before (`gaze.py`, `test_gaze.py`, `test_matlab_gaze.py`).
- After the `long_closures` fix it gives **788 passed, 0 skipped** (without the real-data tests: 782 passed, 6 skipped); the new regression tests are in `test_webcam_features.py` (5), `test_webcam_gaze.py` (1) and `test_blink_validation.py` (1). Ruff unchanged.
- After the Task 6a and 5a compatibility tests it gives **798 passed, 0 skipped** (without the real-data tests: 792 passed, 6 skipped). Ruff unchanged.
- After the revised LOPO (Runs 1 and 2), the registry changes and the v1 registration, with the registry tests moved to an independent unevaluated-skeleton fixture (`ml/tests/fixtures/registry_skeleton/`), it gives **871 passed, 0 failed, 0 errors** (one sequential CPU-only run, 1 thread, 87 s, no thermal warning). Ruff check passes; `ruff format --check` flags only the same 3 files.
- **2026-12-26, after activating v1 (no code change):** **864 passed, 7 failed, 0 errors** (871 total; one sequential run, 1 CPU thread, no MPS, 86 s, no macOS thermal or performance warning, memory 73% free). All 7 failures are tests that assert the real registry has nothing active: `test_model_registry.py::test_nothing_is_active_and_checkpoints_are_git_ignored`, `::test_loading_without_activation_or_an_unevaluated_version_is_refused`, `::test_cli_is_read_only_on_the_real_registry`, `::test_real_v1_is_registered_with_complete_evidence_and_not_active`; `test_webcam_gaze.py::test_registry_refuses_without_activation_and_refuses_an_unevaluated_skeleton`, `::test_cli_refuses_without_an_evaluated_model`, `::test_cli_no_gaze_with_the_real_empty_registry`. Their expectations describe the pre-activation state; they were **not changed**, pending the owner's decision. No test opened the real camera (the CLI tests replace the capture with synthetic frames).
- **2026-12-26, after the registry-state test fix:** **879 passed, 0 failed, 0 skipped** (one sequential run, 1 CPU thread, no MPS, 86 s, no macOS thermal or performance warning, memory 72% free; ruff check passes). The 7 tests no longer depend on the real registry's activation state. They run on isolated temporary registries from `ml/tests/conftest.py` (`registry_in_state("empty" | "activated")`), built from `ml/tests/fixtures/registry_evaluated_v1/`, a frozen metadata copy of v1 with nothing active, plus a seeded random-weight checkpoint of the registered architecture (not the real weights). Activation in the fixture goes through `set_active`. Each "nothing active" assertion is kept, now on the empty registry, and each has a matching strict test of the activated state: active.json content, loading without a version, CLI `status`, the estimator source, and a CLI run reporting `registry:gaze_estimator/v1`. The real registry gets `test_real_registry_is_in_a_supported_and_valid_activation_state` (active.json is `{}` or `{"gaze_estimator": "v1"}`; an active version must be evaluated, loadable and have a complete card). Its read-only check is kept. The real `active.json` hash was unchanged across the run. 8 tests were added (871 → 879).
- After the guard-disagreement logging, the model-card generator and the stricter registration checks (§3f, §6) it gives **843 passed, 0 skipped, 0 failed** in one sequential run (1 CPU thread, CPU only, no MPS; 82 s; no macOS thermal warning before or after). The run without the real-data tests was not repeated, to limit load. Ruff check passes; `ruff format --check` flags only the same 3 files as before.

---

## 1. MPIIFaceGaze normalisation and preprocessing: **Complete**

| Criterion | Evidence |
|---|---|
| Visual check of normalised crops | V2 confirmed by the project owner on 2026-12-24. The original and normalised review sheets of all 15 participants (30 sheets) were reviewed. 7 dark tiles could not be judged and 4 could be judged for vertical direction only; both groups are recorded as such. Record: `data/metadata/verification/mpiifacegaze_v2_review.json`; [MPIIFACEGAZE_REVIEW_DECISIONS.md](MPIIFACEGAZE_REVIEW_DECISIONS.md) §2 V2. |
| Unit tests for the gaze vector to pitch/yaw conversion | `ml/tests/test_mpiifacegaze_prep.py`: `test_gaze_vector_is_gt_minus_fc`, `test_vectorized_angles_equal_the_existing_scalar_convention`, `test_known_angles`, `test_round_trips`, `test_zero_vector_is_rejected`. **9 passed** (including parametrised cases). |

Supporting work:
- **V1 normalisation settings approved** on 2026-12-24: 960 px focal length, 600 mm distance, 224 × 224 crop, no undistortion. 3 deviations and the uncertainties are recorded in `data/metadata/verification/mpiifacegaze_v1_signoff.json`.
- **Decisions V3–V9** recorded and pinned by SHA-256 ([MPIIFACEGAZE_REVIEW_DECISIONS.md](MPIIFACEGAZE_REVIEW_DECISIONS.md)). There are 1,025 exclusions, leaving 36,642 usable images.
- **Full crop set** generated on 2026-12-24 with the approved settings: `<data>/processed/eye/mpiifacegaze/p00–p14.npz` and `preprocess_meta.json` (SHA-256 `537d0bf1…8034`), 36,642 crops, 5.52 GB.
  - An independent check found no problems: every file hash matches the metadata; shapes and dtypes are correct; the image lists equal `labels.csv` minus the exclusions; and the labels match to float32 precision.
  - It found no blank crops. 26 crops have coverage below 0.8; they are reported and kept, as decided.
- **Tests** (prep, crop driver, decisions, gaze range): **137 passed**.

## 2. Train the gaze CNN (LOPO): **Complete (revised method)**

| Criterion | Evidence |
|---|---|
| Mean angular error per fold, plus mean ± SD, reported | **Met with the revised method.** Run 2: 15 folds, seed 13, mean angular error **9.49 ± 2.21°** (median 8.95 ± 2.26°), against a baseline of 11.28 ± 1.43°. The per-fold table is in [GAZE_FROZEN_HEAD_METHOD.md](GAZE_FROZEN_HEAD_METHOD.md) §R2.6 and in the v1 model card. |

**Revised method (approved 2026-12-24 to fit a zero-cost run on this laptop):**
- **Run 1** (frozen pooled features + MLP): 10.80 ± 2.02°, not clearly better than the baseline. Kept, not used.
- **Run 2** (frozen layer4 spatial maps + spatial head H1): passed all four conditions of the success rule fixed before the run:
  - 1.79° below the baseline;
  - 95% CI of the paired improvement [0.92, 2.66];
  - better than the baseline for 13 of 15 participants;
  - below Run 1.
- **Original Run 2** `<data>/runs/gaze_estimator_spatial_head/run2_lopo_seed13/` (made from uncommitted code) is kept unchanged.
- **Clean rerun** `<data>/runs/gaze_estimator_spatial_head/run2_clean_4ce317b/`:
  - made from commit `4ce317b` in a clean git worktree (`code.dirty: false`), with the same config (sha `e88afc6f…`), split and seed, and the re-verified maps cache;
  - LOPO 489.3 s on MPS, no thermal warning;
  - identical to the original bit for bit (every per-participant metric, best epochs and final weights);
  - the success rule re-evaluated: all four conditions pass.
- **Deviations from the approved plan** (frozen backbone, cached float16 maps, no augmentation, one seed, a different head and optimiser settings, a validation-only pilot) are listed in GAZE_FROZEN_HEAD_METHOD.md.

**The approved fine-tuning plan (below) has not been run**, and its 45-run LOPO remains 0 of 45.

What is in place for the approved plan:
- **Trainer:** `mba_ml.training.train_gaze`, with the approved config `ml/configs/gaze_resnet18.yaml` (SHA-256 of the config dict: `a40f2b20…ba3a`).
  - ResNet-18 pretrained on ImageNet, L1 loss, up to 20 epochs, early stopping after 3 epochs without improvement, batch size 64.
  - 15 folds (`data/splits/eye/mpiifacegaze_lopo.json`) × 3 seeds (13, 42, 2024) = 45 runs.
- **Metrics:** `mba_ml.evaluation.gaze_metrics`.
- **Gate:** passes since 2026-12-24 (V1 approved, V2 confirmed).
- **Tests:** `ml/tests/test_gaze_training.py`, **31 passed**.

What happened:
- Run `20261224T101247Z` was started on 2026-12-24 on the M4 MacBook Air's GPU (MPS).
- It was **stopped on the owner's instruction** after about 24 minutes, because of sustained heavy thermal pressure on the fanless laptop.
- **0 of 45 runs finished.** Run 1 (fold 0, seed 13) was interrupted mid-training. It has no result and no checkpoint, and it cannot be resumed.
- The run folder `<data>/runs/gaze_estimator/20261224T101247Z/` is kept unchanged. It is marked unusable in `STATUS_STOPPED.json`.

Remaining:
- A complete 45-run LOPO run with the approved configuration.
- A throughput measurement on the M4 put one epoch at about 4.6 min before thermal throttling. The full run would take about 1–2 days on this laptop.
- How and where to rerun is the owner's decision. Any change to the configuration (for example mixed precision or batch size) would change the methodology and needs approval.

## 3. Webcam inference: MediaPipe → normalisation → gaze, plus EAR blinks: **Complete (2026-12-26)**

| Criterion | Evidence |
|---|---|
| Works on a test recording of a team member | **Met (2026-12-26).** Gaze: Session B `webcamB_20261226_02` (§3g), live, registered and active v1, face-detected ratio **0.9995** (2,044 / 2,045). History (2026-12-24): met for face detection and EAR blinks; not met for gaze. Session A (`webcamA_20261224_02`, 2026-12-24, live, `--no-gaze`) passed every acceptance metric (§3e). The gaze stage needs a trained, registered model (tasks 2 and 6) and Session B. |
| The face-detected ratio is reported | **Met:** 0.9901 over 8,318 live frames (§3e). |

### 3a. MediaPipe → MPIIFaceGaze mapping safeguards: **implemented and tested**

Described in [WEBCAM_GAZE_PIPELINE.md](WEBCAM_GAZE_PIPELINE.md) §2–§2.3:

| Safeguard | Where | Tests |
|---|---|---|
| Anatomical 6-point mapping (MediaPipe 33, 133, 362, 263, 61, 291), not assumed equivalent | §2; `face_landmarks.py` | `test_mapping_constants`, `test_to_pixels_and_six_points` |
| Per-frame checks: finite and inside the image, outer eye corners at least 40 px apart, mirrored input rejected, dataset V8 landmark-order rule (severe rejects the frame) | §2, `check_six_points` | `test_check_six_points` |
| Model file pinned by SHA-256 (`64184e22…c9ff`, verified on disk on 2026-12-24); the measurement tool refuses unpinned files | §2.1 | `test_pinned_model_constants`, `test_file_digests`, `test_mapping_cli_uses_image_mode_and_refuses_an_unpinned_model` |
| Still images and verification use IMAGE mode only; the mapping report refuses tracking or undeclared detectors | §2.3 | `test_landmarker_running_mode_must_be_image_or_video`, `test_mapping_validation_refuses_a_tracking_or_undeclared_detector`, real-model `test_real_image_mode_carries_no_state_between_unrelated_images` |
| Stale-tracking guard for webcam frames (`GuardedFaceLandmarker`), with each documented limitation demonstrated by a test | §2.3 | `test_guard_*` (6 tests), `test_limitation_*` (4 tests) |
| Offline mapping measurement on 600 MPIIFaceGaze images: 596 / 600 usable, 0 V8 ordering problems; offsets and crop-alignment effect recorded | §2.2; `data/metadata/verification/mediapipe_mpii_mapping.json` (SHA-256 `b1ed5955…7c3b`) | `test_mapping_validation_report_on_a_synthetic_participant`, `test_committed_mapping_record` |

Mapping-safeguard tests, selected by name in `ml/tests/test_webcam_features.py`: **23 passed**, including the real-model test (not skipped).

The mapping's status remains **provisional** (§2.2): it is accepted for webcam inference pending the CNN comparison, calibration and a check of gaze on live webcam input. Remaining items:
- **Done for face detection (Session A, §3e):** the mapping ran live on a team member (face found in 99.0% of frames; 9 frames rejected as invalid landmarks). **Pending:** tuning the guard's 0.15 and 0.5 eye-span thresholds. Session A logged only the guard's flags; from 2026-12-24 `frames.csv` also records the measured disagreement (§3f), so a later consented session can supply the data. Thresholds stay unchanged until then.
- **Pending:** physical camera calibration. The tooling is implemented and tested on synthetic data only, and no camera has been calibrated ([WEBCAM_CALIBRATION.md](WEBCAM_CALIBRATION.md)). Until then the pipeline assumes a 60° field of view.
- **Blocked until a trained model exists:** the effect of the mapping offsets on gaze accuracy, measured by feeding the CNN crops made from MediaPipe points and from annotated points (§2.2).

### 3b. Rest of the pipeline: implemented and tested without a camera

- **Head pose and face centre** from 6 points (§3).
- **Gaze CNN interface** (§4). The CLI refuses the registry's unevaluated skeleton: real-data test `test_real_registry_refuses_the_unevaluated_skeleton`, passed.
- **EAR and causal blink detection** (§5; `blink.py`): EAR and blink tests in `ml/tests/test_webcam_features.py` **6 passed**. The 0.2 EAR threshold passed the cued-blink acceptance in live Session A (§3e) but looks marginal for that participant (median EAR 0.245); it is unchanged.
- **Uniform-grid sampling, causal features, per-frame statuses and quality report** (§6).
- **Calibration input** (`--calibration`, §7).
- **Tests:** `test_webcam_gaze.py`, `test_webcam_features.py` and `test_camera_calibration.py` together: 102 passed at checklist creation; 113 passed after the §3c additions; **120 passed** after the §3d additions.

### 3c. Test-session tooling (added 2026-12-24; built camera-free, then used live in Session A, §3e)

| Item | Evidence |
|---|---|
| Test-session protocol: consent, setup, fixed script `mba-webcam-test/1` (SHA-256 `06749faa…4fe53`), procedure, data retention, acceptance thresholds fixed in advance | [WEBCAM_TEST_SESSION_PROTOCOL.md](WEBCAM_TEST_SESSION_PROTOCOL.md). Status: Session A **run and passed** on 2026-12-24 (§3e); Session B not run. |
| `--no-gaze` mode of `webcam_gaze` (explicit opt-in): detection, tracking guard, head pose, EAR, blinks and quality report with no gaze model; gaze fields empty; the report states `"gaze_model_used": false`; the default behaviour is unchanged | [WEBCAM_GAZE_PIPELINE.md](WEBCAM_GAZE_PIPELINE.md) §6.1. 11 new tests in `ml/tests/test_webcam_gaze.py` (`test_no_gaze_*`, `test_cli_no_gaze_*`, `test_default_report_is_unchanged_by_the_no_gaze_mode`, `test_normalisation_must_match_the_gaze_model`, `test_cli_video_file_has_no_clock_origin`): **11 passed**. The real-registry test shows the default still refuses (exit 3) while `--no-gaze` runs. The existing 24 tests in that file pass unchanged. |
| Cued-blink logger and scorer (`ml/src/mba_ml/features/eye/blink_validation.py`): terminal prompts with logged times, no camera; scoring of cued-blink recall, long closures, hold-open windows and per-segment face-detected ratio against the fixed thresholds | `ml/tests/test_blink_validation.py`, on synthetic EAR series run through the real `blink_features`, with fake clocks: **17 passed**. A test checks that the thresholds in code match the protocol's §6. |

These tests use synthetic data only. When this tooling was added no camera had been opened; it was later used live in Session A (§3e), which is the only real-camera validation so far and covers face detection and blinks, not gaze. Blink precision is not measurable with this design: spontaneous blinks have no reference because no footage is kept. The protocol says so.

### 3d. Calibration and session preparation (added 2026-12-24; camera-free)

| Item | Evidence |
|---|---|
| Printable board generator: `camera_calibration board` writes a PNG with its DPI recorded, refuses to overwrite, reports the exact square size at 100%, the print size, whether it fits A4 and US Letter landscape, and a detection self-check. 9 × 6 corners at 20 mm fits both; 25 mm does not fit A4 landscape | [WEBCAM_CALIBRATION.md](WEBCAM_CALIBRATION.md) §2. Tests `test_rendered_board_has_the_stated_physical_size_and_is_detectable`, `test_write_board_records_dpi_and_never_overwrites` |
| Holdout validation (advisory): every fifth view is held out, the rest recalibrated, held-out boards posed with `solvePnP`; `warn` on held-out median RMS above max(2 × full RMS, 0.5 px) or an intrinsic moving more than 2%; `not_assessable` below 10 views. It never changes the main verdict | [WEBCAM_CALIBRATION.md](WEBCAM_CALIBRATION.md) §4. Tests `test_holdout_validation_passes_on_consistent_views`, `test_holdout_validation_flags_a_bad_held_out_view`, `test_holdout_validation_needs_enough_views`, `test_calibration_report_includes_the_advisory_holdout` |
| Pre- and post-capture checklist for calibration | [WEBCAM_CALIBRATION.md](WEBCAM_CALIBRATION.md) §4.1 |
| Face-centre position per frame (`face_center_x/y/z_mm`, from the PnP pose) in `frames.csv` | [WEBCAM_GAZE_PIPELINE.md](WEBCAM_GAZE_PIPELINE.md) §3. Test `test_face_centre_columns_hold_the_pose_face_centre` |
| Sessions A (`--no-gaze`, cued blinks) and B (registered model, fixation targets) defined, each with its measurements, pass rule and the Task 3 items it closes | [WEBCAM_TEST_SESSION_PROTOCOL.md](WEBCAM_TEST_SESSION_PROTOCOL.md) §9 |

Tests: `test_camera_calibration.py` **42 passed**; `test_webcam_gaze.py` **36 passed**. All on synthetic data or rendered images. **No board has been printed and no calibration made**; the camera has been used only for Session A (§3e), uncalibrated.

What remains for Task 3, all needing the owner's separate explicit approval to use the camera:
1. Optionally, a physical calibration (WEBCAM_CALIBRATION.md §4.1).
2. ~~Session A~~: **done 2026-12-24, passed (§3e)**. It closed "works on a test recording" for face and blinks, and "the face-detected ratio is reported".
3. Session B, after Tasks 2 and 6: gaze on webcam input and the CNN comparison of the mapping.

**Session A attempt, 2026-12-24 (`webcamA_20261224_01`): did not start.** Approved by the owner; participant consent recorded in `consent.txt`. The pipeline (`--no-gaze`) could not open the camera: macOS did not authorise camera capture for the process (OpenCV: "not authorized to capture video"; `OSError: cannot open video source 0`). **No frame was captured** and no `frames.csv`, `features.csv` or `quality.json` exists. No result. The next attempt uses a new session ID, as the protocol requires.

### 3f. Tracking-guard disagreement logging (added 2026-12-24; camera-free)

| Item | Evidence |
|---|---|
| `GuardedFaceLandmarker.last_disagreement_rel` and `frames.csv` → `guard_disagreement_rel`: on frames where a check compared two valid six-point sets, the largest distance between corresponding tracked and independent IMAGE-mode points, in units of the independent result's outer-eye-corner span; empty (NaN) when no check was due, either side had no face, or either side's points were unusable. Recorded on the row whatever the frame's final status. The quality report adds `guard_disagreement_rel` (`n_compared`, median, p95, max; null without a guard) | [WEBCAM_GAZE_PIPELINE.md](WEBCAM_GAZE_PIPELINE.md) §2.3, §6. Tests in `test_webcam_features.py` (agreement, correction, no face on either side, invalid landmarks on either side, values after a tracker reset, and the decision still following the approved 0.15 threshold at 0.1499/0.1501): **11 passed**. Tests in `test_webcam_gaze.py`: values on the checked frames of a pipeline run and in the report, no values (never zeros) without a guard, the value kept on an `invalid_landmarks` row, and older tables without the column still reported: **4 passed** (2 new, 2 extended) |
| Decisions and thresholds unchanged | `TrackingGuardConfig` defaults (0.15, 0.5, every 15 frames) untouched; the column is logged only |
| Backward compatible | The column is appended last; readers use column names. Session A's files lack it and are unchanged; no values were reconstructed. `gaze_noise.measure` reads pipeline output with the new column (`test_gaze_noise_pipeline.py`, 4 passed in the full run) |

No camera was used. The thresholds can be reviewed once a later consented session has logged these values.

### 3g. Session B, 2026-12-26: gaze on live webcam video

Full record: [WEBCAM_SESSION_B_REPORT.md](WEBCAM_SESSION_B_REPORT.md). One consenting team member wearing glasses; MacBook Air built-in camera at 1280×720; model loaded through `active.json` (`registry:gaze_estimator/v1`); **no calibration** (no printed board available; `calibration: null`, assumed 60° FOV, which the protocol allows as a recorded limitation); fixation script `mba-gaze-noise/1`, completed.

| Session | Use | Key numbers |
|---|---|---|
| `webcamB_20261226_02` | **Evidence** | 2,045 frames, 29.76 fps; face-detected ratio 0.9995; gaze valid 0.9702; all gaze finite; no `pose_failed`, no detector errors; 21 `invalid_landmarks`, 39 `eyes_closed`, 1 `no_face`. Mean gaze per target follows the grid (Spearman u vs yaw 0.826, v vs pitch −0.761; diagnostic, not accuracy) |
| `webcamB_20261226_01` | History only | Stopped 99 s late (the background launch ignored SIGINT; recovered by restoring the handler with a debugger after the presenter ended), and logged distance 859–890 mm. Face-detected ratio 0.9779 over the whole capture. Kept unchanged |

Not done: the CNN comparison of the MediaPipe mapping (WEBCAM_GAZE_PIPELINE.md §2.2; optional, no recording needed), calibration, and tuning of the guard thresholds. The mapping stays **provisional**.

### 3e. Session A result, 2026-12-24 (`webcamA_20261224_02`): **pass**

Live run on a consenting team member (no eyewear) on the MacBook's built-in camera at 1280×720, with `--no-gaze`, no calibration (assumed 60° FOV) and script `mba-webcam-test/1` (hash `06749faa…4fe53` in the cue log; 37 prompts; `completed: true`). The camera opened after Camera permission was granted to VS Code. No gaze model was loaded and no registry was read (`gaze_model_used: false`; every gaze column is empty). Outputs: `<data>/processed/eye/webcam/webcamA_20261224_02/` (`frames.csv`, `features.csv`, `quality.json`, `cues.json`, `score.json`, `consent.txt`). No video or images were saved. SHA-256: `quality.json` `733bb068…9947ad79`, `score.json` `3451f3b5…50c5b759`, `cues.json` `4181747f…951ed5ac`.

| Acceptance metric (protocol §6) | Threshold | Result | Verdict |
|---|---|---|---|
| Face-detected ratio, neutral segments (lower of the two) | ≥ 0.95 | 0.9955 (`neutral_1` 0.9955, `neutral_2` 1.0) | pass |
| Cued-blink recall | ≥ 0.8 | 0.9 (9 of 10; missed cue at 184.08 s) | pass |
| Long closures detected | ≥ 2 | 3 of 3 | pass |
| Long closures reported as blinks | ≤ 0 | 0 | pass |
| Blinks in hold-open windows | ≤ 2 | 0 (13.5 s scored) | pass |
| **Overall** | | | **pass** |

Reported without a threshold:
- **Duration:** 278.6 s captured (8,318 frames at 29.85 fps effective), with the 206.8 s script from 69.6 s to 276.4 s. 20 frame gaps above 0.05 s (longest 0.53 s); 125 of 8,360 grid slots empty.
- **Face detection:** 0.9901 overall (82 `no_face` frames); `head_turns` 0.9195; the other segments 0.9955–1.0.
- **Frame statuses:** 6,739 `landmarks_ok`, 1,488 `eyes_closed`, 82 `no_face`, 9 `invalid_landmarks` (8 flagged `landmark_order_severe`), 1 flagged `face_too_small`. No `pose_failed`, `implausible_distance` or detector errors.
- **Tracking guard:** 636 checks: 549 `tracking_verified`, 5 `stale_tracking_corrected`, 3 `tracking_unconfirmed`, 8 tracker resets.
- **Head pose:** reprojection RMS median 2.26 px (p95 3.07 px). Face distance median 932 mm (p05 813, p95 1,152), using the assumed FOV.
- **Blinks:** 73 in the whole capture (15.7 per minute); 64 outside every scored window, unscored by design.
- **Long closures:** 23 episodes of closure longer than 500 ms: 3 are the cued closures; 5 fall in the "relax" periods after each hold-open window (none inside a scored window); the other 15 are in setup before the script (2), `neutral_1` (4), `head_turns` (4), `cued_blinks` (2) and `neutral_2` (3).

Limitations and findings (no thresholds were changed after scoring):
- One participant, one camera, one session. This shows the pipeline works live, not how well it works across people.
- **Blink precision is not measured** (no footage, by design). The 20 non-cued long closures cannot be checked: they may be real (eyes closed, or lids lowered while reading the prompts below the camera, or looking down in the head turns) or EAR false closures. EAR median 0.245 (25th percentile 0.217) sits close to the 0.2 threshold, so the threshold looks marginal for this participant and setup. It stays untuned until more sessions exist.
- **Face distance** (median 932 mm) is above the protocol's 50–70 cm. Either the participant sat further back, or the assumed 60° FOV is wrong for this camera; without a calibration the two cannot be told apart.
- **Reporting issue found and fixed (2026-12-24, after this session):** this session's `quality.json` → `long_closures` (478) is the number of 30 Hz slots flagged `long_closure`, not the number of closures. The scorer always counted closures. From now on `quality.json` reports `long_closures` as distinct continuous closures (`blink.count_long_closures`, the onset rule the scorer also uses through `blink.event_onsets`) and the slot count separately as `long_closure_slots`. The stored session files were not rerun or changed (hashes above unchanged). Recounting the stored `features.csv` with the fixed function gives **23 closures over 478 slots**, and re-scoring it into a scratch file reproduces `score.json` byte for byte. The acceptance results are unaffected.
- `interrupted: true` in `quality.json` is expected: the pipeline was stopped with SIGINT after the cue log was written.
- This closes the face and blink part of Task 3 only. The real-webcam check of the gaze stage, the CNN comparison of the MediaPipe mapping and the tuning of the guard thresholds remain.

## 4. Gaze feature builder (velocity, dispersion, shift events, approximate I-VT): **Complete**

| Criterion | Evidence |
|---|---|
| Unit tests on synthetic signals with known answers | `ml/tests/test_causal_gaze.py`: **201 passed** (35 test functions with parametrised cases). |

What the tests cover:
- **Velocity:** `test_backward_velocity_uses_60_hz_and_the_previous_sample`, `test_pitch_yaw_velocity_and_speed`.
- **Dispersion and trailing statistics:** `test_trailing_stats_match_a_direct_calculation`.
- **I-VT fixations:** `test_constant_gaze_is_one_fixation_confirmed_after_100_ms`, `test_minimum_fixation_duration_boundary`.
- **Shift events:** `test_threshold_boundary_is_a_shift`, `test_known_event_counts_in_trailing_windows`.
- **Causality and missing data:** `test_future_samples_do_not_change_past_features`, `test_events_use_no_future_samples`, `test_missing_samples_are_never_filled`.

Implementation: `ml/src/mba_ml/features/eye/causal_gaze.py`. It is strictly causal: speed, trailing dispersion, I-VT at 30°/s with a 100 ms minimum fixation, and shift onsets. The webcam pipeline uses it with column order `pitch_yaw` ([WEBCAM_GAZE_PIPELINE.md](WEBCAM_GAZE_PIPELINE.md) §6).

## 5. Measure webcam gaze noise (for the Phase 6 augmentation): **Pending (provisional, uncalibrated estimate recorded)**

| Criterion | Evidence |
|---|---|
| Noise estimate recorded | **Recorded 2026-12-26; task not marked complete.** `~/mba-data/processed/eye/webcam/webcamB_20261226_02/noise.json` (SHA-256 `45bd07b8…046e`): 17 of 18 fixations valid (≥ 12 required), `usable: true`, `valid_for_phase6: true`, registered model, target log complete. Precision STD **1.7051°** (pitch 1.0401°, yaw 1.2747°); RMS-S2S **0.7949°** (pitch 0.5336°, yaw 0.6182°); lag-1 pitch 0.8543, yaw 0.8642; missing ratio **0.0154**; mean gap **0.1389 s**; effective frame rate 29.958 fps. Accuracy **not measured** (no screen geometry). **Open condition:** WEBCAM_GAZE_NOISE.md §4.2 requires the logged PnP face distance to stay in 50–70 cm. It was 718.7–785.8 mm in every fixation window, uncalibrated, while the participant measured about 594 mm (two A4 lengths). To close: a calibrated Session B, or a written decision by the project owner on how the condition applies to uncalibrated sessions. Thresholds unchanged. WEBCAM_GAZE_NOISE.md §9. |

What is in place (2026-12-24, camera-free):
- **Method fixed before any data:** [WEBCAM_GAZE_NOISE.md](WEBCAM_GAZE_NOISE.md). Precision in each fixation (RMS-S2S and STD, per axis and combined, lag-1 autocorrelation), data loss and gap lengths, effective frame rate, and an optional approximate accuracy from measured screen geometry. Fixed 18-target script (`mba-gaze-noise/1`, 59 s), settle window, rejection rules (valid frames, samples, head movement from the face centre) and a usability rule of at least 12 of 18 valid fixations.
- **Tool:** `ml/src/mba_ml/features/eye/gaze_noise.py`: `schedule`, `present` (screen dots only, no camera; never run) and `measure`. `measure` refuses a `--no-gaze` session and a model that is not from the registry, and marks a report `valid_for_phase6` only for a usable, complete session with a registered model.
- **Phase 6 noise model:** per-axis AR(1) noise plus two-state Markov gaps, with causal resampling (`degrade_gaze`), parameterised from the report's `augmentation_parameters`.
- **Tests:** `ml/tests/test_gaze_noise.py` **16 passed**, on synthetic series with known noise, bias, gaps and head motion. These are not measurements.
- **Pipeline compatibility (Task 5a, 2026-12-24):** `ml/tests/test_gaze_noise_pipeline.py` **4 passed**. The real `webcam_gaze` CLI writes a 60 s session from a scripted face and a random-weight ResNet-18 (capture and MediaPipe replaced in-process; `cv2.VideoCapture` made to fail, so no camera can open), and `measure` reads it back. Checked: the column names and float dtypes after the CSV round trip, NaN for gaze and face position on non-`ok` frames, no-face, eyes-closed and dropped frames inside fixation windows (one target lost: rejected; brief losses: kept with a reduced valid fraction), the live clock alignment, strict-JSON output with no NaN, the CLI refusing an unregistered model, `--no-gaze` sessions refused, and the measured parameters driving `degrade_gaze`. No code change was needed. A documentation error was corrected: WEBCAM_GAZE_NOISE.md named the gaze columns `gaze_pitch_deg`/`gaze_yaw_deg`; the real columns are `pitch_cam_deg`/`yaw_cam_deg`. The default (gaze) `quality.json` has no `gaze_model_used` key by design; `measure` refuses only an explicit `false`.

**Calibration not available (owner, 2026-12-26).** The owner cannot print the board, and printed-board calibration is skipped. No camera rerun is planned. The calibrated-rerun workflow stays documented in WEBCAM_CALIBRATION.md §2–§4 and is not scheduled. Sessions 01 and 02 are unchanged; neither is counted as compliant with §4.2.

**Printer-free closer-seating attempt (2026-12-26, owner-approved camera use).** Session 02 suggested the logged distance runs about 1.22 × the physical distance, so seating at about 50.7 cm (one A4 long edge plus one short edge) was predicted to put both the physical and the logged distance within 50–70 cm. A 5 s `--no-gaze --max-frames 150` distance check (numbers only, operator scratch folder, not a session) logged a median of **976.7 mm** (p05 969.3, p95 1,117.6; face in 149 of 150 frames), far outside the range and against the prediction. The likely cause is that the participant was not yet in position when the check started, but that is unconfirmed. Session `webcamB_20261226_03` was **not** recorded. The owner then froze Phase 4 with Task 5 pending.

**Distance, reported separately:** pipeline estimate (logged PnP, uncalibrated) 718.7–785.8 mm; physical distance measured by the participant with two A4 sheets about 594 mm. Only the logged value is the protocol's measure.

**Provisional use for Phase 6 (decided 2026-12-26 from the existing rules; no criterion changed).**
- `noise.json` of session 02 meets WEBCAM_GAZE_NOISE.md's Phase 6 rule (§5: usable, target log complete, registered model), so `valid_for_phase6: true` stands.
- The distance condition (WEBCAM_GAZE_NOISE.md §4.2) is not part of that rule. Its failure therefore blocks **formal Task 5 acceptance**, not the use of the parameters as a **provisional reference point**.
- Phase 6's gaze-degradation experiment is a sensitivity analysis over a range of noise levels (DEVELOPMENT_ROADMAP.md Phase 6), not a claim of webcam transfer. Session 02's parameters (`sd_deg` pitch 1.0401 / yaw 1.2747, `ar1_phi` 0.8543 / 0.8642, `effective_fps` 29.958, `missing_ratio` 0.0154, `mean_gap_s` 0.1389) may mark one point on that range, labelled **"provisional, uncalibrated, one participant with glasses, 17 fixations"**.
- Do not use them as the only noise level or as a validated webcam noise model. Apply the larger SD to both axes while the Multi-TPC axis order is unresolved (I-4).
- Not quantified: how much the uncalibrated camera model (assumed 60° FOV; logged distance about 1.22 × the physical distance) changes these precision values. Within-fixation spread is a relative measure and is expected to be less sensitive than accuracy, but that has not been measured.

History: blocked by (updated 2026-12-24 after registration; activation and Session B done 2026-12-26):
- tasks 2 and 6: **done** (v1 registered);
- activation of v1, which Session B requires and which needs the owner's approval;
- Session B (WEBCAM_TEST_SESSION_PROTOCOL.md §9), which needs consent and the owner's separate explicit approval to use the camera.

A calibrated camera is recommended before measuring ([WEBCAM_GAZE_PIPELINE.md](WEBCAM_GAZE_PIPELINE.md) §7).

## 6. Register `gaze_estimator/v1` with a model card: **Complete (activated 2026-12-26)**

**Activation (2026-12-26, owner-approved for Tasks 3 and 5):** `ModelRegistry.set_active` set `model_registry/active.json` to `{"gaze_estimator": "v1"}`. Before that, the checkpoint SHA-256 matched `metrics.json`, `registration_evidence` passed 16 of 16 checks, and `registry status` showed v1 evaluated, loadable, no card problems. `GazeEstimator.from_registry()` with no version loads `registry:gaze_estimator/v1` (`FrozenSpatialGazeModel`; 130 tensors identical to `model.pt`). There is no deactivate command. **Rollback:** restore `active.json` to `{}`.

| Criterion | Evidence |
|---|---|
| In the registry with its metrics | **Met (2026-12-24, owner-approved).** `gaze_estimator/v1` was registered by `register_gaze_estimator` from run `run2_clean_4ce317b` (commit `4ce317b`, clean) with `weights_selection: final_all_participants`. The weights are the final head on all 15 participants, 9 epochs, seed 13, and are expected to match the LOPO result of 9.49 ± 2.21°. `model.pt` SHA-256 `0a5361b0cdce9d859e567d27b0956b2cdc061c46d85205c58e0951e914b9039d`, identical to the run's file. 16 of 16 registration checks passed, including "run made from committed code" and the re-check on the registered file. The registered model loads through `GazeEstimator.from_registry` and matches the run's export exactly on 48 real crops. `MODEL_CARD.md` was generated from `metrics.json`; its method text was corrected by hand, and the success rule, provenance and limitations were added. `model_card_problems` is empty. **`active.json` stays `{}`**: activation needs separate approval. |

Registry changes made for the revised model: the registry now builds architectures from the config (`build_registered_model`). It reads Run 2 provenance through `run_provenance`, which accepts the crop-metadata hash only through the maps metadata file whose sha256 the run recorded. No check was removed or loosened. The registry tests now register into a frozen copy of the unevaluated v1 skeleton (`ml/tests/fixtures/registry_skeleton/`, from commit `4ce317b`) instead of the live registry. Two tests check the real registered v1.

History before registration (kept for the record):

What is in place:
- **Registration path:** `mba_ml.inference.registry.register_gaze_estimator`, which writes metrics only from a completed LOPO run.
- **Evidence checks (2026-12-24):** `registration_evidence` writes nothing and lists 17 checks (16 until the secondary-metrics check was added later on 2026-12-24): run complete; all 15 folds × 3 seeds present once; finite metrics; the secondary metrics present in every run; `aggregate.json` (model, model median and baseline) equal to a recomputation from `results.jsonl`; baseline present; crops identical to those the run used and made with the approved V1 settings; V1/V2 gate; image size; split and exclusions unchanged; committed code; checkpoint loads and matches the run config; a recorded deployed-weights decision; a fold checkpoint from this run. Registration refuses on any failure and never activates. [GAZE_MODEL_REGISTRATION.md](GAZE_MODEL_REGISTRATION.md).
- **Activation rule:** `set_active` also refuses while the model card has placeholders or does not state the weights' SHA-256.
- **Read-only CLI:** `python -m mba_ml.inference.registry status | check`. `status` on the real registry shows `active.json` `{}` and v1 `not_evaluated`, not loadable.
- **Model card corrected:** the outdated "training is blocked until V1 is approved" text and the "V1, provisional" normalisation in `MODEL_CARD.md` and the `metrics.json` note were updated to the 2026-12-24 state, and the deployed-weights options were added. `status` stays `not_evaluated`; `metrics`, `evaluation` and `weights` stay null; the result placeholders stay.
- **Tests:** `ml/tests/test_model_registry.py` **23 passed** (synthetic 45-run LOPO runs with random weights, each tampering case refused, the CLI shown read-only on the real registry); real-data `test_real_registry_refuses_the_unevaluated_skeleton` passed.
- **Secondary metrics and model-card generator (2026-12-24):** registration now also stores `metrics.secondary` (median angular error, pitch and yaw MAE for model and baseline, and the flagged V4/V6b images), aggregated with `aggregate_lopo` from the verified `results.jsonl`, as MODEL_EVALUATION_PLAN.md §2 requires; the trainer and its output are unchanged. `mba_ml.inference.model_card` validates `metrics.json` and generates the card from it (GAZE_MODEL_REGISTRATION.md §4): numbers only from `metrics.json`, a missing metric written as "not recorded in metrics.json", a `not_evaluated` card left as the template, deterministic output, never written over an existing file or into the registry. `ml/tests/test_model_card.py` **29 passed** (valid, missing, malformed, inconsistent and unevaluated metrics; template anchors; no overwrite; CLI), on temporary synthetic registry copies; the committed skeleton was only read. `test_model_registry.py` now **25 passed** (2 new tamper cases).
- **Trainer compatibility (Task 6a, 2026-12-24):** `ml/tests/test_registration_compatibility.py` **6 passed** (7 after adding the secondary-metrics case; the real trainer's output also passes the stricter aggregate check). The actual trainer (`run_lopo`, real ResNet-18 builder, crop loader and checkpoint writer) runs on tiny synthetic 224 px crops (4 participants × 6 images, 1 epoch, 1 seed, no pretrained weights, CPU, a temporary split; the approved YAML is not read or changed). All 16 checks are then run on its output: all pass except "run made from committed code", which correctly fails while the working tree is uncommitted and passes when explicitly accepted. Also checked: the evidence hashes equal the trainer's files, every fold checkpoint and an outside "final model" file are accepted with the matching weights selection, the CLI `check`, tampering after the run caught, and the production registry unchanged. A checkpoint saved from MPS tensors (as in production) loads with the registry's CPU loader. **No compatibility issue was found and no code change was needed.** Consequence for production: commit the code before the LOPO run starts, or registration needs an explicit override.

Blocked by:
- task 2 (a complete, evaluated LOPO run);
- the owner's deployed-weights decision (GAZE_MODEL_REGISTRATION.md §3);
- approval to register, then separately to activate.

---

## Readiness after the independent preparation (2026-12-24)

| Task | Already complete | Independent work remaining | Blocked by Task 2 | Current status |
|---|---|---|---|---|
| 3 Webcam inference | Pipeline, mapping safeguards, tracking guard with disagreement logging, `--no-gaze`, calibration tooling, test-session tooling, Session A live pass (face-detected ratio 0.9901; recall 0.9; long closures 3/3; 0 false blinks) | None core. Optional: a tool to compare CNN crops from MediaPipe and annotated points (runs only with a CNN); an exploratory EAR-threshold sensitivity look at Session A | Session B (gaze on live webcam input); the CNN comparison of the mapping | **Partly complete** |
| 5 Webcam gaze noise | Method fixed in advance, `gaze_noise` tool, Phase 6 noise model, synthetic tests, pipeline-output integration test | None in code. Physical: measure the screen (width, height, lens to screen top) with a ruler; optional on-screen dry run of `present` (no camera) | The noise estimate (needs a registered model, then Session B) | **Blocked** |
| 6 Register with a model card | 17 evidence checks, secondary metrics, activation rule, read-only CLI, model-card generator, real-trainer compatibility test | None in code. A decision: which weights to deploy | Registration, metrics, generated card, activation | **Blocked** |

Acceptance criteria still unmet: Task 3 "works on a test recording of a team member" for the gaze stage (face and blinks met); Task 5 "noise estimate recorded"; Task 6 "in the registry with its metrics". The Phase 4 gate is not met.

Production LOPO is technically ready once the code is committed (a run from uncommitted code fails the registration check unless explicitly accepted): crops generated and verified, gate passing, approved configuration unchanged (config hash `a40f2b20…`), trainer output verified against every registration check. Where and how it runs (about 1–2 days on this fanless laptop, which throttled the first attempt) is the owner's decision.

## Gate check

Status on 2026-12-26:

| Gate component | Status |
|---|---|
| Evaluated gaze model | **Met**: v1 registered with LOPO metrics (9.49 ± 2.21°) and active |
| Working eye pipeline on real webcam video | **Met, uncalibrated**: face, blinks (Session A) and gaze (Session B) work live on a team member |
| All six Phase 4 tasks | **5 of 6**: Task 5 pending (provisional uncalibrated estimate; logged-distance condition not met; no calibration available) (§5) |

History (2026-12-24): evaluated gaze model not met; webcam pipeline partly met (face and blinks only).

**Phase 5 (speech) relative to the pending Task 5 (2026-12-26).** No Phase 5 task needs gaze, webcam noise or any Phase 4 output: audio I/O, features, the RAVDESS emotion model, laptop-mic inference and `speech_emotion/v1`. The webcam noise is used only by Phase 6's gaze-degradation experiment, so it is technically independent. Procedurally, the roadmap requires a review gate and team approval before the next phase starts, and allows Phases 4 and 5 to partly overlap (DEVELOPMENT_ROADMAP.md, introduction). Starting Phase 5 therefore needs the owner's or team's approval of this Phase 4 review with Task 5 recorded as pending. Phase 5 has not been started.

## Change log

| Date | Change |
|---|---|
| 2026-12-24 | Checklist created from DEVELOPMENT_ROADMAP.md Phase 4 and the existing documentation and test evidence. No decision, dataset, crop, configuration, run folder or registry entry was changed. |
| 2026-12-24 | Task 3: added the test-session protocol, the `--no-gaze` mode and the cued-blink logger and scorer (§3c), tested on synthetic data only. Task 3 stays **partly complete**; no camera was used. No decision, dataset, crop, configuration, run folder or registry entry was changed. |
| 2026-12-24 | Tasks 3, 5 and 6 taken as far as possible without a camera or a trained model. Task 3: board generator, holdout check, calibration checklist, face-centre columns, Sessions A/B (§3d). Task 5: noise method and tool. Task 6: registration evidence checks, activation rule, read-only CLI, model card wording corrected. Statuses unchanged: 3 partly complete, 5 and 6 blocked. No camera used; LOPO not restarted; no decision, dataset, label, exclusion, split, crop, configuration or run folder changed; `active.json` stays `{}`. |
| 2026-12-24 | Session A attempt `webcamA_20261224_01` failed before capture (camera not authorised by macOS for the process). No data; Task 3 stays **partly complete**. |
| 2026-12-24 | Session A `webcamA_20261224_02` run live and scored: overall **pass** (face-detected ratio 0.9901; neutral 0.9955; cued-blink recall 0.9; long closures 3/3, none reported as blinks; 0 blinks in hold-open windows) (§3e). Task 3 stays **partly complete** (gaze stage pending). No calibration, Session B, LOPO or registry access. |
| 2026-12-24 | Fixed the `long_closures` count in `quality.json`: it now counts distinct continuous closures with the scorer's onset rule, and the slot count moves to `long_closure_slots`. Regression tests added. Session A files unchanged; recount 23 closures (478 slots); re-score identical. No camera, training, calibration or registry access. |
| 2026-12-24 | Task 6a: trainer-to-registration compatibility smoke test (6 tests; no issue found). Task 5a: pipeline-to-noise-measurement integration test (4 tests; no code issue; WEBCAM_GAZE_NOISE.md column names corrected). GAZE_MODEL_REGISTRATION.md §6 gains the commit-before-training step. No production training, camera, calibration, registration or activation. |
| 2026-12-24 | Revised compute-reduced method approved. Run 1 (pooled features) failed to clearly beat the baseline. Run 2 (layer4 spatial maps, validation-only pilot, success rule fixed in advance) passed: 9.49 ± 2.21° against a baseline of 11.28 ± 1.43° (§2). The approved config is unchanged. |
| 2026-12-24 | Phase 4 commit `4ce317b` (69 files; Phase 3 Multi-TPC work excluded). Clean rerun `run2_clean_4ce317b` from that commit was identical bit for bit, and all success conditions pass. Registry checks 16 of 16. |
| 2026-12-24 | `gaze_estimator/v1` registered from `run2_clean_4ce317b` (`final_all_participants`, SHA-256 `0a5361b0…`), model card completed, **not activated**. 49 registry and model-card tests moved to an independent skeleton fixture, plus 2 tests on the real v1. 871 tests passed. No camera, calibration, retraining or push. Changes after `4ce317b` are uncommitted. |
| 2026-12-24 | Independent preparation completed: stale Session A statements corrected (protocol, pipeline, checklist); tracking-guard disagreement logged per frame (§3f; thresholds unchanged); registration stores the secondary metrics and checks model, median and baseline aggregates (17 checks); model-card generator added (§6); readiness table added. 843 tests passed in one sequential CPU-only run. No camera, training, calibration, registration, activation or dataset change. |
| 2026-12-26 | `gaze_estimator/v1` activated (`active.json` `{"gaze_estimator": "v1"}`; rollback: `{}`). Calibration board generated (`~/mba-data/calibration/webcam/board_9x6_20mm.png`) but not printed (no printer); no calibration made. Session B run live twice, uncalibrated: `webcamB_20261226_01` (history; late stop, distance out of range) and `webcamB_20261226_02` (evidence). Task 3 **complete** (face-detected ratio 0.9995, gaze live). Task 5 **noise measured** (STD 1.71°, RMS-S2S 0.79°, missing 0.0154, mean gap 0.139 s; 17/18 valid) but **not complete**: logged distance 719–786 mm against the 50–70 cm condition. Phase 4: 5 of 6. Tests: 864 passed, 7 failed (pre-activation assertions, unchanged). No retraining, threshold, assertion, dataset or code change; nothing staged, committed or pushed. |
| 2026-12-26 | Registry-state tests fixed with isolated empty and activated registries (`conftest.py`, `fixtures/registry_evaluated_v1/`); assertions kept, 8 tests added; full suite **879 passed, 0 failed**. Calibrated Session B workflow prepared (§5). The real registry, Sessions 01 and 02, and the 50–70 cm threshold are unchanged. Task 5 stays open. |
| 2026-12-26 | Owner: printed-board calibration skipped (no printer), no camera rerun. Session 02 kept as provisional, uncalibrated evidence; physical distance (about 594 mm, two A4 sheets, participant-measured) recorded separately from the logged 719–786 mm. Task 5 marked **pending**, criterion unchanged. Parameters cleared for provisional Phase 6 use as a labelled reference point only. Recordings and measurements unchanged. |
| 2026-12-26 | Closer-seating distance check: logged median 976.7 mm at a participant-reported 50.7 cm; session 03 not recorded. Owner froze Phase 4 as completed for project progress, with Task 5 pending (5 of 6). |
