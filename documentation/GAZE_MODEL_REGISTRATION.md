# Gaze model registration: evidence checklist

**Scope:** Phase 4, Roadmap Task 6 ("Register the CNN model"). This document lists what must be true before a gaze estimator version is registered and before it is made active. The checks are enforced in code by `mba_ml.inference.registry.registration_evidence`, `register_gaze_estimator` and `ModelRegistry.set_active`. Tests: `ml/tests/test_model_registry.py` (synthetic run folders) and `ml/tests/test_registration_compatibility.py` (the actual trainer, `train_gaze.run_lopo` with the real ResNet-18, run on tiny synthetic 224 px crops with a test-only config; every check is then run on its output. A compatibility smoke test, not training).

**Current state (2026-12-26):** `gaze_estimator/v1` is registered (evaluated, from `run2_clean_4ce317b`) and **active**: `model_registry/active.json` is `{"gaze_estimator": "v1"}`, set by `set_active` on 2026-12-26. Rollback: restore `{}`. See PHASE_4_CHECKLIST.md §6.

**State on 2026-12-24 (history, before registration):**
- `model_registry/gaze_estimator/v1` is a skeleton: `status: not_evaluated`, `metrics: null`, `weights: null`.
- `model_registry/active.json` is `{}`.
- No LOPO result exists. The first authorised run, `~/mba-data/runs/gaze_estimator/20261224T101247Z`, was stopped at 0 of 45 runs and is marked unusable (`STATUS_STOPPED.json`). Nothing in this document has been applied to a real run yet.

## 1. Three separate steps

| Step | What it does | Writes | Who |
|---|---|---|---|
| `check` | Runs every evidence check against a finished run and prints the report | Nothing | Anyone (CLI) |
| Register | Repeats the checks, refuses on any failure, then copies the checkpoint and writes `config.yaml` and `metrics.json` with `status: evaluated` | The version folder | A person, from Python, after approving the run |
| Activate | Writes the version into `active.json` | `active.json` | A person, after completing the model card |

Registering never activates. Loading (`ModelRegistry.load_gaze_estimator`) refuses any version that is not evaluated or has no checkpoint or config.

## 2. Registration checks

Every check must pass. They are listed in the order the code runs them, with the exact name it reports.

| Check | Passes when |
|---|---|
| run complete | `run.json` → `status` is `complete` |
| every fold x seed run present exactly once | `results.jsonl` holds each of the 15 split folds × the config's seeds (13, 42, 2024) exactly once, and `run.json` → `plan.runs` equals that count (45) |
| every run has finite test metrics | Every run's `test.mean_angular_error_deg` is a finite number |
| every run has the secondary metrics (median, pitch and yaw MAE; baseline) | Every run's `test` and `baseline_test` hold finite `median_angular_error_deg`, `pitch_mae_deg` and `yaw_mae_deg` (added 2026-12-24) |
| aggregate.json matches results.jsonl | `aggregate.json` → `model`, `model_median` and `baseline` `across_participants` mean and SD each equal `aggregate_lopo` recomputed from the per-run results, exactly as `train_gaze` computes them (`model_median` and `baseline` added 2026-12-24) |
| baseline reported | `aggregate.json` has a `baseline` entry (mean-training-gaze baseline) |
| crops are the ones the run used | SHA-256 of the crops' `preprocess_meta.json` equals `run.json` → `preprocessing_meta.sha256` |
| crops use the approved V1 normalisation | The meta's normalisation equals the approved V1 values (960 px, 600 mm, 224 px, no undistortion) and its recorded V1 hash equals the current decisions file |
| V1 approved and V2 confirmed | `crop_generation_allowed` passes on the decisions file |
| config image size equals the crop size | Config `image_size` equals the V1 `size_px` |
| split unchanged since the run | SHA-256 of `data/splits/eye/mpiifacegaze_lopo.json` equals the value in `run.json` |
| exclusions unchanged since the run | Canonical hash of `data/metadata/mpiifacegaze_exclusions.json` equals the value in `run.json` |
| run made from committed code | `run.json` → `code.dirty` is false. Override only with `allow_dirty_code=True` and a written reason |
| checkpoint loads into the configured architecture | The checkpoint's `state_dict` loads strictly into the config's model |
| checkpoint config equals the run config | Only checked when the checkpoint stores a config |
| deployed-weights decision recorded | `weights_selection` is `final_all_participants` or `lopo_fold_checkpoint` |
| fold checkpoint belongs to this run | For `lopo_fold_checkpoint` only: the file lies inside `<run>/checkpoints` and records its fold and seed |

`metrics.json` records the checks (`registration_checks`), the headline (`metrics.model`, `model_median`, `baseline_training_mean_gaze`, from `aggregate.json`), the secondary metrics of MODEL_EVALUATION_PLAN.md §2 (`metrics.secondary`: median angular error and pitch and yaw MAE for the model and the baseline, and the flagged V4/V6b images, aggregated with `aggregate_lopo` from the verified `results.jsonl`), and the evidence: run id, config and code identity, torch and device, split and exclusions hashes, dataset MD5s, crops meta hash, the V1 decision hash, and SHA-256 of `run.json`, `results.jsonl` and `aggregate.json`. `config.yaml` is the run config plus a `normalisation` block, which the webcam pipeline uses at inference time.

## 3. The deployed-weights decision (open, needs a person)

The LOPO numbers describe the protocol: 45 models, each tested on a participant it never saw. They are not the accuracy of any one file. Before registration a person decides which weights are deployed:

| Selection | Meaning | What the LOPO result says about it |
|---|---|---|
| `final_all_participants` | One model trained on all 15 participants with the LOPO configuration (separate training run, also needs approval) | The LOPO mean ± SD is the estimate of its accuracy on new people; it has no held-out test of its own |
| `lopo_fold_checkpoint` | One fold × seed checkpoint from the evaluated run | Only its own held-out participant is unseen; it was trained on 12 of the 15 participants |

The registration description (`weights_description`) must say why this choice was made.

## 4. Activation requirements

`set_active` refuses unless:
- the version is evaluated and loadable;
- `MODEL_CARD.md` no longer contains the placeholders "NOT EVALUATED" or "not yet evaluated";
- the card states the registered weights' SHA-256.

Numbers in the card are never typed by hand. `mba_ml.inference.model_card` generates the card from `metrics.json`:
- it first validates `metrics.json` (required fields; finite, non-negative errors; each mean ± SD recomputed from its per-participant values; the same participants throughout; a whole number of runs per participant; a SHA-256 weights hash; every registration check passed) and refuses to render if anything fails;
- it fills only the status notes, the "Config hash, code commit" and "Deployed weights" rows, section 5 (Results, with the per-participant table) and one version-history row, keeping every other section of the template verbatim; a metric missing from `metrics.json` is written as "not recorded in metrics.json", never estimated;
- a `not_evaluated` version keeps its template unchanged, placeholders included;
- it writes only to a new file (`--output`, never overwritten) and never into the registry. Replacing the registry's MODEL_CARD.md with it is a reviewed step; `set_active` then checks the card again.

```
.venv/bin/python -m mba_ml.inference.model_card --version-dir model_registry/gaze_estimator/v1 --check
.venv/bin/python -m mba_ml.inference.model_card --version-dir model_registry/gaze_estimator/v1 --output <new file>
```

## 5. Commands

```
.venv/bin/python -m mba_ml.inference.registry status
.venv/bin/python -m mba_ml.inference.registry check --run-dir ~/mba-data/runs/gaze_estimator/<run_id> \
    --checkpoint <path.pt> --weights-selection final_all_participants
```

Both commands are read-only. `check` exits 0 when every check passes and 1 otherwise.

## 6. What must happen before Task 6 can be completed

0. Commit the code before the run starts. The trainer records the git state, and a run made from uncommitted code fails "run made from committed code" unless the owner explicitly accepts it (`allow_dirty_code`).
1. A LOPO run of the approved configuration, authorised by a person, finishes all 45 runs (Task 2).
2. A person decides the deployed weights (§3). For `final_all_participants`, that training run is also authorised and run.
3. `check` passes on the run.
4. A person approves registration, and it is done with `register_gaze_estimator`.
5. The model card is generated from `metrics.json` (`mba_ml.inference.model_card`, §4), reviewed, and put in the version folder.
6. A person approves activation separately.
