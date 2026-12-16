# Development Roadmap

Each phase ends with a **review gate**: we report the files changed, the commands to run, the test results and the open issues, and we wait for team approval before starting the next phase. The application must still work at the end of every phase.

Phases 4–5 (model work) and Phases 7–8 (app work) can partly overlap if the team splits up, but the review gates still apply.

---

## Phase 1: Planning and Architecture (current)
**Objective:** agree on what we are building, with which data, and how.

| Task | Output |
|---|---|
| Inspect the workspace and toolchain | Recorded in TECHNOLOGY_DECISIONS §4 |
| Verify dataset facts from the official sources | DATASET_ANALYSIS.md |
| Requirements | REQUIREMENTS.md |
| Architecture, API, database, security | SYSTEM_ARCHITECTURE.md |
| Technology choices | TECHNOLOGY_DECISIONS.md |
| Roadmap | This document |

**Gate:** the team approves the documents and the three open decisions in PROJECT_OVERVIEW §6.

---

## Phase 2: Environment and Project Setup
| Task | Acceptance criteria |
|---|---|
| `git init`, `.gitignore` (data, storage, checkpoints, .env, node_modules, venvs), README with dataset attribution | No data or secrets can be committed |
| Install uv and Python 3.12. Run the compatibility checks (TECHNOLOGY_DECISIONS §2). | All checks pass, or the team is told about the issue before any workaround |
| Scaffold `frontend/` (Vite React), the SCSS structure, design tokens and the light/dark theme | `npm run dev` serves a themed shell |
| Scaffold `backend/`: app factory, config, logging, error handlers, `/health` with a Mongo ping | `uvicorn` starts and `/api/v1/health` returns `db: ok` |
| Scaffold the `ml/` package (`mba_ml`), installed in editable mode in the backend environment | `python -c "import mba_ml"` works from the backend environment |
| Lint and format tooling, plus a test runner in each part | `pytest`, `npm test` and the linters run cleanly |
| `.env.example` files | Documented variables only |

**Gate:** all three parts start locally, one minimal test passes in each, and we show the commands.

---

## Phase 3: Dataset Preparation
| Task | Acceptance criteria |
|---|---|
| The team downloads the three datasets (manually; the MPIIFaceGaze guestbook requires it) and checks the MD5s | Checksums match the official pages |
| Readers for each dataset that load into typed records | Unit tests on a small subset |
| **First task: Multi-TPC verification V1–V7** (DATASET_ANALYSIS §5.3), following [MULTITPC_VERIFICATION_PROTOCOL.md](MULTITPC_VERIFICATION_PROTOCOL.md): session inventory, annotation columns and encodings, timestamps and sync, missing values, label distributions, audio channels | Multi-TPC data dictionary plus verification report, added to the documentation |
| **Target definition sign-off** (V6): confirm or revise the §5.1 turn-taking definition and decide whether the backchannel task is viable | The team approves the final definition before any model code |
| Same checks, smaller in scope, for MPIIFaceGaze and RAVDESS (counts per participant or actor, missing files, label counts) | Summary tables |
| Split files: LOPO (MPIIFaceGaze), actor-grouped (RAVDESS), leave-one-date-out plus session-grouped k-fold (Multi-TPC) | Saved to `data/splits/`. Unit tests prove that no participant or actor ID is shared between partitions (MPIIFaceGaze, RAVDESS), and that no session or test date is shared (Multi-TPC, where participant independence cannot be claimed). |
| Exploratory notebooks (distributions, class balance, signal plots) | Figures saved for the report |

**Gate:** data dictionary, split files, confirmed fusion task.

---

## Phase 4: Eye-Tracking Model
| Task | Acceptance criteria |
|---|---|
| MPIIFaceGaze normalisation and preprocessing | Visual check of normalised crops, unit tests for the gaze vector to pitch/yaw conversion |
| Train the gaze CNN (LOPO) | Mean angular error per fold, plus mean ± SD, reported |
| Webcam inference: MediaPipe → normalisation → gaze, plus EAR blinks | Works on a test recording of a team member. The face-detected ratio is reported. |
| Gaze feature builder (velocity, dispersion, shift events, approximate I-VT) | Unit tests on synthetic signals with known answers |
| Measure webcam gaze noise (for the Phase 6 augmentation) | Noise estimate recorded |
| Register `gaze_estimator/v1` with a model card | In the registry with its metrics |

**Gate:** evaluated gaze model plus a working eye pipeline on real webcam video.

---

## Phase 5: Speech Analysis Model
| Task | Acceptance criteria |
|---|---|
| Audio I/O, resampling, VAD, optional denoising | Tests on clips with silence, noise and stereo channels |
| Feature extraction (MFCC, F0, RMS, spectral, prosodic summaries) | Values checked against known test tones and signals |
| Train the emotion model (actor-grouped CV) with augmentation | Accuracy, macro-F1, UAR and a confusion matrix, as mean ± SD across folds |
| Inference on laptop-mic recordings | Runs end-to-end. Qualitative domain-shift notes recorded. |
| Register `speech_emotion/v1` | In the registry with its metrics |

**Gate:** evaluated speech model plus a working speech pipeline.

---

## Phase 6: Multimodal Fusion
| Task | Acceptance criteria |
|---|---|
| Multi-TPC alignment to 30 Hz windows, label generation | Alignment tests. Window counts match expectations. |
| Implement the baselines (prior, pause heuristic, **speech-only**, eye-only) and the early, late and attention fusion variants | Same splits, seeds and training budget for each |
| Train and evaluate with ≥3 seeds | AUPRC (primary), AUROC, F1 and balanced-accuracy table |
| **Gaze-contribution test** against speech-only: paired bootstrap of ΔAUPRC over held-out sessions, gaze-permutation test, consistency across folds | Pass or fail against the DATASET_ANALYSIS §5.2 criterion, reported either way |
| Missing-modality robustness test | Results table |
| Gaze-degradation experiment (downsampling and noise) | A curve of gaze contribution against gaze quality, presented as sensitivity analysis, **not** as evidence of webcam transfer |
| Choose the final architecture and justify it | Written justification in the documentation |
| Register `fusion/v1` | In the registry with its metrics and model card |

**Gate:** the comparison table and the chosen model. **This is the core research result.**

---

## Phase 7: Backend Development
| Task | Acceptance criteria |
|---|---|
| Auth (register, login, logout, refresh, me) with cookies and CSRF | Tests: happy path, wrong password, expired token, rate limit |
| Sessions, observations, calibration CRUD with ownership checks | Tests prove user A cannot access user B's data |
| Media upload and validation | Tests: wrong type, oversize, corrupt file, audio-only file |
| Job queue and worker, using the real `mba_ml.inference` pipeline | A fixture recording completes end-to-end with real model outputs |
| Results, reports, PDF and dashboard summary endpoints | Tests. The PDF opens and its numbers match the stored result. |
| Deletion and retention | Files are actually deleted from disk |

**Gate:** the API is fully tested, and a demo runs through `/docs`.

---

## Phase 8: Frontend Development
| Task | Acceptance criteria |
|---|---|
| Design system: tokens, UI components, layout shell, themes | A component overview page for development use only |
| Landing page | Responsive, accessible and honest about scope |
| Auth pages and protected routing | Works against the real API |
| Dashboard with real data and empty states | No hardcoded numbers |
| New-session workflow: consent → calibration (optional) → record/upload → progress | Works in Chrome and Safari |
| Results views: eye, speech, fusion, data quality, charts, heatmaps | Rendered from API data only |
| Three domain configurations with scope notices | Notices are always present |
| History with filters, report view, PDF export, settings | All buttons work |

**Gate:** a full user journey works in the browser.

---

## Phase 9: Integration and Testing
| Task | Acceptance criteria |
|---|---|
| End-to-end test of the full workflow in each domain | Scripted checklist passes |
| Check that displayed values match the stored results and the model outputs | Spot checks documented |
| Performance measurement (NFR-1, NFR-2) | Measured numbers recorded |
| Security pass: `pip-audit`, `npm audit`, review of auth and upload code | Issues fixed or documented |
| Accessibility pass (keyboard, contrast) | Checklist recorded |
| Bug fixing | Open issues list empty or accepted |

---

## Phase 10: Deployment and Documentation
| Task | Output |
|---|---|
| Deployment (local demo machine, or a single cloud VM with HTTPS) | Run book |
| Final project report: introduction, literature, datasets, method, experiments, results, limitations, ethics, conclusion | Report |
| Architecture and data-flow diagrams (exported from Mermaid) | Figures |
| Results tables and plots generated from `experiments/` | Figures and tables |
| Presentation and live demo script, with a backup recording | Slides and video |

---

## Risk register

| Risk | Impact | Mitigation |
|---|---|---|
| Multi-TPC labels are undocumented or unlike what the page describes | The fusion task could change | Inspect them first in Phase 3. The authors cannot be contacted, so unresolved items become limitations. Use the decision ladder in MULTITPC_VERIFICATION_PROTOCOL.md §8.2. |
| Too few backchannel events | The secondary task is not viable | Keep turn-taking as the primary task. Drop or merge the backchannel classes. |
| Fusion trained on eye-tracker data does not transfer to webcam gaze | The app's fusion output cannot be relied on | Treated as experimental and unvalidated by design (DATASET_ANALYSIS §6). Research claims are limited to Multi-TPC results. |
| Gaze adds nothing beyond speech-only | The multimodal hypothesis is not supported | Report it as a finding. The app shows speech and eye analyses separately and does not promote fusion. |
| Multi-TPC participant identities cannot be established (**confirmed limitation**) | Participant-independent generalization cannot be claimed | Leave-one-date-out (primary) and session-grouped k-fold (sensitivity analysis), with the limitation stated alongside every result |
| Too few turn onsets, or label timing too imprecise | The 1 s turn-taking task is not feasible | Check counts and fold distributions on the actual data before freezing the threshold. Do not force Task C; use the decision ladder. |
| MediaPipe or PyTorch wheels are missing for the chosen Python version | Setup is blocked | Use Python 3.12 (TD-19) |
| Training too slow on the laptop | Schedule slips | Cached features, reduced LOPO for tuning, Colab fallback |
| RAVDESS emotion model fails on real speech | Misleading outputs | Show it as an "acted-speech similarity" with its metrics and a clear caveat |
| Scope creep in the UI | Unfinished core | Build all **M** requirements before any **S** or **C** |
