# Requirements Specification

Version 0.1 (Phase 1 draft, 2026-12-16). Requirement IDs are stable so later phases and tests can reference them.

Priority: **M** = must have, **S** = should have, **C** = could have (only if time allows).

---

## 1. Scope

### In scope
- A web application that accepts webcam/microphone recordings (live capture or file upload), extracts eye and speech features, runs a trained multimodal model and produces reports.
- Training and evaluation pipelines for: a webcam gaze estimator (MPIIFaceGaze), a speech emotion model (RAVDESS), and five eye/speech/fusion model variants (Multi-TPC).
- Three domain workflows (Interview, Investigation, Clinical) built on the same pipeline.
- User accounts, analysis history, and PDF reports.

### Out of scope
- Deception detection, truthfulness scoring, or guilt assessment.
- Medical or psychiatric diagnosis, or clinical decision support.
- Cognitive workload estimation. No available dataset has workload labels. This can be revisited only if a suitable labelled dataset is added and approved.
- Hardware eye-tracker integration in the web app. The app uses webcam-based gaze estimation.
- Real-time streaming inference. The MVP analyses after a recording finishes.
- Commercial deployment. Two of the three datasets are licensed for non-commercial use only.

---

## 2. Stakeholders and users

| Actor | Description |
|---|---|
| Analyst (registered user) | Creates sessions, records or uploads media, views results and exports reports. |
| Subject | The person being recorded. Must give informed consent before recording. May be the same person as the analyst. |
| Researcher (project team) | Trains models, runs experiments and registers model versions. |
| Evaluator (project guide/examiner) | Reviews the methodology, results and demonstration. |

---

## 3. Functional requirements

### 3.1 Authentication (AUTH)
| ID | Requirement | P |
|---|---|---|
| AUTH-1 | Users can register with name, email and password. Passwords are stored only as salted hashes. | M |
| AUTH-2 | Users can log in and receive a session token. | M |
| AUTH-3 | Users can log out, which invalidates the session on the client and the server. | M |
| AUTH-4 | Every application route except the landing, login and register pages requires authentication. | M |
| AUTH-5 | A user can access only their own sessions, media and reports. | M |
| AUTH-6 | Repeated failed login attempts are rate-limited. | S |

### 3.2 Landing page (LAND)
| ID | Requirement | P |
|---|---|---|
| LAND-1 | Shows the project introduction, features, the three domains and a "how it works" pipeline explanation. | M |
| LAND-2 | States the project's research scope and limitations, including that it does not detect deception or diagnose. | M |
| LAND-3 | Has navigation to login and registration. | M |

### 3.3 Dashboard (DASH)
| ID | Requirement | P |
|---|---|---|
| DASH-1 | Shows recent analysis sessions with status (draft, processing, completed, failed). | M |
| DASH-2 | Shows counts computed from the user's real data, such as sessions per domain and completed analyses. Never shows made-up statistics. | M |
| DASH-3 | Has entry points to the three domain workflows. | M |
| DASH-4 | Shows an empty state with guidance when the user has no data yet. | M |

### 3.4 Analysis session workflow (shared by all domains) (SESS)
| ID | Requirement | P |
|---|---|---|
| SESS-1 | Create a session with a domain, title and optional notes. | M |
| SESS-2 | Record a subject's informed consent (checkbox plus timestamp) before any capture or upload. | M |
| SESS-3 | Capture video and audio from the browser webcam/microphone, with preview and re-record. | M |
| SESS-4 | Alternatively, upload a video file (with audio) or an audio-only file. | M |
| SESS-5 | Validate uploads on the server by type (container/codec probe, not only the file extension), size and duration limits. | M |
| SESS-6 | Optional gaze calibration step (look at on-screen targets) so the platform can estimate gaze on the screen. Without calibration, the app reports gaze direction only. | S |
| SESS-7 | Start the analysis as a background job, show progress and status, and allow retry when a job fails. | M |
| SESS-8 | Analyse audio-only input (speech pipeline only; fusion uses its missing-modality path if the model supports it). | S |
| SESS-9 | Add observations or notes to the session during and after analysis. | M |
| SESS-10 | Delete a session together with all its media, features and reports. | M |

### 3.5 Eye analysis (EYE)
| ID | Requirement | P |
|---|---|---|
| EYE-1 | Detect the face in each sampled frame and report how many frames had a usable face. | M |
| EYE-2 | Detect facial and eye landmarks with MediaPipe. | M |
| EYE-3 | Estimate per-frame gaze direction (pitch/yaw) with the model trained on MPIIFaceGaze. | M |
| EYE-4 | Compute gaze time-series features: dispersion, angular velocity, gaze-shift rate and proportion of time looking toward the camera/screen. | M |
| EYE-5 | Detect fixations and saccades with a velocity-threshold method, **flagged as approximate** because webcam frame rate and gaze accuracy are limited. | S |
| EYE-6 | Compute blink rate from the eye aspect ratio of the landmarks. | S |
| EYE-7 | Visualise a gaze direction heatmap (yaw × pitch). After calibration, also show an on-screen gaze heatmap and dwell time per screen region. | M / S |
| EYE-8 | Report per-session data quality: face-detected ratio, mean landmark confidence and dropped frames. | M |

### 3.6 Speech analysis (SPCH)
| ID | Requirement | P |
|---|---|---|
| SPCH-1 | Load and validate audio, convert it to mono at a fixed sample rate and reject silent or corrupt input. | M |
| SPCH-2 | Optional noise reduction, logged when applied. | S |
| SPCH-3 | Detect voice activity and split the audio into segments. | M |
| SPCH-4 | Extract MFCCs, pitch (F0), RMS energy, spectral centroid/bandwidth/roll-off and zero-crossing rate. | M |
| SPCH-5 | Extract prosodic summaries: F0 mean/range/variability, energy variability, pause count and duration, and speech-to-pause ratio. | M |
| SPCH-6 | Classify speech emotion per segment with the RAVDESS-trained model, shown with the model's test-set performance and an "acted-speech model" caveat. | M |
| SPCH-7 | Visualise the waveform, spectrogram, pitch contour and energy contour. | M |

### 3.7 Multimodal fusion (FUS)
| ID | Requirement | P |
|---|---|---|
| FUS-1 | One shared fusion architecture serves all three domains. | M |
| FUS-2 | Align eye and speech features on a common time base before fusion. | M |
| FUS-3 | Implement and evaluate eye-only, speech-only, early, late and attention fusion under identical data splits. | M |
| FUS-4 | Handle a missing modality, through modality dropout during training and masking at inference, and evaluate how performance degrades. | S |
| FUS-5 | Produce only outputs that correspond to Multi-TPC-supported labels (see DATASET_ANALYSIS §5). | M |
| FUS-6 | Expose attention weights or modality contribution for interpretability. | S |
| FUS-7 | Compare every fusion model against a **speech-only baseline** using the pre-defined gaze-contribution criterion (DATASET_ANALYSIS §5.2). Report the outcome either way. | M |
| FUS-8 | In the app, show fusion outputs on webcam input only in a separate "Experimental (unvalidated on webcam input)" section. Never use them in summaries, highlights or dashboard statistics. | M |

### 3.8 Domain workflows (DOM)
| ID | Requirement | P |
|---|---|---|
| DOM-1 | **Interview:** prompts/questions list, per-question segmentation (when the user marks question boundaries), and speech and gaze indicators per segment. | M |
| DOM-2 | **Investigation:** timeline-centred view with analyst observations pinned to timestamps and a combined eye and speech timeline. A permanent banner states that the outputs are not evidence of deception. | M |
| DOM-3 | **Clinical:** attention-related *descriptive* measures (gaze on screen, gaze dispersion, blink rate) and speech prosody measures, with a banner stating that this is not a diagnostic tool. | M |
| DOM-4 | Domain differences are implemented as configuration (labels, section order, visible indicators and disclaimer text), not as separate models. | M |

### 3.9 History and reports (HIST, REP)
| ID | Requirement | P |
|---|---|---|
| HIST-1 | List past sessions with filters for domain, status and date range, plus a search by title. | M |
| HIST-2 | Session detail page with all results. | M |
| REP-1 | The report includes the eye summary, speech summary, fusion output, charts, data-quality metrics, the model versions used and a limitations section. | M |
| REP-2 | Export the report as PDF. | M |
| REP-3 | Every number in a report traces back to a stored analysis result. Reports never generate values themselves. | M |

### 3.10 Settings (SET)
| ID | Requirement | P |
|---|---|---|
| SET-1 | Edit the profile (name) and change the password. | M |
| SET-2 | Preferences: light/dark theme and default domain. | S |
| SET-3 | Data retention preference: keep raw media, or delete it after analysis (default: delete after analysis). | S |
| SET-4 | Delete the account and all associated data. | S |

### 3.11 ML research pipeline (ML)
| ID | Requirement | P |
|---|---|---|
| ML-1 | Reproducible preprocessing scripts for each dataset, driven by config files. | M |
| ML-2 | Participant-, actor- or session-independent splits saved to disk and reused by every experiment. | M |
| ML-3 | Fixed random seeds, with each experiment's config, metrics and git commit logged. | M |
| ML-4 | Every model checkpoint is registered with a version, its training data, its metrics and a model card. | M |
| ML-5 | Results are reported over several seeds as mean ± standard deviation, with confusion matrices for the classifiers. | M |
| ML-6 | The inference code used by the backend is the same code that was evaluated, not a re-implementation. | M |

---

## 4. Non-functional requirements

| ID | Category | Requirement |
|---|---|---|
| NFR-1 | Performance | A 2-minute recording is analysed in under 3 minutes on the development machine (Apple M4, CPU/MPS). To be measured in Phase 9. |
| NFR-2 | Performance | API responses that do not run analysis return in under 300 ms locally. |
| NFR-3 | Usability | Responsive layouts from 360 px to 1920 px wide, keyboard navigation, visible focus states, WCAG AA colour contrast, and charts with text alternatives. |
| NFR-4 | Reliability | A failed analysis job never leaves a session stuck. It moves to `failed` and shows a readable error. |
| NFR-5 | Maintainability | Frontend, backend and ML are separated by package boundaries, the ML inference has a typed interface, and modules stay small and documented. |
| NFR-6 | Testability | Unit tests for feature extraction and API routes, plus an end-to-end test of the analysis pipeline on a short fixture recording. |
| NFR-7 | Security | See SYSTEM_ARCHITECTURE §10. No secrets in the repo, and all inputs are validated. |
| NFR-8 | Privacy | Consent is captured, raw media is deleted by default after analysis, and users can delete their data. |
| NFR-9 | Honesty | No fabricated, random or placeholder model outputs anywhere in the UI or reports. |
| NFR-10 | Reproducibility | Anyone can rerun an experiment from its config and saved splits and get the same results within seed variance. |

---

## 5. Ethical and presentation constraints

1. Outputs are worded as **indicators** or **measurements**, never as conclusions about a person ("gaze-shift rate was higher than this session's baseline", not "the subject was nervous").
2. Emotion outputs are worded as "acoustic similarity to acted emotion categories".
3. The Investigation and Clinical workflows display a permanent, non-dismissible scope notice.
4. Each report includes the model version, its test-set metrics and the known domain-shift limitations.
5. Consent is mandatory before recording another person.

## 6. Acceptance for the overall project

- All **M** requirements are implemented and demonstrated end-to-end with real model outputs.
- The model comparison (5 variants) is complete, with metrics on held-out participant or session data.
- The documentation covers the architecture, datasets, experiments, results and limitations.
