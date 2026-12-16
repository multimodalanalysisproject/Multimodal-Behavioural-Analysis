# System Architecture

Version 0.1 (Phase 1 draft). Diagrams use Mermaid, which renders on GitHub and in VS Code with a Mermaid preview extension.

---

## 1. Architectural principles

1. **Strict layer boundaries.** The frontend never runs models. API routes never contain business logic. The application services never import training code.
2. **One AI pipeline, three domains.** Domain differences live in a configuration object, not in separate models.
3. **Same code for evaluation and inference.** The backend calls the `mba_ml.inference` package, which is the same code the evaluation scripts use.
4. **Long work runs asynchronously.** Analysis runs in a separate worker process. The API only enqueues jobs and reports their status.
5. **Every output is traceable.** Each result stores the model version, config hash and data-quality metrics that produced it.

---

## 2. High-level architecture

```mermaid
flowchart TB
  subgraph Client["Frontend Layer (Browser)"]
    UI["React + Vite SPA<br/>SCSS design system"]
    REC["MediaRecorder<br/>webcam + mic capture"]
    CH["Chart.js visualisations"]
  end

  subgraph API["API Layer (FastAPI)"]
    R1["/auth"]
    R2["/sessions, /media"]
    R3["/analysis"]
    R4["/reports, /dashboard, /models"]
    MW["Middleware: auth, CORS,<br/>rate limit, error handler, request logging"]
  end

  subgraph SVC["Application Service Layer"]
    AS["AuthService"]
    SS["SessionService"]
    FS["MediaService<br/>(validation, storage)"]
    JS["AnalysisJobService<br/>(enqueue, status)"]
    RS["ReportService<br/>(assemble, PDF)"]
  end

  subgraph WK["Analysis Worker (separate process)"]
    ORC["Pipeline Orchestrator"]
  end

  subgraph ML["AI/ML Layer (mba_ml package)"]
    EP["Eye pipeline<br/>MediaPipe + gaze CNN"]
    SP["Speech pipeline<br/>Librosa + speech encoder"]
    FU["Fusion model"]
    REG["Model registry loader"]
  end

  subgraph DATA["Data Layer"]
    DB[("MongoDB<br/>users, sessions, jobs,<br/>results, reports, model_versions")]
    FSYS[("File storage<br/>storage/media, storage/artifacts")]
    MR[("model_registry/<br/>checkpoints + metadata")]
  end

  UI -- "HTTPS / JSON (Axios)" --> MW
  REC --> UI
  MW --> R1 & R2 & R3 & R4
  R1 --> AS
  R2 --> SS & FS
  R3 --> JS
  R4 --> RS & SS
  AS & SS & JS & RS --> DB
  FS --> FSYS
  JS -- "job document (status=queued)" --> DB
  ORC -- "poll / claim job" --> DB
  ORC --> EP & SP --> FU
  ORC --> FSYS
  REG --> MR
  EP & SP & FU --> REG
  ORC -- "write results" --> DB
  RS --> FSYS
```

### Offline research pipeline (separate from the web app)

```mermaid
flowchart LR
  RAW[("data/raw<br/>MPIIFaceGaze, RAVDESS, Multi-TPC")] --> PRE["Preprocessing scripts<br/>(per dataset)"]
  PRE --> PROC[("data/processed<br/>features + data/splits")]
  PROC --> TR["Training scripts<br/>(config-driven, seeded)"]
  TR --> EV["Evaluation scripts<br/>(metrics, ablations)"]
  EV --> REGW["Register model version<br/>checkpoint + metrics + model card"]
  REGW --> MR[("model_registry/")]
  MR --> APP["Backend worker loads<br/>the 'active' version"]
```

---

## 3. Frontend architecture

**Stack:** React, Vite, JavaScript (ES2022), React Router, SCSS, CSS custom properties, Framer Motion, Chart.js (via `react-chartjs-2`), Axios.

### 3.1 Structure
```
frontend/src/
  main.jsx                 # entry, router + providers
  app/
    App.jsx
    routes.jsx             # route table, lazy-loaded pages
    ProtectedRoute.jsx
  api/
    client.js              # Axios instance: base URL, credentials, 401 interceptor
    auth.api.js  sessions.api.js  analysis.api.js  reports.api.js
  context/
    AuthContext.jsx  ThemeContext.jsx
  hooks/
    useMediaRecorder.js    # webcam/mic capture
    useJobStatus.js        # polls analysis job status
    useAsync.js
  config/
    domains.js             # domain configuration (see 3.3)
  components/
    ui/                    # Button, Card, Badge, Modal, Tabs, Input, Select, Spinner, EmptyState, Alert
    layout/                # AppShell, Sidebar, Topbar, PageHeader
    charts/                # LineChart, BarChart, GazeHeatmap (canvas), Spectrogram, Timeline
    analysis/              # RecorderPanel, UploadPanel, ConsentForm, CalibrationGrid,
                           # EyeSummary, SpeechSummary, FusionSummary, DataQualityCard, ScopeNotice
  pages/
    Landing/  Login/  Register/  Dashboard/
    NewSession/  SessionDetail/  History/  Report/  Settings/  NotFound/
  styles/
    abstracts/  _tokens.scss  _mixins.scss  _breakpoints.scss  _functions.scss
    base/       _reset.scss  _typography.scss  _globals.scss
    themes/     _light.scss  _dark.scss       # CSS custom properties
    main.scss
```

Each component sits in its own folder with a `Component.jsx` and a `Component.module.scss`. SCSS modules give locally scoped class names. Design tokens are CSS custom properties, so the theme can switch at runtime without recompiling.

### 3.2 Routes
| Path | Page | Auth |
|---|---|---|
| `/` | Landing | Public |
| `/login`, `/register` | Auth | Public (redirect if logged in) |
| `/app` | Dashboard | Protected |
| `/app/:domain/new` | NewSession (domain = interview, investigation or clinical) | Protected |
| `/app/sessions/:id` | SessionDetail (live job status, then results) | Protected |
| `/app/history` | History with filters | Protected |
| `/app/reports/:id` | Report view and PDF export | Protected |
| `/app/settings` | Settings | Protected |

### 3.3 Domain configuration (the "one model, three domains" mechanism)
```js
// config/domains.js (shape only)
{
  interview: {
    label: 'Interview Analysis',
    scopeNotice: '...',
    workflowSteps: ['consent', 'questions', 'record', 'analyse', 'review'],
    sections: ['speech', 'eye', 'fusion', 'perQuestion'],
    indicatorLabels: { /* domain wording for the same underlying features */ },
  },
  investigation: { /* timeline-first, permanent non-deception notice */ },
  clinical:      { /* descriptive attention measures, non-diagnostic notice */ },
}
```
The backend stores `domain` on each session. The analysis pipeline is identical across domains.

### 3.4 State and data fetching
- Auth state lives in `AuthContext`, and the session uses an httpOnly cookie (see §10).
- Server data is fetched per page through small API modules. A global store such as Redux is not needed at this scale.
- Job progress is polled every 2 s while a job is `queued` or `running`, and polling stops once the job finishes.

---

## 4. Backend architecture

**Stack:** Python 3.12, FastAPI, Pydantic v2, Uvicorn, PyMongo (async API), passlib/argon2 or bcrypt, python-jose/PyJWT, ffmpeg (system binary).

### 4.1 Structure
```
backend/
  app/
    main.py                # app factory, middleware, router registration
    core/
      config.py            # pydantic-settings, reads .env
      security.py          # hashing, JWT, cookie helpers
      logging.py           # structured logging config
      errors.py            # exception types + handlers → consistent JSON errors
    api/
      deps.py              # get_current_user, get_db, pagination
      v1/
        auth.py  users.py  sessions.py  media.py  analysis.py  reports.py  dashboard.py  models.py  health.py
    schemas/               # Pydantic request/response models
    db/
      client.py            # Mongo connection lifecycle
      indexes.py           # index creation at startup
      repositories/        # users_repo.py, sessions_repo.py, jobs_repo.py, results_repo.py ...
    services/
      auth_service.py  session_service.py  media_service.py
      analysis_job_service.py  report_service.py  pdf_renderer.py
    worker/
      run_worker.py        # entry point: `python -m app.worker.run_worker`
      orchestrator.py      # job → ml pipeline → results
  tests/
  pyproject.toml / requirements.txt
  .env.example
```

### 4.2 Request flow
`Route (validates with a Pydantic schema)` → `Service (business rules, ownership checks)` → `Repository (Mongo queries)`. Routes never call Mongo directly. Services never import FastAPI.

### 4.3 Analysis job lifecycle
```mermaid
stateDiagram-v2
  [*] --> queued: POST /sessions/{id}/analysis
  queued --> running: worker claims job (atomic findOneAndUpdate)
  running --> completed: results stored
  running --> failed: exception (error message stored)
  failed --> queued: POST retry
  completed --> [*]
```
**Why a Mongo-backed job queue instead of Celery and Redis:** it needs no extra infrastructure, MongoDB is already required, and the job volume is tiny. The worker claims jobs atomically, so several workers could run safely. The design can be swapped for a proper queue later without changing the API.

**Stage progress:** the worker updates `job.stage` (`extract_media` → `eye` → `speech` → `fusion` → `report`) and `job.progress` (0–100), which the frontend polls.

### 4.4 Media handling
1. Upload is streamed to a temporary file, with a size limit enforced while streaming.
2. `ffprobe` checks the container, the streams (video and/or audio), the duration and the codecs. The file is rejected if it is invalid.
3. The file is stored as `storage/media/<user_id>/<session_id>/<uuid>.<ext>`. Original filenames are never used as paths.
4. The worker uses `ffmpeg` to extract mono 16 kHz WAV audio and to decode video frames at a fixed sampling rate.
5. Depending on the user's retention setting, raw media is deleted after a successful analysis.

---

## 5. AI/ML architecture

### 5.1 Overview
```mermaid
flowchart LR
  subgraph EYE["Eye branch"]
    V["Video frames<br/>(~30 fps)"] --> FD["Face + landmark detection<br/>(MediaPipe Face Landmarker)"]
    FD --> NORM["Gaze normalisation<br/>(head pose → normalised face crop)"]
    NORM --> GE["Gaze estimator CNN<br/>(trained on MPIIFaceGaze)<br/>→ pitch, yaw"]
    FD --> BL["Eye aspect ratio<br/>→ blinks"]
    GE --> GF["Gaze feature builder<br/>velocity, dispersion, shift events,<br/>I-VT fixation/saccade (approx.)"]
  end

  subgraph SPEECH["Speech branch"]
    A["Audio (16 kHz mono)"] --> PP["Validate, optional denoise,<br/>VAD segmentation"]
    PP --> SF["Frame features<br/>log-mel / MFCC, F0, RMS,<br/>spectral, ZCR"]
    SF --> SE["Speech encoder<br/>(pre-trained on RAVDESS)"]
    SE --> EMO["Emotion head (speech-only output)"]
  end

  GF --> ALIGN["Temporal alignment<br/>common 30 Hz grid, 4 s windows"]
  SF --> ALIGN
  ALIGN --> EENC["Eye temporal encoder"]
  ALIGN --> SENC["Speech temporal encoder"]
  EENC --> FUS["Cross-modal attention fusion<br/>+ modality mask"]
  SENC --> FUS
  FUS --> REP["Shared behavioural<br/>representation"]
  REP --> H1["Turn-taking head"]
  REP --> H2["Backchannel head"]
```

### 5.2 Components

| Component | Input | Model | Trained on | Evaluated by |
|---|---|---|---|---|
| Face/landmarks | RGB frame | MediaPipe Face Landmarker (pre-trained, not retrained) | — | Face-detected ratio on our recordings |
| Gaze estimator | Normalised face crop (e.g. 224×224) | CNN regressor (ResNet-18 backbone, pretrained on ImageNet) → (pitch, yaw) | MPIIFaceGaze | Leave-one-participant-out mean angular error (°) |
| Speech emotion | Log-mel or MFCC sequence of a segment | CNN + BiGRU or small Transformer encoder → 8 classes | RAVDESS | Actor-grouped CV: accuracy, macro-F1, UAR, confusion matrix |
| Eye temporal encoder | Window of gaze features (T×d_eye) | 1D-CNN + GRU (or a light Transformer) | Multi-TPC | Eye-only baseline |
| Speech temporal encoder | Window of speech frame features (T×d_speech) | Same family. Initialised from the RAVDESS encoder where the input format matches, and compared against random initialisation. | Multi-TPC (+ RAVDESS init) | Speech-only baseline |
| Fusion | Two encoded sequences | Five variants (see 5.3) | Multi-TPC | Leave-one-date-out (primary) and session-grouped k-fold (secondary sensitivity analysis): AUPRC (primary metric, because positives are imbalanced), AUROC, F1 |

**Multi-TPC evaluation limit:** the dataset does not identify its participants, so the same person may appear in both training and test data. Participant-independent generalization cannot be claimed for the eye-only, speech-only or fusion models trained on it. See [MODEL_EVALUATION_PLAN.md §2](MODEL_EVALUATION_PLAN.md#2-data-splits) and [MULTITPC_VERIFICATION_PROTOCOL.md §2](MULTITPC_VERIFICATION_PROTOCOL.md#2-participant-identity-i-8).

The exact layer sizes are not fixed in Phase 1. They will be chosen in Phases 4–6 based on validation results and recorded in configs.

### 5.3 Fusion variants compared

| Variant | Description |
|---|---|
| Eye-only | Eye encoder → classifier |
| Speech-only | Speech encoder → classifier |
| Early fusion | Concatenate aligned per-frame features → one temporal encoder → classifier |
| Late fusion | Independent eye and speech classifiers → average or learned weighting of their outputs |
| **Attention fusion (proposed)** | Each encoder produces token sequences. Bidirectional cross-modal attention (eye attends to speech and speech attends to eye) is followed by gated pooling into a shared vector, then task heads. **Modality dropout** (randomly masking one modality during training) teaches the model to work when a modality is missing. |

**Why attention fusion is a reasonable hypothesis:** turn-taking cues are asynchronous (for example, a gaze shift happening a fraction of a second before a prosodic drop), and cross-attention can learn these temporal relations between modalities. Whether it actually beats the simpler variants is decided by the experiments, not assumed. If a simpler variant performs as well, we report that honestly and justify the final choice by performance, robustness and complexity.

**Missing-modality evaluation:** test every fusion variant with the eye modality masked and with the speech modality masked, and compare against the unimodal baselines.

### 5.4 Bridging the domain gap
The fusion model is trained on Multi-TPC (dedicated eye tracker) but would be applied to webcam gaze estimates. These are different measurements (see DATASET_ANALYSIS §6). **Nothing below is claimed to close the gap.** These are design choices and experiments:
1. Resample everything to a **common 30 Hz grid** in both training and inference.
2. Use **relative and dynamic eye features**, not absolute angles. This is a robustness hypothesis.
3. **Degradation experiment (not a fix):** evaluate, and optionally train, on Multi-TPC gaze that has been downsampled and had noise added at the level we measure for our webcam estimator. This shows how quickly the gaze contribution disappears as gaze quality drops. It does not show transfer to webcam input.
4. Normalise speech features to reduce microphone and speaker differences, **without using future data**:
   - **Multi-TPC (turn-taking and other future prediction):** per-recording z-scoring uses causal running statistics, computed only from data up to the prediction time *t₀*. Statistics from the whole recording are never used, because they would leak future information. Fusion inference in the app uses the same causal method.
   - **Global normalisation:** statistics are fitted on the training folds only.
   - **RAVDESS (offline emotion classification):** each clip is complete before it is classified, so per-clip offline preprocessing is appropriate and unchanged (PREPROCESSING_STRATEGY §2).
5. **Status in the app:** fusion outputs on webcam input are **experimental and unvalidated**. They are shown only in a separate experimental section, never in summaries, and with the notice repeated in the PDF. Independent validation needs labelled webcam data, which this project does not have. A small consented pilot would be a qualitative sanity check only.

### 5.5 Inference interface (backend ↔ ML contract)
```python
# mba_ml/inference/pipeline.py  (interface sketch, not final code)
class AnalysisPipeline:
    def __init__(self, registry_dir: Path, device: str = "auto"): ...
    def run(self, video_path: Path | None, audio_path: Path,
            calibration: CalibrationData | None,
            progress_cb: Callable[[str, int], None]) -> AnalysisResult: ...
```
`AnalysisResult` is a typed dataclass (converted to a Pydantic schema in the backend) containing: `eye` (time series, summary features, quality metrics), `speech` (time series, summaries, per-segment emotion probabilities), `fusion` (per-window outputs and modality attention), and `model_versions`.

### 5.6 Model registry
```
model_registry/
  gaze_estimator/v1/  model.pt  config.yaml  metrics.json  MODEL_CARD.md
  speech_emotion/v1/  ...
  fusion/v1/          ...
  active.json         # {"gaze_estimator": "v1", "speech_emotion": "v1", "fusion": "v1"}
```
The `model_versions` Mongo collection mirrors this metadata so the UI can show which model produced a result. Checkpoint files are git-ignored. `metrics.json` and `MODEL_CARD.md` are committed.

---

## 6. Multimodal data flow (one analysis session)

```mermaid
sequenceDiagram
  autonumber
  actor U as Analyst
  participant FE as React app
  participant API as FastAPI
  participant DB as MongoDB
  participant ST as File storage
  participant W as Worker
  participant ML as mba_ml pipeline

  U->>FE: Create session (domain), confirm consent
  FE->>API: POST /sessions
  API->>DB: insert session (status=draft)
  U->>FE: Record (webcam+mic) or upload
  FE->>API: POST /sessions/{id}/media (multipart)
  API->>API: ffprobe validation, size/duration checks
  API->>ST: store media
  API->>DB: insert media_asset
  FE->>API: POST /sessions/{id}/analysis
  API->>DB: insert job (queued)
  loop every 2 s
    FE->>API: GET /analysis/jobs/{jobId}
    API->>DB: read job stage/progress
  end
  W->>DB: claim job (running)
  W->>ST: read media
  W->>ML: run(video, audio, calibration)
  ML->>ML: extract audio and frames (ffmpeg)
  ML->>ML: eye branch: landmarks → gaze → gaze features
  ML->>ML: speech branch: VAD → features → emotion
  ML->>ML: align on 30 Hz grid → fusion model
  ML-->>W: AnalysisResult
  W->>ST: save artifacts (heatmap PNG, feature parquet)
  W->>DB: insert analysis_result, job=completed, session=completed
  opt retention = delete
    W->>ST: delete raw media
  end
  FE->>API: GET /sessions/{id}/results
  API-->>FE: results JSON → charts
  U->>FE: Export PDF
  FE->>API: GET /reports/{id}/pdf
```

---

## 7. Recommended folder structure

```
Multimodal-Behavioural-Analysis/
├── documentation/              # Phase 1 docs, later: report, diagrams, results
├── frontend/                   # React + Vite app (see §3.1)
├── backend/                    # FastAPI app + worker (see §4.1)
├── ml/
│   ├── pyproject.toml          # installable package `mba_ml` (editable install into backend env)
│   ├── configs/                # YAML experiment configs (data, model, training)
│   ├── src/mba_ml/
│   │   ├── data/               # dataset readers: mpiifacegaze.py, ravdess.py, multitpc.py; splits.py
│   │   ├── features/           # eye/ (normalisation, gaze_features, ivt, blinks), speech/ (audio_io, vad, features)
│   │   ├── models/             # gaze_cnn.py, speech_encoder.py, temporal_encoders.py, fusion.py
│   │   ├── training/           # trainer.py, losses.py, callbacks
│   │   ├── evaluation/         # metrics.py, ablations.py, reports
│   │   ├── inference/          # pipeline.py (used by backend), registry.py
│   │   └── utils/              # seeding, logging, io
│   ├── scripts/                # prepare_*.py, train_*.py, evaluate_*.py, register_model.py
│   ├── notebooks/              # exploration only, never imported by code
│   └── tests/
├── data/                       # git-ignored except splits/
│   ├── raw/  interim/  processed/
│   └── splits/                 # committed: participant/actor/session ID lists
├── model_registry/             # checkpoints git-ignored; metrics + model cards committed
├── storage/                    # git-ignored: uploaded media + generated artifacts
├── experiments/                # git-ignored run logs; summary tables committed to documentation/
├── .gitignore
├── .env.example
└── README.md
```

---

## 8. API planning overview

Base path `/api/v1`. Responses are JSON. Errors use a single shape: `{"error": {"code": "...", "message": "...", "details": {...}}}`.

| Method | Path | Purpose | Auth |
|---|---|---|---|
| GET | `/health` | Liveness, DB connectivity, active model versions loaded | Public |
| POST | `/auth/register` | Create account | Public |
| POST | `/auth/login` | Issue session (httpOnly cookie) | Public |
| POST | `/auth/logout` | Clear session | User |
| GET | `/auth/me` | Current user | User |
| PATCH | `/users/me` | Update profile and preferences | User |
| POST | `/users/me/password` | Change password | User |
| DELETE | `/users/me` | Delete account and all data | User |
| GET | `/dashboard/summary` | Real counts and recent sessions | User |
| POST | `/sessions` | Create session `{domain, title, notes, consent}` | User |
| GET | `/sessions` | List sessions (filters: domain, status, from, to, q; pagination) | User |
| GET | `/sessions/{id}` | Session details | Owner |
| PATCH | `/sessions/{id}` | Update title, notes, question markers | Owner |
| DELETE | `/sessions/{id}` | Delete session, media, results and reports | Owner |
| POST | `/sessions/{id}/observations` | Add timestamped analyst observation | Owner |
| POST | `/sessions/{id}/calibration` | Store gaze calibration samples | Owner |
| POST | `/sessions/{id}/media` | Upload recording (multipart) | Owner |
| POST | `/sessions/{id}/analysis` | Enqueue analysis job | Owner |
| GET | `/analysis/jobs/{jobId}` | Job status, stage and progress | Owner |
| POST | `/analysis/jobs/{jobId}/retry` | Retry a failed job | Owner |
| GET | `/sessions/{id}/results` | Full analysis result | Owner |
| GET | `/sessions/{id}/artifacts/{name}` | Generated images (heatmaps), streamed after an ownership check | Owner |
| POST | `/sessions/{id}/reports` | Generate a report snapshot | Owner |
| GET | `/reports/{id}` | Report JSON | Owner |
| GET | `/reports/{id}/pdf` | PDF download | Owner |
| GET | `/models` | Active model versions, metrics and model-card summaries | User |

The OpenAPI docs are generated automatically by FastAPI at `/docs`, and are available in development only.

---

## 9. Database design overview (MongoDB)

| Collection | Key fields | Indexes |
|---|---|---|
| `users` | `_id`, `email` (unique, lower-cased), `password_hash`, `name`, `preferences {theme, default_domain, retain_media}`, `created_at`, `updated_at` | `email` unique |
| `sessions` | `_id`, `user_id`, `domain` (enum), `title`, `notes`, `status` (draft, processing, completed, failed), `consent {given, given_at, subject_label}`, `question_markers [{t, label}]`, `observations [{t, text, created_at}]`, `calibration_id`, `latest_result_id`, `created_at`, `updated_at` | `(user_id, created_at desc)`, `(user_id, domain, status)` |
| `media_assets` | `_id`, `session_id`, `user_id`, `kind` (video or audio), `storage_path`, `mime`, `codec_info`, `duration_s`, `size_bytes`, `sha256`, `deleted_at` | `session_id` |
| `analysis_jobs` | `_id`, `session_id`, `user_id`, `status`, `stage`, `progress`, `error {code, message}`, `attempts`, `worker_id`, `queued_at`, `started_at`, `finished_at` | `(status, queued_at)`, `session_id` |
| `analysis_results` | `_id`, `session_id`, `job_id`, `model_versions {gaze, speech, fusion}`, `quality {face_ratio, speech_ratio, ...}`, `eye {summary, series_ref}`, `speech {summary, segments[], series_ref}`, `fusion {windows_ref, summary, attention}`, `created_at` | `session_id` |
| `reports` | `_id`, `session_id`, `user_id`, `result_id`, `domain`, `snapshot` (frozen report JSON), `pdf_path`, `created_at` | `(user_id, created_at desc)` |
| `model_versions` | `_id`, `name`, `version`, `task`, `training_data`, `metrics`, `model_card_path`, `active`, `registered_at` | `(name, version)` unique |
| `audit_logs` | `_id`, `user_id`, `action`, `target`, `ip`, `at` | `(user_id, at)`, TTL on `at` (for example 180 days) |

**Large arrays** such as frame-level time series are **not** stored inside Mongo documents, because a document can be at most 16 MB. They are saved as compressed Parquet or NPZ files in `storage/artifacts/` and referenced through `*_ref` fields. Charts get downsampled series from the API.

---

## 10. Security and privacy

### 10.1 Security controls
| Area | Control |
|---|---|
| Passwords | Argon2id (or bcrypt) hashing, with a minimum length and a check against common passwords |
| Sessions | Short-lived JWT access token in an **httpOnly, Secure, SameSite=Lax cookie**, plus a refresh token with rotation. No token is kept in localStorage. |
| CSRF | SameSite cookie plus a double-submit CSRF token header on state-changing requests |
| Authorisation | Every resource query is filtered by `user_id`. Ownership is checked in the service layer, not only in the UI. Missing and forbidden resources both return 404, so IDs cannot be enumerated. |
| Input validation | Pydantic schemas with field limits. Domain and status values are enums. Mongo queries are built from typed values only, never from raw user dicts, to prevent operator injection. |
| Uploads | Size limit (for example 200 MB), duration limit (for example 10 minutes), ffprobe verification, server-generated filenames, storage outside any static-served folder, and no execution of uploaded content |
| Rate limiting | Login, register and upload endpoints |
| CORS | Only the frontend origin is allowed, with credentials |
| Secrets | `.env` (git-ignored) loaded via pydantic-settings. A `.env.example` with dummy values is committed. |
| Errors | No stack traces in API responses. Errors are logged server-side with a request ID. |
| Logging | Structured logs. **Never log** passwords, tokens or raw media paths together with personal data. |
| Dependencies | Pinned versions, with `pip-audit` and `npm audit` run in each phase |

### 10.2 Privacy (face video and voice are biometric personal data)
1. **Informed consent** is recorded per session before capture. The UI explains what is processed and how long it is kept.
2. **Data minimisation:** raw media is deleted after analysis by default. Only derived features and the report are kept.
3. **User control:** sessions and the whole account can be deleted, which removes the files as well as the database records.
4. **Local processing:** all inference runs on our own server. No media is sent to third-party APIs.
5. **Pseudonymous subject labels:** the subject is identified by a label the user chooses, not necessarily a real name.
6. **Dataset compliance:** dataset images and audio are never shown in the app or committed to the repository.
7. If this were deployed to real users in India, it would need to follow the Digital Personal Data Protection Act, 2023 (purpose limitation, consent notices, erasure). This applies to the B.Tech demo only in principle, but the design follows it anyway.

### 10.3 Ethical safeguards in the product
See REQUIREMENTS §5. The scope notices and wording rules are enforced in shared components (`ScopeNotice`, the indicator formatting utilities), so the domain pages cannot leave them out.
