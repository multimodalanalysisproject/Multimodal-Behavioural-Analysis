# Multimodal Behavioural Feature Extraction Using Eye Tracking and Speech Analysis Based on Deep Learning

A final-year B.Tech research project. It is a full-stack web application that extracts eye-gaze and speech features from recordings and combines them with a multimodal deep learning model.

> **Status: Phase 3 (dataset verification and planning).** No models have been trained, and no analysis features exist yet. See [documentation/DEVELOPMENT_ROADMAP.md](documentation/DEVELOPMENT_ROADMAP.md).
>
> **Scope:** the platform reports experimental behavioural indicators. It does **not** detect deception, diagnose any condition or estimate cognitive workload. See [documentation/PROJECT_OVERVIEW.md](documentation/PROJECT_OVERVIEW.md).

## Repository layout

| Path | Contents |
|---|---|
| `documentation/` | Requirements, architecture, dataset analysis, technology decisions, roadmap |
| `frontend/` | React + Vite single-page app (SCSS, React Router, Axios, Chart.js, Framer Motion) |
| `backend/` | FastAPI API and (later) the analysis worker |
| `ml/` | `mba_ml` Python package: datasets, features, models, training, evaluation, inference |
| `data/` | Datasets (**git-ignored**). Only `data/splits/` (ID lists) is committed. |
| `model_registry/` | Model checkpoints (git-ignored) with committed metrics and model cards |
| `storage/` | Uploaded media and generated artifacts (git-ignored, created at runtime) |

## Prerequisites

| Tool | Version used | Install |
|---|---|---|
| uv | 0.13.x | `brew install uv` |
| Python | 3.12 (installed by uv, separate from the system Python) | `uv python install 3.12` |
| Node.js / npm | 26.x / 11.x | already installed |
| MongoDB Community | 8.x | `brew install mongodb-community` (already installed) |
| ffmpeg | any recent | `brew install ffmpeg` (already installed) |

## Setup (first time)

```bash
# Python: backend + ML in one shared .venv (uv workspace)
uv sync --all-packages

# Frontend
cd frontend && npm install && cd ..

# Environment files (edit as needed; never commit the copies)
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env.local

# MongoDB as a background service (stop with: brew services stop mongodb-community)
brew services start mongodb-community
```

## Run (development)

Run each of these in its own terminal, from the repository root:

```bash
uv run --directory backend uvicorn app.main:app --reload --port 8000   # API: http://localhost:8000/api/v1/health, docs: /docs
cd frontend && npm run dev                                             # App: http://localhost:5173
```

## Checks

```bash
uv run pytest                                  # backend + ML tests
uv run ruff check backend ml && uv run ruff format --check backend ml
uv run python -m mba_ml.utils.env_check        # verifies every ML library actually works
uv run python -m mba_ml.data.verify            # checks downloaded datasets (see data/README.md)

cd frontend
npm test                                       # Vitest + React Testing Library
npm run lint && npm run lint:styles && npm run format:check
npm run build
```

## Datasets and attribution

Datasets are **not** included and must never be committed. Download and verification steps are in [data/README.md](data/README.md). Licences and citations are in [documentation/DATASET_LICENSING_AND_ATTRIBUTION.md](documentation/DATASET_LICENSING_AND_ATTRIBUTION.md).

- **MPIIFaceGaze**: Zhang, Sugano, Fritz, Bulling. "It's Written All Over Your Face: Full-Face Appearance-Based Gaze Estimation", CVPRW 2017. DOI 10.18419/DARUS-3240. CC BY-NC-SA 4.0, non-commercial scientific use only.
- **RAVDESS**: Livingstone & Russo (2018), PLoS ONE 13(5): e0196391. DOI 10.5281/zenodo.1188976. CC BY-NC-SA 4.0.
- **Multi-TPC**: Lee & Deng, University of Houston. DOI 10.5281/zenodo.17935560. Data CC BY 4.0. Processing scripts MIT.

Because two of the datasets are licensed for non-commercial use only, this project and any models trained on them are for non-commercial academic use.
