# Project Overview

**Title:** Multimodal Behavioural Feature Extraction Using Eye Tracking and Speech Analysis Based on Deep Learning
**Type:** Final-year B.Tech project. A research-oriented, full-stack AI web application.
**Status:** Phase 1 (Planning and Architecture). Last updated 2026-12-16.

---

## 1. What we are building

A web platform that takes a recording of a person (webcam video plus microphone audio) and:

1. Extracts **eye/gaze behaviour**, such as gaze direction over time, gaze dispersion, gaze-shift rate, blink rate and on-screen gaze distribution.
2. Extracts **speech behaviour**, such as pitch, energy, MFCCs, spectral features, pauses, speaking rate and speech emotion class probabilities.
3. Combines both through **one shared multimodal deep learning model**, which learns a joint behavioural representation and produces the outputs its training labels support.
4. Presents the results through three **domain workflows**: Interview Analysis, Investigation Analysis and Clinical Assessment. All three use the same AI pipeline and differ only in workflow, wording and report layout.

## 2. The research question

> Does an attention-based fusion of eye-gaze and speech representations predict conversational behaviour better than either modality alone, and better than simple early or late fusion? Does it stay useful when one modality is missing?

We answer this by training and comparing five models on the same synchronized data:

| # | Model | Input |
|---|-------|-------|
| 1 | Eye-only | Gaze features |
| 2 | Speech-only | Speech features |
| 3 | Early fusion | Concatenated features → one encoder |
| 4 | Late fusion | Separate encoders → combined predictions |
| 5 | Attention fusion | Separate encoders → cross-modal attention → shared representation |

## 3. The three datasets and their roles

| Dataset | Role in project | What it can train/evaluate |
|---|---|---|
| **MPIIFaceGaze** | Webcam gaze estimator | Face image → 3D gaze direction (pitch/yaw). Used at inference time to turn webcam video into a gaze signal. |
| **RAVDESS** | Speech emotion model | Speech audio → one of 8 acted emotion categories. Used to pre-train and evaluate the speech encoder. |
| **Multi-TPC** | **Primary fusion dataset** | Synchronized eye-tracker gaze, audio, transcripts and conversational annotations from three-party conversations. Used to train and compare the five fusion models. |

These datasets come from **different people and different recording setups**. We never pair a RAVDESS clip with an MPIIFaceGaze image as if they were the same person at the same moment. Only Multi-TPC provides genuinely synchronized gaze and speech. See [DATASET_ANALYSIS.md](DATASET_ANALYSIS.md).

## 4. What the platform will and will not claim

The platform **will** report:
- Measured, descriptive signals (for example "mean pitch 182 Hz" or "gaze-shift rate 0.8 per second"), with how they were computed.
- Model outputs that have a trained, evaluated model behind them, together with that model's test-set performance and known limitations.

The platform **will not** claim:
- That anyone is lying, truthful, guilty or innocent. No dataset here contains deception labels.
- Any medical or psychiatric diagnosis. No dataset here contains clinical labels.
- Cognitive workload scores. No dataset here contains workload labels. The clinical workflow shows descriptive attention-related measurements only.
- Any output that a trained and evaluated model does not produce. There will be no placeholder or random "AI scores".

Every report carries a visible notice that outputs are experimental research indicators.

## 5. Phase 1 documents

| Document | Contents |
|---|---|
| [REQUIREMENTS.md](REQUIREMENTS.md) | Functional and non-functional requirements, scope, ethical constraints |
| [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) | Layered architecture, frontend, backend, AI/ML, data flow diagrams, folder structure, API plan, database design, security and privacy |
| [DATASET_ANALYSIS.md](DATASET_ANALYSIS.md) | Verified dataset facts, compatibility analysis, limitations, licences, split strategy |
| [TECHNOLOGY_DECISIONS.md](TECHNOLOGY_DECISIONS.md) | Stack choices with reasons, alternatives considered, local environment requirements |
| [DEVELOPMENT_ROADMAP.md](DEVELOPMENT_ROADMAP.md) | Phases 1–10 with tasks, deliverables and acceptance criteria |

## 6. Phase 1 review outcome (approved with clarifications)

The team approved the architecture and plan, with these clarifications, which are now part of the plan:

1. **Turn-taking target.** The exact Multi-TPC annotations must be verified before the target is final. A provisional definition is in [DATASET_ANALYSIS.md §5.1](DATASET_ANALYSIS.md#51-prediction-target-provisional-definition). A **speech-only baseline** is the reference, and the gaze contribution is tested with a pre-defined criterion ([§5.2](DATASET_ANALYSIS.md#52-baselines-and-how-we-test-whether-gaze-contributes)). If gaze does not help, we report that.
2. **Webcam vs eye tracker.** Noise augmentation is **not** treated as solving the domain gap. The differences are documented in [DATASET_ANALYSIS.md §6](DATASET_ANALYSIS.md#6-dedicated-eye-tracker-vs-webcam-gaze-estimation). Webcam-based fusion stays **experimental until independently validated**. In the app it appears only in a separate experimental section.
3. **Dataset verification first.** Session inventory, annotation labels, timestamps, missing values and label distributions are checked as the first task of Phase 3 ([§5.3](DATASET_ANALYSIS.md#53-phase-3-verification-checklist-the-first-task-of-phase-3)). Splits are participant-independent for MPIIFaceGaze and RAVDESS ([§7](DATASET_ANALYSIS.md#7-data-leakage-controls)). Multi-TPC does not identify its participants, so it uses leave-one-date-out evaluation and **no participant-independent claim is made** ([MULTITPC_VERIFICATION_PROTOCOL.md](MULTITPC_VERIFICATION_PROTOCOL.md#2-participant-identity-i-8)). *(Updated in Phase 3.)*
4. **All three domains stay**, with outputs limited to what the datasets and experiments support.
5. **Python 3.12** in a uv-managed environment ([TECHNOLOGY_DECISIONS.md TD-19/TD-20](TECHNOLOGY_DECISIONS.md)).
