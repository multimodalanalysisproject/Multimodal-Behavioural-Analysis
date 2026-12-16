# Dataset Compatibility

Phase 3 (2026-12-16). This document builds on [DATASET_ANALYSIS.md §4 and §6](DATASET_ANALYSIS.md) from Phase 1, using the Phase 3 evidence.

## 1. Compatibility matrix

| Question | MPIIFaceGaze | RAVDESS | Multi-TPC |
|---|---|---|---|
| Eye processing | **Yes**: appearance-based gaze estimation from face images | No | **Yes**: eye-tracker gaze time series (head-relative angles, 60 Hz) |
| Speech processing | No | **Yes**: acted emotional speech | **Yes**: spontaneous conversational speech (44.1 kHz). Usability of the 02-11-2022 sessions is pending. |
| Synchronized multimodal fusion | No | No | **Yes, the only option.** Gaze, audio and labels from the same person at the same time. |
| Independent modality experiments | Yes (eye) | Yes (speech) | Yes (eye-only and speech-only baselines on the same windows) |
| Labels | Gaze direction | Emotion, intensity | Speaking state, gaze target, nod and shake (algorithmic) |
| Temporal data | No | Within clips only (about 3–4 s) | Yes, sessions of many minutes |
| Person-level identifiers | `pXX` | Actor 01–24 | Seat slot only. **Person identity unknown.** |
| Licence | CC BY-NC-SA 4.0 | CC BY-NC-SA 4.0 | CC BY 4.0 |

## 2. Which combinations are invalid

| Combination | Verdict | Reason |
|---|---|---|
| MPIIFaceGaze image + RAVDESS clip as one "multimodal sample" | **Invalid** | Different people, different times. Pairing them would create observations that never happened. |
| Training one fusion model on samples pooled across datasets | **Invalid** | The label spaces don't overlap (gaze vector, emotion, conversation state). There is no common target. |
| RAVDESS emotion labels used as targets on Multi-TPC speech | **Invalid** | Multi-TPC has no emotion labels. The RAVDESS model can be *applied* to it, but its outputs cannot be *evaluated* there. |
| MPIIFaceGaze-trained gaze estimator applied to Multi-TPC | **Not possible** | Multi-TPC releases no video or face images |
| **Valid:** pre-training the speech encoder on RAVDESS, then fine-tuning on Multi-TPC | Valid, as transfer learning | Disclose it, and compare against random initialisation |

## 3. Domain differences

| Aspect | MPIIFaceGaze | RAVDESS | Multi-TPC | Our app (deployment) |
|---|---|---|---|---|
| People | Laptop users in daily life | 24 actors, North American English | Small-group volunteers, mostly native to the USA (author statement) | Unknown users |
| Setting | Everyday, varied lighting | Studio | Lab, three seated people, mocap suits, eye trackers | Laptop webcam and mic, one person facing a screen |
| Speech | — | Acted, 2 fixed sentences, studio microphone | Spontaneous conversation, one track per participant | Spontaneous, laptop mic, room noise |
| Gaze source | Webcam image → gaze vector (camera frame) | — | Head-mounted tracker → scene-camera pixels → head-relative angles | Webcam image → gaze vector (camera frame) |
| Sampling | Still images | 48 kHz | 60 Hz gaze; 44.1 kHz audio | ~25–30 fps video; 16 kHz after resampling |
| Interaction | None | None | Three-party conversation | Usually one person, possibly an interviewer |

## 4. Dedicated eye tracker vs webcam gaze estimation

The detailed comparison is in [DATASET_ANALYSIS.md §6](DATASET_ANALYSIS.md#6-dedicated-eye-tracker-vs-webcam-gaze-estimation). Phase 3 adds one important finding from the authors' code.

**Multi-TPC gaze is head-relative.** It comes from a head-mounted tracker's scene-camera pixel coordinates, converted to angles with an assumed 92°×67° field of view. Our webcam estimator produces gaze in **camera coordinates**, where head rotation and eye rotation are combined. So the two differ in three ways:

1. **Measurement principle**: infrared eye tracking vs appearance-based estimation.
2. **Reference frame**: eye-in-head vs eye-plus-head in camera space. When a Multi-TPC participant turns their head to look at someone, the head-relative angle can stay small. In a webcam estimate, the same look appears as a large change.
3. **Conversion assumptions**: the Multi-TPC angles depend on an assumed field of view and image centre, with unknown calibration error.

**Consequence:** models trained on Multi-TPC gaze are **not** interchangeable with webcam gaze. Webcam-based fusion stays **experimental** until it is validated independently, and research claims are limited to Multi-TPC eye-tracker data (DATASET_ANALYSIS §6).

## 5. Limitations for real webcam and microphone deployment

| Limitation | Effect | Handling |
|---|---|---|
| Gaze reference-frame mismatch (§4) | Fusion inputs on webcam data differ systematically from training inputs | Webcam fusion is shown only in an "Experimental" section |
| No head pose in the Multi-TPC fusion inputs (mocap isn't used) | The model can't learn head-turn behaviour from mocap that the app could reproduce | Acceptable. The app may compute head pose from MediaPipe, but it is not a fusion input. |
| Three-party seating vs single-person webcam | "Left or right listener" has no meaning in the app | Gaze-target labels are not used as app outputs |
| Crosstalk on per-participant microphones (PENDING) vs one laptop mic that hears everyone | The speech-channel input differs | Report the crosstalk level. The app records only the user's mic. |
| RAVDESS acted speech vs natural speech | Emotion predictions generalise poorly | Wording: "similarity to acted emotion categories", plus test metrics and a caveat |
| Automatic-caption labels (Multi-TPC) | Label noise in the training targets | Measure it against audio energy and a small manual sample (Task C gate C3), and report it |
| Small number of sessions (23) and unknown identities | High-variance estimates and possible identity leakage. **Participant-independent generalization cannot be claimed.** | Leave-one-date-out (primary), session-grouped k-fold (sensitivity analysis), confidence intervals, and the required wording in [MULTITPC_VERIFICATION_PROTOCOL.md §2](MULTITPC_VERIFICATION_PROTOCOL.md#2-participant-identity-i-8) |
