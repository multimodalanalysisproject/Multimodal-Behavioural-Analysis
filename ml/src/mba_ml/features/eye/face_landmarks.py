"""MediaPipe Face Landmarker and its mapping to the six MPIIFaceGaze landmarks.

MediaPipe returns 478 face-mesh points (468 mesh + 10 iris) in normalised image coordinates. The
MPIIFaceGaze annotations (and the face model in `head_pose`) use six points, in image order for a
non-mirrored image:

    MPII point            subject's               MediaPipe index
    1 eye corner (left)   right eye, outer        33
    2 eye corner          right eye, inner        133
    3 eye corner          left eye, inner         362
    4 eye corner (right)  left eye, outer         263
    5 mouth (left)        right mouth corner      61
    6 mouth (right)       left mouth corner       291

The correspondence is by anatomy only. The two landmark definitions were not produced by the same
annotator or model, so they are NOT assumed to coincide:
- At run time every mapped set is checked (`check_six_points`): finite, inside the image, a
  plausible eye-corner spacing, the dataset's own V8 landmark-order rule and a mirrored-input
  check.
- Offline, `mapping_validation_report` runs the landmarker on MPIIFaceGaze images and measures the
  offset of each mapped point from the annotation and its effect on the normalisation
  (see WEBCAM_GAZE_PIPELINE.md and data/metadata/verification/mediapipe_mpii_mapping.json).

Running modes. MediaPipe's VIDEO mode tracks: each result seeds the next frame's search. That is
right for consecutive webcam frames and wrong for unrelated still images, where the carried-over
state makes the landmarker miss faces or return the previous image's face. So:
- `MediaPipeFaceLandmarker(..., running_mode="image")` processes every image independently (no
  state); `mapping_validation_report` refuses any other detector.
- `running_mode="video"` is for consecutive frames only. For live inference wrap it in
  `GuardedFaceLandmarker`, which cross-checks the tracker against independent IMAGE-mode detections
  (see its docstring for what it does NOT catch).

The detector is behind a small protocol (`LandmarkDetector`) so tests can replace MediaPipe.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from mba_ml.data.verify import REPO_ROOT, data_dir
from mba_ml.features.eye.mpiifacegaze_prep import landmark_order_severity

MEDIAPIPE_POINTS = 478  # face mesh with iris refinement
MPII_TO_MEDIAPIPE = (33, 133, 362, 263, 61, 291)
MPII_POINT_NAMES = (
    "right_eye_outer",
    "right_eye_inner",
    "left_eye_inner",
    "left_eye_outer",
    "mouth_right",
    "mouth_left",
)
MIN_EYE_SPAN_PX = 40.0  # outer eye corners closer than this: face too small for a 224 px crop
MAPPING_REPORT_PATH = (
    REPO_ROOT / "data" / "metadata" / "verification" / "mediapipe_mpii_mapping.json"
)
RUNNING_MODES = ("image", "video")

# The verified model file (downloaded 2026-12-24; size and MD5 match the GCS object metadata,
# x-goog-hash md5=sOcnSQehZEQE/vZrKN1thQ==; Google publishes no SHA-256, this one is ours).
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
    "float16/1/face_landmarker.task"
)
FACE_LANDMARKER_SIZE = 3_758_596
FACE_LANDMARKER_MD5 = "b0e7274907a1644404fef66b28dd6d85"
FACE_LANDMARKER_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"

MAPPING_SEED = 20261224
MAPPING_PER_PARTICIPANT = 40


class LandmarkDetector(Protocol):
    def detect(self, frame_rgb: np.ndarray, timestamp_ms: int) -> np.ndarray | None:
        """(478, 3) landmarks in pixels (x, y) plus MediaPipe's relative depth, or None."""


@dataclass
class LandmarkCheck:
    ok: bool
    reason: str | None = None  # why the set is unusable
    flags: list[str] = field(default_factory=list)  # usable but noteworthy


def to_pixels(normalized: np.ndarray, width: int, height: int) -> np.ndarray:
    """MediaPipe normalised (x, y, z) -> pixels; z is scaled by the width, as MediaPipe defines."""
    lm = np.asarray(normalized, np.float64).reshape(-1, 3).copy()
    lm[:, 0] *= width
    lm[:, 1] *= height
    lm[:, 2] *= width
    return lm


def six_points(landmarks: np.ndarray) -> np.ndarray:
    """(478, >=2) MediaPipe landmarks -> (6, 2) points in the MPIIFaceGaze order."""
    lm = np.asarray(landmarks, np.float64)
    if lm.ndim != 2 or lm.shape[0] < MEDIAPIPE_POINTS - 10 or lm.shape[1] < 2:
        raise ValueError(f"expected (478, 2+) landmarks, got {lm.shape}")
    return lm[list(MPII_TO_MEDIAPIPE), :2].copy()


def check_six_points(points: np.ndarray, image_size: tuple[int, int]) -> LandmarkCheck:
    """Run-time validation of a mapped set; see the module docstring."""
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    if pts.shape != (6, 2) or not np.isfinite(pts).all():
        return LandmarkCheck(False, "non_finite")
    w, h = image_size
    if ((pts < 0) | (pts >= [w, h])).any():
        return LandmarkCheck(False, "outside_image")
    span = float(np.linalg.norm(pts[3] - pts[0]))
    if span < MIN_EYE_SPAN_PX:
        return LandmarkCheck(False, "face_too_small")
    # A mirrored (selfie-view) frame puts the subject's right eye on the image right.
    if pts[0, 0] > pts[3, 0]:
        return LandmarkCheck(False, "mirrored_input")
    severity = landmark_order_severity(pts[None])[0]
    if severity == "severe":
        return LandmarkCheck(False, "landmark_order_severe")
    return LandmarkCheck(True, None, [f"landmark_order_{severity}"] if severity else [])


def file_digests(path: str | Path) -> dict:
    """Size, MD5 and SHA-256 of a file, read in chunks."""
    md5, sha = hashlib.md5(), hashlib.sha256()  # noqa: S324 - MD5 only to compare with GCS
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
    return {"size": Path(path).stat().st_size, "md5": md5.hexdigest(), "sha256": sha.hexdigest()}


class MediaPipeFaceLandmarker:
    """MediaPipe Tasks Face Landmarker (one face). Needs the .task model file.

    running_mode="image": every call is independent; the timestamp is ignored. Use it for still
    images and for verification. running_mode="video": tracking across calls with strictly
    increasing timestamps; consecutive frames of one video only.

    Download (not done by this code): FACE_LANDMARKER_URL; verify against FACE_LANDMARKER_SHA256.
    """

    def __init__(
        self,
        model_path: str | Path,
        running_mode: str = "video",
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        if running_mode not in RUNNING_MODES:
            raise ValueError(f"running_mode must be one of {RUNNING_MODES}, got {running_mode!r}")
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"MediaPipe face landmarker model not found: {model_path}")
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import (
            FaceLandmarker,
            FaceLandmarkerOptions,
            RunningMode,
        )

        self.running_mode = running_mode
        self.config = {
            "running_mode": running_mode.upper(),
            "num_faces": 1,
            "min_face_detection_confidence": min_detection_confidence,
            "min_face_presence_confidence": min_presence_confidence,
            "min_tracking_confidence": min_tracking_confidence,
        }
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.IMAGE if running_mode == "image" else RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self.model_path = model_path

    def detect(self, frame_rgb: np.ndarray, timestamp_ms: int) -> np.ndarray | None:
        import mediapipe as mp

        h, w = frame_rgb.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb))
        if self.running_mode == "image":
            result = self._landmarker.detect(image)
        else:
            result = self._landmarker.detect_for_video(image, int(timestamp_ms))
        if not result.face_landmarks:
            return None
        face = result.face_landmarks[0]
        return to_pixels(np.array([[p.x, p.y, p.z] for p in face]), w, h)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> MediaPipeFaceLandmarker:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ----------------------------------------------------------------------------------------------
# Stale-tracking protection for live (VIDEO-mode) inference


@dataclass(frozen=True)
class TrackingGuardConfig:
    """Thresholds of `GuardedFaceLandmarker`, all relative to the outer-eye-corner span.

    max_disagreement_rel: tracked vs independent six points, largest point distance. Independent
        IMAGE-mode detections differ from the dataset annotations by at most 0.067 spans at p95
        (max 0.20) on 596 still images, while the stale VIDEO-mode sets seen on still images were
        0.25-0.80 spans off. 0.15 sits between; it has NOT been tuned on webcam footage.
    max_jump_rel: a move larger than this between consecutive tracked frames triggers an
        immediate check (fast head motion or a stale track snapping back).
    verify_every: tracked frames between routine checks (15 = 0.5 s at 30 fps).
    verify_no_face: also check frames where the tracker finds no face (the tracker was seen to
        miss a face that a fresh detection finds).
    """

    verify_every: int = 15
    max_disagreement_rel: float = 0.15
    max_jump_rel: float = 0.5
    verify_no_face: bool = True

    def __post_init__(self) -> None:
        if self.verify_every < 1:
            raise ValueError("verify_every must be >= 1")
        if not (self.max_disagreement_rel > 0 and self.max_jump_rel > 0):
            raise ValueError("thresholds must be positive")


GUARD_FLAGS = (
    "tracking_verified",  # checked against an independent detection and agreed
    "stale_tracking_corrected",  # disagreed: independent result used, tracker reset
    "tracking_lost_recovered",  # tracker found no face, independent detection did; tracker reset
    "tracking_unconfirmed",  # tracker found a face, independent detection did not: frame dropped
)


def _span(points: np.ndarray) -> float:
    return float(np.linalg.norm(points[3] - points[0]))


def _six_or_none(landmarks: np.ndarray | None) -> np.ndarray | None:
    if landmarks is None:
        return None
    try:
        pts = six_points(landmarks)
    except (TypeError, ValueError):
        return None
    return pts if np.isfinite(pts).all() and _span(pts) > 0 else None


def disagreement_rel(a: np.ndarray, b: np.ndarray) -> float:
    """Largest distance between two six-point sets, relative to b's outer-eye-corner span."""
    return float(np.linalg.norm(a - b, axis=1).max() / _span(b))


class GuardedFaceLandmarker:
    """VIDEO-mode tracking, cross-checked against independent IMAGE-mode detections.

    Each frame goes to the tracker. The result is verified by an independent detection on the same
    frame when: it is the first face after a frame without one (re-acquisition), the six points
    moved by more than max_jump_rel spans since the previous frame, verify_every tracked frames
    have passed since the last check, or (verify_no_face) the tracker found no face. Outcomes are
    in `last_flags` (see GUARD_FLAGS) and counted in `counts`.

    `last_disagreement_rel` is the measured disagreement of the frame's check: the largest
    distance between corresponding six points of the tracked and the independent result, in
    units of the independent result's outer-eye-corner span (`disagreement_rel`). It is a number
    only when a check ran and both results had valid six points (outcomes tracking_verified and
    stale_tracking_corrected); otherwise NaN: no check was due, the tracker had no usable points
    (tracking_lost_recovered, or neither found a face), or the independent detection had none
    (tracking_unconfirmed). It is logged for later threshold review only; the decision still uses
    max_disagreement_rel exactly as before. After a correction, recovery or
    unconfirmed track the tracker is replaced by a fresh one (`tracker_factory()`), so no tracking
    state survives it.

    Limitations (each has a test in test_webcam_features.py; do not assume more):
    - Between routine checks a stale track that does not jump passes unflagged, for up to
      verify_every - 1 frames.
    - Drift smaller than max_disagreement_rel is never flagged.
    - If the tracker and the independent detection agree on the wrong face (for example another
      person, or a face-like pattern), nothing is flagged: the check is consistency, not truth.
    - The independent detection can itself miss a face that is there; the frame is then dropped
      as tracking_unconfirmed (a false rejection).
    - Each check costs a second full detection on that frame.
    - The thresholds come from still images; they are untested on webcam footage.
    """

    running_mode = "video"

    def __init__(
        self,
        tracker_factory: Callable[[], LandmarkDetector],
        verifier: LandmarkDetector,
        config: TrackingGuardConfig | None = None,
    ) -> None:
        if getattr(verifier, "running_mode", None) != "image":
            raise ValueError("the verifier must be an independent (running_mode='image') detector")
        self._factory = tracker_factory
        self.tracker = tracker_factory()
        self.verifier = verifier
        self.config = config or TrackingGuardConfig()
        self.last_flags: tuple[str, ...] = ()
        self.last_disagreement_rel: float = float("nan")
        self.counts: Counter = Counter()
        self._prev: np.ndarray | None = None
        self._since_check = 0

    def _reset_tracker(self) -> None:
        close = getattr(self.tracker, "close", None)
        if close is not None:
            close()
        self.tracker = self._factory()
        self.counts["tracker_resets"] += 1

    def _verify(self, frame_rgb: np.ndarray, timestamp_ms: int) -> np.ndarray | None:
        self.counts["checks"] += 1
        self._since_check = 0
        return self.verifier.detect(frame_rgb, timestamp_ms)

    def _finish(self, result, flags=()):
        self.last_flags = tuple(flags)
        for f in flags:
            self.counts[f] += 1
        self._prev = _six_or_none(result)
        return result

    def detect(self, frame_rgb: np.ndarray, timestamp_ms: int) -> np.ndarray | None:
        self.counts["frames"] += 1
        self.last_flags = ()
        self.last_disagreement_rel = float("nan")
        tracked = self.tracker.detect(frame_rgb, timestamp_ms)
        pts = _six_or_none(tracked)
        if pts is None:
            if tracked is None and not self.config.verify_no_face:
                return self._finish(None)
            fresh = self._verify(frame_rgb, timestamp_ms)
            if fresh is None:
                return self._finish(tracked)
            self._reset_tracker()
            return self._finish(fresh, ["tracking_lost_recovered"])

        self._since_check += 1
        due = (
            self._prev is None
            or disagreement_rel(pts, self._prev) > self.config.max_jump_rel
            or self._since_check >= self.config.verify_every
        )
        if not due:
            return self._finish(tracked)
        fresh = self._verify(frame_rgb, timestamp_ms)
        fresh_pts = _six_or_none(fresh)
        if fresh_pts is None:
            self._reset_tracker()
            return self._finish(None, ["tracking_unconfirmed"])
        disagreement = disagreement_rel(pts, fresh_pts)
        self.last_disagreement_rel = disagreement
        if disagreement > self.config.max_disagreement_rel:
            self._reset_tracker()
            return self._finish(fresh, ["stale_tracking_corrected"])
        return self._finish(tracked, ["tracking_verified"])

    def close(self) -> None:
        for d in (self.tracker, self.verifier):
            close = getattr(d, "close", None)
            if close is not None:
                close()

    def __enter__(self) -> GuardedFaceLandmarker:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ----------------------------------------------------------------------------------------------
# Offline validation of the mapping on MPIIFaceGaze images (read-only)

METHODOLOGY = (
    "Sample: for each participant in order, numpy default_rng(seed).choice(n_images, "
    "per_participant, replace=False) over the annotation rows, sorted; one generator for the "
    "whole run, so the sample is fixed by the seed. V9-excluded images stay in the sample and "
    "are also reported separately (not_excluded_only).",
    "Detection: MediaPipe Face Landmarker in IMAGE mode, one face, confidences as recorded in "
    "'detector'; every image is processed independently, so no tracking state passes between "
    "unrelated images. A detector that does not declare running_mode 'image' is refused.",
    "Mapping: the six MediaPipe points MPII_TO_MEDIAPIPE, checked with check_six_points (the "
    "run-time check). 'usable' = face found and the check passes; ordering flags are the V8 "
    "minor/moderate flags on usable sets.",
    "Offsets: Euclidean pixel distance between each mapped point and the dataset annotation, "
    "also divided by the annotated outer-eye-corner span; usable sets only.",
    "Crop alignment: head pose by estimate_head_pose (the webcam PnP) from the annotated and "
    "from the mapped points, both with the participant's calibrated camera; then the angle "
    "between the two normalisation rotations (V1 method), the face-centre shift in mm and the "
    "relative change of face distance (crop scale). Usable sets where both poses exist.",
    "Pipeline pose check: whether the mapped-point pose would pass the webcam pipeline's "
    "reprojection (max_reprojection_rel x eye span) and face-distance checks.",
    "Read-only: images, annotations, calibration and the exclusions file are only read.",
)


def _summary(values) -> dict | None:
    v = np.asarray([x for x in values if x is not None], np.float64)
    if not v.size:
        return None
    q = np.quantile(v, [0.5, 0.9, 0.95, 0.99])
    return {
        "n": int(v.size),
        "mean": round(float(v.mean()), 4),
        "median": round(float(q[0]), 4),
        "p90": round(float(q[1]), 4),
        "p95": round(float(q[2]), 4),
        "p99": round(float(q[3]), 4),
        "max": round(float(v.max()), 4),
    }


def _rate(a: int, b: int) -> float | None:
    return round(a / b, 4) if b else None


def mapping_validation_report(
    detector: LandmarkDetector,
    raw_root: Path,
    per_participant: int = MAPPING_PER_PARTICIPANT,
    seed: int = MAPPING_SEED,
    participants: tuple[str, ...] | None = None,
    *,
    exclusions: set[tuple[str, str]] | None = None,
    model: dict | None = None,
) -> dict:
    """Mapped MediaPipe points vs the MPIIFaceGaze annotations, on a random sample of images.

    `detector` must declare running_mode == "image" (independent per image); see METHODOLOGY.
    `exclusions` (participant, image_path) marks V9-excluded images; `model` is recorded as given.
    """
    if getattr(detector, "running_mode", None) != "image":
        raise ValueError(
            "mapping validation needs an independent still-image detector (running_mode='image'); "
            "a tracking (VIDEO-mode) detector carries state between unrelated images"
        )
    from mba_ml.features.eye import mpiifacegaze_prep as prep
    from mba_ml.features.eye.head_pose import (
        FACE_DISTANCE_RANGE_MM,
        MAX_REPROJECTION_REL,
        CameraModel,
        estimate_head_pose,
        rotation_angle_deg,
    )

    exclusions = exclusions or set()
    participants = tuple(participants or prep.PARTICIPANTS)
    rng = np.random.default_rng(seed)
    records: list[dict] = []
    t = 0
    for pid in participants:
        folder = Path(raw_root) / pid
        df = prep.read_annotations(folder / f"{pid}.txt")
        cal = prep.read_calibration(folder)
        lm = prep.columns(df, "landmarks").reshape(-1, 6, 2)
        idx = rng.choice(len(df), size=min(per_participant, len(df)), replace=False)
        for i in sorted(idx):
            t += 1000
            path = str(df["image_path"].iloc[i])
            rec: dict = {
                "participant": pid,
                "image_path": path,
                "excluded": (pid, path) in exclusions,
                "face": False,
                "status": None,
                "flags": [],
            }
            records.append(rec)
            image = cv2.imread(str(folder / path), cv2.IMREAD_COLOR)
            if image is None:
                rec["status"] = "unreadable"
                continue
            h, w = image.shape[:2]
            found = detector.detect(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), t)
            if found is None:
                rec["status"] = "no_face"
                continue
            rec["face"] = True
            mapped = six_points(found)
            check = check_six_points(mapped, (w, h))
            rec["status"] = "usable" if check.ok else check.reason
            rec["flags"] = check.flags
            if not check.ok:
                continue
            d = np.linalg.norm(mapped - lm[i], axis=1)
            rec["offset_px"] = d
            rec["offset_rel"] = d / float(np.linalg.norm(lm[i, 3] - lm[i, 0]))
            camera = CameraModel.calibrated(cal["camera_matrix"], cal["dist_coeffs"], w, h)
            a, b = estimate_head_pose(lm[i], camera), estimate_head_pose(mapped, camera)
            if b is None:
                rec["pose_check"] = "pose_failed"
            elif b.reprojection_rms_px > MAX_REPROJECTION_REL * _span(mapped):
                rec["pose_check"] = "high_reprojection"
            elif not FACE_DISTANCE_RANGE_MM[0] <= b.distance_mm <= FACE_DISTANCE_RANGE_MM[1]:
                rec["pose_check"] = "implausible_distance"
            else:
                rec["pose_check"] = "pass"
            if a is not None and b is not None:
                ra = prep.normalization_rotation(a.rvec[None], a.face_center[None])[0]
                rb = prep.normalization_rotation(b.rvec[None], b.face_center[None])[0]
                rec["norm_deg"] = float(rotation_angle_deg(rb, ra))
                rec["fc_shift_mm"] = float(np.linalg.norm(b.face_center - a.face_center))
                rec["scale_change"] = float(abs(b.distance_mm / a.distance_mm - 1.0))

    def block(recs: list[dict]) -> dict:
        n = len(recs)
        face = sum(r["face"] for r in recs)
        good = [r for r in recs if r["status"] == "usable"]
        return {
            "sampled": n,
            "face_detected": face,
            "usable": len(good),
            "face_detection_rate": _rate(face, n),
            "usable_rate": _rate(len(good), n),
            "status": dict(sorted(Counter(r["status"] for r in recs).items())),
            "ordering_flags": dict(sorted(Counter(f for r in recs for f in r["flags"]).items())),
            "pose_check": dict(sorted(Counter(r["pose_check"] for r in good).items())),
            "max_offset_rel": _summary([float(r["offset_rel"].max()) for r in good]),
            "normalisation_rotation_change_deg": _summary([r.get("norm_deg") for r in good]),
        }

    usable = [r for r in records if r["status"] == "usable"]
    off = np.array([r["offset_px"] for r in usable]).reshape(-1, 6)
    rel = np.array([r["offset_rel"] for r in usable]).reshape(-1, 6)
    sample_ids = "\n".join(f"{r['participant']}/{r['image_path']}" for r in records)
    overall = block(records)
    with_rotation = [r for r in usable if "norm_deg" in r]
    return {
        "purpose": "MediaPipe -> MPIIFaceGaze 6-point mapping, measured on dataset images",
        "read_only": True,
        "methodology": list(METHODOLOGY),
        "mapping": dict(zip(MPII_POINT_NAMES, MPII_TO_MEDIAPIPE, strict=True)),
        "model": model,
        "detector": getattr(detector, "config", {"running_mode": "IMAGE"}),
        "sample": {
            "seed": seed,
            "per_participant": per_participant,
            "participants": list(participants),
            "images": len(records),
            "image_ids_sha256": hashlib.sha256(sample_ids.encode()).hexdigest(),
            "v9_excluded_in_sample": sum(r["excluded"] for r in records),
        },
        "thresholds": {
            "min_eye_span_px": MIN_EYE_SPAN_PX,
            "max_reprojection_rel": MAX_REPROJECTION_REL,
            "face_distance_range_mm": list(FACE_DISTANCE_RANGE_MM),
        },
        "overall": overall,
        "rejections": {k: v for k, v in overall["status"].items() if k != "usable"},
        "not_excluded_only": block([r for r in records if not r["excluded"]]),
        "offset_px": {n: _summary(off[:, k]) for k, n in enumerate(MPII_POINT_NAMES)},
        "offset_relative_to_eye_span": {
            n: _summary(rel[:, k]) for k, n in enumerate(MPII_POINT_NAMES)
        },
        "crop_alignment": {
            "normalisation_rotation_change_deg": _summary([r["norm_deg"] for r in with_rotation]),
            "face_center_shift_mm": _summary([r["fc_shift_mm"] for r in with_rotation]),
            "face_distance_relative_change": _summary([r["scale_change"] for r in with_rotation]),
            "share_rotation_change_over_2deg": _rate(
                sum(r["norm_deg"] > 2 for r in with_rotation), len(with_rotation)
            ),
            "share_rotation_change_over_5deg": _rate(
                sum(r["norm_deg"] > 5 for r in with_rotation), len(with_rotation)
            ),
        },
        "per_participant": {
            pid: block([r for r in records if r["participant"] == pid]) for pid in participants
        },
        "not_usable": [
            {k: r[k] for k in ("participant", "image_path", "status", "excluded")}
            for r in records
            if r["status"] != "usable"
        ],
        "largest_rotation_changes": [
            {
                "participant": r["participant"],
                "image_path": r["image_path"],
                "excluded": r["excluded"],
                "rotation_change_deg": round(r["norm_deg"], 3),
                "max_offset_rel": round(float(r["offset_rel"].max()), 4),
            }
            for r in sorted(with_rotation, key=lambda r: -r["norm_deg"])[:10]
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure the MediaPipe -> MPIIFaceGaze landmark mapping (read-only)."
    )
    parser.add_argument("--model", type=Path, required=True, help="face_landmarker.task")
    parser.add_argument("--per-participant", type=int, default=MAPPING_PER_PARTICIPANT)
    parser.add_argument("--seed", type=int, default=MAPPING_SEED)
    parser.add_argument("--output", type=Path, default=MAPPING_REPORT_PATH)
    parser.add_argument(
        "--allow-unpinned-model",
        action="store_true",
        help="run even if the model's SHA-256 differs from FACE_LANDMARKER_SHA256",
    )
    args = parser.parse_args(argv)
    from mba_ml.features.eye.mpiifacegaze_crops import EXCLUSIONS_PATH, excluded_ids
    from mba_ml.features.eye.mpiifacegaze_prep import RAW_SUBDIR

    raw = data_dir() / RAW_SUBDIR
    if not raw.is_dir():
        print(f"error: {raw} not found", file=sys.stderr)
        return 2
    if not args.model.is_file():
        print(f"error: model not found: {args.model}", file=sys.stderr)
        return 2
    digests = file_digests(args.model)
    pinned = digests["sha256"] == FACE_LANDMARKER_SHA256
    if not pinned and not args.allow_unpinned_model:
        print(
            f"error: model SHA-256 {digests['sha256']} != pinned {FACE_LANDMARKER_SHA256}",
            file=sys.stderr,
        )
        return 2
    import mediapipe

    model = {
        "file": args.model.name,
        "url": FACE_LANDMARKER_URL,
        **digests,
        "matches_pinned_sha256": pinned,
        "mediapipe_version": getattr(mediapipe, "__version__", None),
    }
    exclusions = excluded_ids(json.loads(EXCLUSIONS_PATH.read_text(encoding="utf-8")))
    with MediaPipeFaceLandmarker(args.model, running_mode="image") as detector:
        report = mapping_validation_report(
            detector, raw, args.per_participant, args.seed, exclusions=exclusions, model=model
        )
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("sample", "overall", "rejections")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
