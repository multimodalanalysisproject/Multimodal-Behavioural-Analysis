"""Webcam eye pipeline (Phase 4): MediaPipe -> 6 points -> head pose -> normalised crop -> gaze CNN,
plus EAR blinks, causal gaze features and quality diagnostics.

Per frame (`WebcamGazePipeline.process_frame`), in order; the first failing step sets `status`:

    frame_unavailable         the capture delivered no image (dropped or interrupted frame)
    timestamp_not_increasing  timestamp <= the previous one; the frame is skipped
    frame_size_mismatch       the frame size differs from the camera model's
    detector_error            the landmarker raised; the frame is skipped, the run continues
                              (`main` uses face_landmarks.GuardedFaceLandmarker: VIDEO-mode
                              tracking cross-checked by IMAGE-mode detections; its flags, e.g.
                              stale_tracking_corrected, are added to the row's flags)
    no_face                   no face found
    invalid_landmarks         mapped six points fail `face_landmarks.check_six_points`
    pose_failed               no plausible PnP pose, or reprojection RMS above
                              max_reprojection_rel x the outer-eye-corner span
    implausible_distance      face centre outside FACE_DISTANCE_RANGE_MM
    eyes_closed               mean EAR below the blink threshold: gaze is not estimated
    ok                        gaze estimated
    landmarks_ok              --no-gaze mode only: every check above passed; no gaze model is
                              loaded, so gaze is never estimated and the gaze fields stay empty

--no-gaze (explicit opt-in) runs detection, the tracking guard, head pose, EAR, blinks and the
quality report without loading any gaze model. It exists so that the face-detected ratio and
blink detection can be checked before a gaze model has been trained. The quality report then
says `"gaze_model_used": false`, gaze_valid_ratio is null, and features.csv holds only blink
features. Crop coverage is still computed with the approved V1 settings from the decisions file
(no crop is passed to any model). Without --no-gaze the pipeline needs an evaluated model and
refuses otherwise, as before.

Gaze is reported in the normalised frame (the CNN's output) and de-normalised to the camera frame
(g_cam = R_norm^T g_norm). Camera-frame angles feed the features, because the normalised frame moves
with the head. Nothing is interpolated: a frame without gaze stays NaN.

Features (`gaze_features`) need uniform sampling. Frames are placed on a grid at `config.fps` by
their own timestamp (slot = round((t - t0) * fps)), which uses no later frame; an empty slot is a
missing sample, and when two frames share a slot the first is kept. A frame that delivered no
usable image (NO_IMAGE) holds no slot and counts towards the gaps. `causal_gaze_features`
(column order "pitch_yaw", known here) and `blink.blink_features` then run on the grid.

No footage is written anywhere: frames are processed in memory and only the per-frame table, the
feature table and the quality report are saved by `main`.

Clock: frame timestamps are seconds from the start of capture. For a live camera the report's
`clock.origin_monotonic_s` gives that start on this machine's `time.monotonic()` clock, so a cue log
written by `blink_validation cue` on the same machine can be placed on the frame time axis.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mba_ml.features.eye.blink import (
    BlinkConfig,
    blink_features,
    both_eyes_ear,
    count_long_closures,
    long_closure_frames,
)
from mba_ml.features.eye.causal_gaze import CausalGazeConfig, causal_gaze_features
from mba_ml.features.eye.face_landmarks import (
    MEDIAPIPE_POINTS,
    LandmarkDetector,
    check_six_points,
    six_points,
)
from mba_ml.features.eye.head_pose import (
    FACE_DISTANCE_RANGE_MM,
    MAX_REPROJECTION_REL,
    CameraModel,
    estimate_head_pose,
)
from mba_ml.features.eye.mpiifacegaze_crops import COVERAGE_THRESHOLD, crop_coverage
from mba_ml.features.eye.mpiifacegaze_prep import (
    NormalizationParams,
    normalization_rotation,
    pitch_yaw_to_vectors,
    vectors_to_pitch_yaw,
    warp_face,
    warp_matrix,
)
from mba_ml.inference.gaze_estimator import GazeEstimator, recorded_params

NO_GAZE_STATUS = "landmarks_ok"  # --no-gaze only; never produced when a gaze model is loaded
NO_GAZE_ESTIMATOR = "none (--no-gaze): no gaze model was loaded; all gaze fields are empty"
STATUSES = (
    "ok",
    "eyes_closed",
    "implausible_distance",
    "pose_failed",
    "invalid_landmarks",
    "no_face",
    "detector_error",
    "frame_size_mismatch",
    "timestamp_not_increasing",
    "frame_unavailable",
)
NO_IMAGE = ("frame_unavailable", "timestamp_not_increasing")  # no usable image: a gap, not a slot
COLUMNS = (
    "timestamp_s",
    "status",
    "face_detected",
    "flags",
    "reprojection_rms_px",
    "face_distance_mm",
    "face_center_x_mm",  # camera frame (x right, y down, z forward), from the PnP head pose
    "face_center_y_mm",
    "face_center_z_mm",
    "crop_coverage",
    "ear_right",
    "ear_left",
    "ear",
    "pitch_norm_deg",
    "yaw_norm_deg",
    "pitch_cam_deg",
    "yaw_cam_deg",
    # tracking guard (face_landmarks.GuardedFaceLandmarker.last_disagreement_rel): tracked vs
    # independent IMAGE-mode six points, largest point distance in outer-eye-corner spans; only on
    # frames where a check compared two valid point sets, otherwise empty. Added 2026-12-24 (last
    # column, so older frames.csv files simply lack it; nothing reads it by position).
    "guard_disagreement_rel",
)


@dataclass(frozen=True)
class WebcamConfig:
    fps: int = 30  # feature grid rate; match the camera's nominal rate
    max_reprojection_rel: float = MAX_REPROJECTION_REL  # RMS / outer-eye-corner span
    face_distance_range_mm: tuple[float, float] = FACE_DISTANCE_RANGE_MM
    ear_threshold: float = 0.2
    gap_factor: float = 1.5  # a frame interval above gap_factor / fps is a gap
    feature_windows_s: tuple[float, ...] = (0.5, 1.0, 4.0)
    blink_windows_s: tuple[float, ...] = (1.0, 4.0, 60.0)

    def __post_init__(self) -> None:
        if self.fps <= 0 or self.gap_factor < 1:
            raise ValueError("fps must be positive and gap_factor at least 1")

    @property
    def blink(self) -> BlinkConfig:
        return BlinkConfig(self.fps, self.ear_threshold)


@dataclass
class WebcamGazePipeline:
    """estimator=None is --no-gaze mode: no gaze model; frames that pass every check get status
    `landmarks_ok` and empty gaze fields. `normalisation` (default: the approved V1 settings from
    the decisions file) is then used only for crop coverage."""

    detector: LandmarkDetector
    estimator: GazeEstimator | None
    camera: CameraModel
    config: WebcamConfig = field(default_factory=WebcamConfig)
    interrupted: bool = False
    detector_errors: list[str] = field(default_factory=list)
    normalisation: NormalizationParams | None = None
    _last_t: float | None = None
    _guard_flags: tuple[str, ...] = ()
    _guard_disagreement: float = float("nan")

    def __post_init__(self) -> None:
        if self.estimator is not None:
            if self.normalisation is not None and self.normalisation != self.estimator.params:
                raise ValueError("normalisation must match the gaze model's parameters")
            self.normalisation = self.estimator.params
        elif self.normalisation is None:
            self.normalisation = recorded_params()

    @property
    def gaze_model_used(self) -> bool:
        return self.estimator is not None

    def process_frame(self, frame_bgr: np.ndarray | None, timestamp_s: float) -> dict:
        """One frame -> one row. Flags from a tracking guard on the detector (`last_flags`, e.g.
        stale_tracking_corrected) are appended to the row's flags, whatever its status."""
        self._guard_flags = ()
        self._guard_disagreement = float("nan")
        row = self._process_frame(frame_bgr, timestamp_s)
        for flag in self._guard_flags:
            row["flags"] = _join(row["flags"], flag)
        row["guard_disagreement_rel"] = self._guard_disagreement  # whatever the status
        return row

    def _process_frame(self, frame_bgr: np.ndarray | None, timestamp_s: float) -> dict:
        row = dict.fromkeys(COLUMNS, np.nan) | {
            "timestamp_s": float(timestamp_s),
            "face_detected": False,
            "flags": "",
        }
        if frame_bgr is None:
            return row | {"status": "frame_unavailable"}
        if self._last_t is not None and timestamp_s <= self._last_t:
            return row | {"status": "timestamp_not_increasing"}
        self._last_t = float(timestamp_s)
        h, w = frame_bgr.shape[:2]
        if (w, h) != tuple(self.camera.image_size) or frame_bgr.ndim != 3:
            return row | {"status": "frame_size_mismatch"}
        try:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            landmarks = self.detector.detect(rgb, round(timestamp_s * 1000))
            self._guard_flags = tuple(getattr(self.detector, "last_flags", ()))
            self._guard_disagreement = float(
                getattr(self.detector, "last_disagreement_rel", float("nan"))
            )
        except Exception as e:  # noqa: BLE001 - one bad frame must not end a recording
            self.detector_errors.append(f"{timestamp_s:.3f}: {type(e).__name__}: {e}")
            return row | {"status": "detector_error"}
        if landmarks is None:
            return row | {"status": "no_face"}
        row["face_detected"] = True
        lm = np.asarray(landmarks, np.float64)
        if lm.ndim != 2 or lm.shape[0] != MEDIAPIPE_POINTS or lm.shape[1] < 2:
            return row | {"status": "invalid_landmarks", "flags": "landmark_shape"}
        ear_r, ear_l = both_eyes_ear(lm)
        row |= {"ear_right": ear_r, "ear_left": ear_l, "ear": float(np.nanmean([ear_r, ear_l]))}
        if not np.isfinite([ear_r, ear_l]).any():
            row["ear"] = np.nan
        points = six_points(lm)
        check = check_six_points(points, (w, h))
        row["flags"] = ";".join(check.flags)
        if not check.ok:
            return row | {"status": "invalid_landmarks", "flags": check.reason}
        pose = estimate_head_pose(points, self.camera)
        if pose is None:
            return row | {"status": "pose_failed"}
        fc = np.asarray(pose.face_center, np.float64).ravel()
        row |= {
            "reprojection_rms_px": pose.reprojection_rms_px,
            "face_distance_mm": pose.distance_mm,
            "face_center_x_mm": fc[0],
            "face_center_y_mm": fc[1],
            "face_center_z_mm": fc[2],
        }
        eye_span = float(np.linalg.norm(points[3] - points[0]))
        if pose.reprojection_rms_px > self.config.max_reprojection_rel * eye_span:
            return row | {
                "status": "pose_failed",
                "flags": _join(row["flags"], "high_reprojection"),
            }
        lo, hi = self.config.face_distance_range_mm
        if not lo <= pose.distance_mm <= hi:
            return row | {"status": "implausible_distance"}
        if np.isfinite(row["ear"]) and row["ear"] < self.config.ear_threshold:
            return row | {"status": "eyes_closed"}

        params = self.normalisation
        r_norm = normalization_rotation(pose.rvec[None], pose.face_center[None])[0]
        warp = warp_matrix(r_norm, pose.face_center, self.camera.camera_matrix, params)
        coverage = crop_coverage(frame_bgr, warp, params)
        flags = row["flags"]
        if coverage < COVERAGE_THRESHOLD:
            flags = _join(flags, "crop_partly_outside_frame")
        if self.estimator is None:  # --no-gaze: no crop is made and no model is run
            return row | {"status": NO_GAZE_STATUS, "flags": flags, "crop_coverage": coverage}
        crop = warp_face(frame_bgr, warp, params)
        py_norm = self.estimator.predict(crop)[0]
        g_cam = r_norm.T @ pitch_yaw_to_vectors(py_norm[None])[0]
        py_cam = vectors_to_pitch_yaw(g_cam[None])[0]
        return row | {
            "status": "ok",
            "flags": flags,
            "crop_coverage": coverage,
            "pitch_norm_deg": py_norm[0],
            "yaw_norm_deg": py_norm[1],
            "pitch_cam_deg": py_cam[0],
            "yaw_cam_deg": py_cam[1],
        }

    def run(self, frames: Iterable[tuple[float, np.ndarray | None]]) -> pd.DataFrame:
        """Process (timestamp_s, frame or None) pairs; Ctrl-C stops cleanly with what was done."""
        rows = []
        try:
            for t, frame in frames:
                rows.append(self.process_frame(frame, t))
        except KeyboardInterrupt:
            self.interrupted = True
        return pd.DataFrame(rows, columns=list(COLUMNS))


def _disagreement_summary(table: pd.DataFrame) -> dict | None:
    """Distribution of the measured tracking-guard disagreement (outer-eye-corner spans) over
    the frames where a check compared two valid point sets; None if there were none."""
    if "guard_disagreement_rel" not in table:
        return None
    v = pd.to_numeric(table["guard_disagreement_rel"], errors="coerce").dropna().to_numpy(float)
    if not len(v):
        return None
    return {
        "unit": "outer-eye-corner spans",
        "n_compared": int(len(v)),
        "median": round(float(np.median(v)), 4),
        "p95": round(float(np.quantile(v, 0.95)), 4),
        "max": round(float(v.max()), 4),
    }


def _join(flags: str, flag: str) -> str:
    return f"{flags};{flag}" if flags else flag


# ----------------------------------------------------------------------------------------------
# Uniform grid, features, quality


def to_grid(table: pd.DataFrame, fps: int) -> pd.DataFrame:
    """Place frames on a uniform grid by their own timestamps (causal; see module docstring)."""
    usable = table[~table["status"].isin(NO_IMAGE)]
    cols = ["status", "face_detected", "ear", "pitch_cam_deg", "yaw_cam_deg", "pitch_norm_deg",
            "yaw_norm_deg"]  # fmt: skip
    if usable.empty:
        return pd.DataFrame(columns=["slot", "time_s", "frames_in_slot", *cols])
    t0 = float(usable["timestamp_s"].iloc[0])
    slots = np.round((usable["timestamp_s"].to_numpy() - t0) * fps).astype(int)
    n = int(slots.max()) + 1
    grid = pd.DataFrame({"slot": np.arange(n), "time_s": t0 + np.arange(n) / fps})
    first = pd.Series(np.arange(len(usable))).groupby(slots).first()
    counts = pd.Series(slots).value_counts()
    grid["frames_in_slot"] = counts.reindex(grid["slot"], fill_value=0).to_numpy()
    picked = usable.iloc[first.to_numpy()][cols].reset_index(drop=True)
    picked.index = first.index
    for c in cols:
        default = "missing_frame" if c == "status" else (False if c == "face_detected" else np.nan)
        grid[c] = picked[c].reindex(grid["slot"]).to_numpy()
        grid[c] = grid[c].where(grid["frames_in_slot"] > 0, default)
    grid["face_detected"] = grid["face_detected"].astype(bool)
    return grid


def gaze_features(
    grid: pd.DataFrame, config: WebcamConfig, include_gaze: bool = True
) -> pd.DataFrame:
    """Causal gaze and blink features, one row per grid slot. include_gaze=False (--no-gaze)
    leaves the gaze features out entirely rather than filling them with values from no data."""
    bf = blink_features(grid["ear"].to_numpy(np.float64), config.blink, config.blink_windows_s)
    parts = [grid[["slot", "time_s", "status"]].reset_index(drop=True)]
    if include_gaze:
        gaze = grid[["pitch_cam_deg", "yaw_cam_deg"]].to_numpy(np.float64)
        gcfg = CausalGazeConfig(
            column_order="pitch_yaw", windows_s=config.feature_windows_s, fps=config.fps
        )
        parts.append(causal_gaze_features(gaze, gcfg).add_prefix("gaze_"))
    return pd.concat([*parts, bf], axis=1)


def quality_report(
    table: pd.DataFrame,
    grid: pd.DataFrame,
    features: pd.DataFrame | None,
    pipeline: WebcamGazePipeline,
) -> dict:
    cfg = pipeline.config
    no_gaze = not pipeline.gaze_model_used
    statuses = [*STATUSES, NO_GAZE_STATUS] if no_gaze else list(STATUSES)
    status = table["status"].value_counts().reindex(statuses, fill_value=0)
    delivered = int(len(table) - status["frame_unavailable"] - status["timestamp_not_increasing"])
    analysed = int(delivered - status["frame_size_mismatch"] - status["detector_error"])
    times = table.loc[~table["status"].isin(NO_IMAGE), "timestamp_s"].dropna()
    times = times[times.diff().fillna(1) > 0].to_numpy()
    dt = np.diff(times)
    gap = cfg.gap_factor / cfg.fps
    ok = table[table["status"] == "ok"]
    # rows with a plausible pose: in --no-gaze mode they end at landmarks_ok instead of ok
    posed = table[table["status"] == NO_GAZE_STATUS] if no_gaze else ok

    def ratio(a, b):
        return round(a / b, 4) if b else None

    def q(series, p):
        s = series.dropna()
        return round(float(s.quantile(p)), 3) if len(s) else None

    flags = {}
    for f in table["flags"].fillna(""):
        for part in filter(None, str(f).split(";")):
            flags[part] = flags.get(part, 0) + 1
    duration = float(times[-1] - times[0]) if len(times) > 1 else 0.0
    blinks = int(features["blink"].sum()) if features is not None and len(features) else 0
    report = {
        "frames_received": int(len(table)),
        "frames_delivered": delivered,
        "frames_analysed": analysed,
        "status_counts": {k: int(v) for k, v in status.items()},
        "face_detected_ratio": ratio(int(table["face_detected"].sum()), analysed),
        "gaze_valid_ratio": ratio(len(ok), analysed),
        "duration_s": round(duration, 3),
        "effective_fps": round((len(times) - 1) / duration, 3) if duration > 0 else None,
        "gaps": {
            "threshold_s": round(gap, 4),
            "count": int((dt > gap).sum()),
            "longest_s": round(float(dt.max()), 3) if len(dt) else None,
        },
        "grid": {
            "fps": cfg.fps,
            "slots": int(len(grid)),
            "missing_slots": int((grid["frames_in_slot"] == 0).sum()) if len(grid) else 0,
            "slots_with_several_frames": int((grid["frames_in_slot"] > 1).sum())
            if len(grid)
            else 0,
        },
        "reprojection_rms_px": {
            "median": q(posed["reprojection_rms_px"], 0.5),
            "p95": q(posed["reprojection_rms_px"], 0.95),
        },  # fmt: skip
        "face_distance_mm": {
            "median": q(posed["face_distance_mm"], 0.5),
            "p05": q(posed["face_distance_mm"], 0.05),
            "p95": q(posed["face_distance_mm"], 0.95),
        },  # fmt: skip
        "flags": dict(sorted(flags.items())),
        "blinks": blinks,
        "blinks_per_minute": round(blinks / duration * 60, 2) if duration > 0 else None,
        # distinct closures longer than the maximum blink length (one per continuous closure,
        # as in blink_validation), and separately the grid slots they cover
        "long_closures": count_long_closures(features),
        "long_closure_slots": long_closure_frames(features),
        "interrupted": pipeline.interrupted,
        "detector_errors": len(pipeline.detector_errors),
        "tracking_guard": dict(sorted(getattr(pipeline.detector, "counts", {}).items())) or None,
        "guard_disagreement_rel": _disagreement_summary(table),
        "camera": pipeline.camera.to_dict(),
        "estimator": NO_GAZE_ESTIMATOR if no_gaze else pipeline.estimator.source,
        "normalisation": vars(pipeline.normalisation),
    }
    if no_gaze:
        report |= {
            "mode": "no_gaze",
            "gaze_model_used": False,
            "gaze_valid_ratio": None,  # no gaze model: gaze is never estimated
            "landmarks_ok_ratio": ratio(len(posed), analysed),
            "normalisation_use": "crop coverage only (approved V1 settings); no crop is passed "
            "to any model",
        }
    return report


# ----------------------------------------------------------------------------------------------
# Capture (frames stay in memory; nothing is recorded)


def iter_capture(
    source: str | int,
    max_frames: int | None = None,
    max_consecutive_failures: int = 30,
    frame_size: tuple[int, int] | None = None,
) -> Iterator[tuple[float, np.ndarray | None]]:
    """Frames from a video file (timestamps from the container) or a camera index (monotonic
    clock). A failed read yields (t, None); a camera that keeps failing ends the stream.
    frame_size (width, height) is requested from a live camera; the camera may ignore it, so the
    delivered size is checked against the camera model later."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise OSError(f"cannot open video source {source!r}")
    live = isinstance(source, int)
    if live and frame_size is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, frame_size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_size[1])
    start, n, failures = time.monotonic(), 0, 0
    try:
        while max_frames is None or n < max_frames:
            ok, frame = cap.read()
            t = time.monotonic() - start if live else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            n += 1
            if not ok:
                if not live:
                    return  # end of file
                failures += 1
                if failures > max_consecutive_failures:
                    return
                yield t, None
                continue
            failures = 0
            yield t, frame
    finally:
        cap.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Webcam gaze pipeline (needs an evaluated model, unless --no-gaze)."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path, help="a video file")
    src.add_argument("--camera", type=int, help="a camera index (live; nothing is recorded)")
    parser.add_argument("--landmarker", type=Path, required=True, help="face_landmarker.task")
    parser.add_argument("--model-version", help="registry version (default: active.json)")
    parser.add_argument(
        "--no-gaze",
        action="store_true",
        help="load no gaze model: detection, tracking guard, head pose, EAR, blinks and the "
        "quality report only; gaze fields stay empty",
    )
    parser.add_argument("--hfov", type=float, help="assumed horizontal FOV, deg (default 60)")
    parser.add_argument(
        "--calibration",
        type=Path,
        help="calibration JSON from `camera_calibration calibrate` (same resolution as the frames)",
    )
    parser.add_argument("--width", type=int, help="requested live-camera frame width")
    parser.add_argument("--height", type=int, help="requested live-camera frame height")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    from mba_ml.features.eye.camera_calibration import CalibrationError, load_calibration
    from mba_ml.features.eye.face_landmarks import (
        GuardedFaceLandmarker,
        MediaPipeFaceLandmarker,
    )
    from mba_ml.inference.registry import RegistryError

    if (args.width is None) != (args.height is None):
        print("error: give both --width and --height", file=sys.stderr)
        return 2
    if args.no_gaze and args.model_version:
        print("error: --no-gaze loads no model; do not give --model-version", file=sys.stderr)
        return 2
    estimator = None  # --no-gaze: the registry is not read and no model is loaded
    if not args.no_gaze:
        try:
            estimator = GazeEstimator.from_registry(version=args.model_version)
        except RegistryError as e:
            print(f"refused: {e}", file=sys.stderr)
            return 3
    size = (args.width, args.height) if args.width else None
    frames = iter_capture(args.camera if args.camera is not None else str(args.video),
                          args.max_frames, frame_size=size)  # fmt: skip
    first = next(frames, None)
    if first is None or first[1] is None:
        print("error: no frame could be read", file=sys.stderr)
        return 2
    live = args.camera is not None
    # live timestamps are seconds since capture start; this places that start on time.monotonic()
    clock = {
        "source": "live_camera" if live else "video_file",
        "timestamps": "seconds from the start of capture" if live else "video container time",
        "origin_monotonic_s": round(time.monotonic() - first[0], 6) if live else None,
    }
    h, w = first[1].shape[:2]
    calibration = None
    if args.calibration:
        try:
            camera, calibration = load_calibration(args.calibration, (w, h))
        except CalibrationError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    else:
        camera = CameraModel.from_fov(w, h, args.hfov or 60.0)
    config = WebcamConfig(fps=args.fps)
    # Consecutive frames: VIDEO-mode tracking, cross-checked by independent IMAGE-mode detections.
    detector = GuardedFaceLandmarker(
        lambda: MediaPipeFaceLandmarker(args.landmarker, running_mode="video"),
        MediaPipeFaceLandmarker(args.landmarker, running_mode="image"),
    )
    with detector:
        pipeline = WebcamGazePipeline(detector, estimator, camera, config)
        table = pipeline.run(_chain(first, frames))
    grid = to_grid(table, config.fps)
    features = gaze_features(grid, config, pipeline.gaze_model_used) if len(grid) else None
    report = quality_report(table, grid, features, pipeline)
    report["calibration"] = calibration  # None: assumed-FOV camera model (development only)
    report["clock"] = clock
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "frames.csv", index=False)
    if features is not None:
        features.to_csv(args.output_dir / "features.csv", index=False)
    (args.output_dir / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


def _chain(first, rest):
    yield first
    yield from rest


if __name__ == "__main__":
    raise SystemExit(main())
