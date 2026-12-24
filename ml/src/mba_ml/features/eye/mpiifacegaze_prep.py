"""MPIIFaceGaze preprocessing, PREPROCESSING_STRATEGY.md §1.1-1.6, plus the LOPO split.

Sources for every formula:
- Annotation layout, gaze = gt - fc, calibration file contents: the dataset's readme.txt
  (also documentation/DATASET_INSPECTION_REPORT.md §2).
- Data normalisation (§1.3): the method of Zhang et al. that PREPROCESSING §1.3 names, implemented
  as in the authors' public code (ETH-XGaze demo.py, `normalizeData_face`, read 2026-12-21):
  forward = fc / |fc|; down = forward x (head x-axis), normalised; right = down x forward;
  R = [right; down; forward] (rows); S = diag(1, 1, d_norm / |fc|);
  W = C_norm S R C^-1; the image is warped with W; the gaze vector is rotated by R only
  ("rotate the gaze vector with the same rotation", §1.3); head rotation becomes R hR.
  Face centre = the dataset's own fc (dims 22-24), which the readme defines as the face centre.
- Pitch/yaw (§1.6): the convention already fixed in mba_ml.data.mpiifacegaze
  (pitch = asin(-y/|v|), yaw = atan2(-x, -z)) and its exact inverse.
- ImageNet statistics (§1.5): mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225).

Decided by review, not fixed here (MPIIFACEGAZE_REVIEW_DECISIONS.md, V1, approved 2026-12-24):
- The virtual-camera focal length and distance. `NormalizationParams` has no defaults.
  CANDIDATE_PARAMS (the authors' public code: 960 px, 600 mm, 224 px) are the values approved
  as V1; crops read them from the decisions file (`mpiifacegaze_crops.approved_params`).
- Lens undistortion before warping. The authors' code does not undistort; CANDIDATE_UNDISTORT
  follows it and was approved with V1.
- Resize interpolation (only needed if the warp size is not 224).

The normalised gaze LABELS depend only on R (head pose and fc), not on the focal length, distance
or undistortion, so they can be prepared before those decisions.

Read-only with respect to raw data: annotation, calibration and image files are only opened for
reading. Outputs:
  <repo>/data/splits/eye/mpiifacegaze_lopo.json                     (IDs only, committable)
  <repo>/data/metadata/verification/mpiifacegaze_preprocessing.json (aggregates only)
  <data>/interim/eye/mpiifacegaze/labels.csv + preprocess_meta.json (pending the visual check)
  <data>/interim/eye/mpiifacegaze/visual_check/                    (sheets for a human reviewer)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.spatial.transform import Rotation

from mba_ml.data.mpiifacegaze import ANNOTATION_COLUMNS
from mba_ml.data.verify import REPO_ROOT, data_dir

PARTICIPANTS = tuple(f"p{i:02d}" for i in range(15))
RAW_SUBDIR = Path("raw/mpiifacegaze/extracted/Data")
INTERIM_SUBDIR = Path("interim/eye/mpiifacegaze")
SPLIT_PATH = REPO_ROOT / "data" / "splits" / "eye" / "mpiifacegaze_lopo.json"
METADATA_PATH = REPO_ROOT / "data" / "metadata" / "verification" / "mpiifacegaze_preprocessing.json"

OUTPUT_SIZE = 224  # PREPROCESSING §1.4
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # §1.5
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
EVAL_EYES = ("left", "right")
IMAGE_PATH_PATTERN = re.compile(r"^day\d{2}/\d{4}\.jpg$")
N_REVIEW = 20  # PREPROCESSING §1.3: visual check of 20 random normalised crops per participant
REVIEW_SEED = 20261221
N_VALIDATION = 2  # MODEL_EVALUATION_PLAN §2: 2 training participants held out per fold

# Integrity tolerances (data checks, not preprocessing parameters)
CALIBRATED_IMAGE_SIZE = (1280, 720)  # measured (verify.py sample) and matching Camera.mat
# V8 (MPIIFACEGAZE_REVIEW_DECISIONS.md, approved 2026-12-21): landmark-order severities.
MOUTH_COINCIDENT_PX = 3.0  # |x(mouth 1) - x(mouth 2)| <= this is "minor"
LANDMARK_ORDER_SEVERITIES = ("severe", "minor", "moderate")  # precedence, highest first
GT_RECONSTRUCTION_TOL_MM = 0.01  # gt vs screen point through monitorPose
RIGID_FACE_TOL_MM = 0.01  # |fc - head translation| is one constant of the 6-point face model


@dataclass(frozen=True)
class NormalizationParams:
    focal_px: float
    distance_mm: float
    size_px: int


CANDIDATE_PARAMS = NormalizationParams(focal_px=960.0, distance_mm=600.0, size_px=OUTPUT_SIZE)
CANDIDATE_UNDISTORT = False
CANDIDATE_SOURCE = (
    "ETH-XGaze demo.py normalizeData_face (Zhang et al.): focal_norm=960, distance_norm=600, "
    "roiSize=(224, 224); no cv2.undistort before warpPerspective. CANDIDATE values, approved "
    "as V1 on 2026-12-24."
)


class AnnotationError(ValueError):
    """A pXX.txt file does not match the documented layout."""


# ----------------------------------------------------------------------------------------------
# §1.1 Load and validate


def read_annotations(path: Path) -> pd.DataFrame:
    """Parse pXX.txt strictly: 28 columns, numeric dims 2-27, eval eye left/right, unique paths."""
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != len(ANNOTATION_COLUMNS):
                raise AnnotationError(f"{path}:{number}: {len(parts)} columns, expected 28")
            rows.append(parts)
    if not rows:
        raise AnnotationError(f"{path}: no annotation rows")
    df = pd.DataFrame(rows, columns=list(ANNOTATION_COLUMNS))
    numeric = list(ANNOTATION_COLUMNS[1:27])
    try:
        df[numeric] = df[numeric].astype(np.float64)
    except ValueError as exc:
        raise AnnotationError(f"{path}: non-numeric value in dims 2-27 ({exc})") from exc
    if not np.isfinite(df[numeric].to_numpy()).all():
        raise AnnotationError(f"{path}: non-finite value in dims 2-27")
    bad_eye = sorted(set(df["eval_eye"]) - set(EVAL_EYES))
    if bad_eye:
        raise AnnotationError(f"{path}: eval eye values {bad_eye}, expected left/right")
    bad_path = [p for p in df["image_path"] if not IMAGE_PATH_PATTERN.match(p)]
    if bad_path:
        raise AnnotationError(f"{path}: unexpected image paths, e.g. {bad_path[0]}")
    if df["image_path"].duplicated().any():
        raise AnnotationError(f"{path}: duplicated image paths")
    return df


def read_calibration(folder: Path) -> dict:
    """Camera.mat, monitorPose.mat and screenSize.mat as documented in the readme."""
    cal = Path(folder) / "Calibration"
    cam = sio.loadmat(cal / "Camera.mat")
    mon = sio.loadmat(cal / "monitorPose.mat")
    scr = sio.loadmat(cal / "screenSize.mat")
    camera = np.asarray(cam["cameraMatrix"], np.float64)
    dist = np.asarray(cam["distCoeffs"], np.float64).ravel()
    if camera.shape != (3, 3) or not np.isfinite(camera).all():
        raise ValueError(f"{cal}: cameraMatrix must be a finite 3x3 matrix")
    if camera[0, 0] <= 0 or camera[1, 1] <= 0 or not np.allclose(camera[2], [0, 0, 1]):
        raise ValueError(f"{cal}: cameraMatrix is not a pinhole intrinsic matrix")
    # The readme names the rotation "rvecs"; the files store it as "rvects".
    rkey = "rvects" if "rvects" in mon else "rvecs"
    return {
        "camera_matrix": camera,
        "dist_coeffs": dist,
        "reprojection_rms": float(np.asarray(cam["retval"]).item()),
        "monitor_rvec": np.asarray(mon[rkey], np.float64).ravel(),
        "monitor_tvec": np.asarray(mon["tvecs"], np.float64).ravel(),
        "screen_px": (int(scr["width_pixel"].item()), int(scr["height_pixel"].item())),
        "screen_mm": (float(scr["width_mm"].item()), float(scr["height_mm"].item())),
    }


def columns(df: pd.DataFrame, prefix: str) -> np.ndarray:
    names = {
        "head_rot": ["head_rot_x", "head_rot_y", "head_rot_z"],
        "head_trans": ["head_trans_x", "head_trans_y", "head_trans_z"],
        "fc": ["face_center_x", "face_center_y", "face_center_z"],
        "gt": ["gaze_target_x", "gaze_target_y", "gaze_target_z"],
        "screen": ["screen_gaze_x_px", "screen_gaze_y_px"],
        "landmarks": [f"landmark_{i}_{a}" for i in range(1, 7) for a in ("x", "y")],
    }[prefix]
    return df[names].to_numpy(np.float64)


def screen_to_camera(screen_px: np.ndarray, calibration: dict) -> np.ndarray:
    """On-screen gaze point (pixels) -> camera coordinates via screenSize and monitorPose.

    Used only as an integrity check of gt (dims 25-27); it is not a preprocessing step.
    """
    sx = calibration["screen_mm"][0] / calibration["screen_px"][0]
    sy = calibration["screen_mm"][1] / calibration["screen_px"][1]
    pts = np.column_stack([screen_px[:, 0] * sx, screen_px[:, 1] * sy, np.zeros(len(screen_px))])
    rot = Rotation.from_rotvec(calibration["monitor_rvec"]).as_matrix()
    return pts @ rot.T + calibration["monitor_tvec"]


def validate_participant(folder: Path, check_images: bool = True) -> dict:
    """§1.1 report for one participant; raises AnnotationError on a layout violation."""
    folder = Path(folder)
    pid = folder.name
    df = read_annotations(folder / f"{pid}.txt")
    cal = read_calibration(folder)
    gt = columns(df, "gt")
    fc = columns(df, "fc")
    g = gt - fc
    rigid = np.linalg.norm(fc - columns(df, "head_trans"), axis=1)
    report = {
        "rows": len(df),
        "eval_eye": {e: int((df["eval_eye"] == e).sum()) for e in EVAL_EYES},
        "missing_images": None,
        "image_sizes": None,
        "landmarks_outside_image": None,
        "unexpected_image_size": None,
        "flagged_images": {},
        "landmark_order": None,
        "gt_from_screen_max_err_mm": round(
            float(np.linalg.norm(screen_to_camera(columns(df, "screen"), cal) - gt, axis=1).max()),
            6,
        ),
        "face_rigid_offset_mm": {
            "median": round(float(np.median(rigid)), 4),
            "spread": round(float(np.ptp(rigid)), 6),
        },
        "fc_behind_camera": int((fc[:, 2] <= 0).sum()),
        "gaze_away_from_camera": int((g[:, 2] >= 0).sum()),  # z >= 0: not towards camera/screen
        "fc_distance_mm": {
            "min": round(float(np.linalg.norm(fc, axis=1).min()), 1),
            "max": round(float(np.linalg.norm(fc, axis=1).max()), 1),
        },
        "camera_reprojection_rms_px": round(cal["reprojection_rms"], 4),
    }
    if check_images:
        from PIL import Image

        missing, sizes, flags = 0, {}, {}
        lm = columns(df, "landmarks").reshape(-1, 6, 2)
        for path, points in zip(df["image_path"], lm, strict=True):
            image = folder / path
            if not image.is_file():
                missing += 1
                flags[path] = ["missing_image"]
                continue
            with Image.open(image) as im:
                w, h = im.size
            sizes[f"{w}x{h}"] = sizes.get(f"{w}x{h}", 0) + 1
            reasons = []
            if (w, h) != CALIBRATED_IMAGE_SIZE:
                # The intrinsics (and the head pose fitted with them) are for this size only.
                reasons.append(f"image_size_{w}x{h}")
            if ((points < 0) | (points >= [w, h])).any():
                reasons.append("landmark_outside_image")
            if reasons:
                flags[path] = reasons
        report |= {
            "missing_images": missing,
            "image_sizes": sizes,
            "landmarks_outside_image": sum("landmark_outside_image" in r for r in flags.values()),
            "unexpected_image_size": sum(
                any(x.startswith("image_size") for x in r) for r in flags.values()
            ),
            "flagged_images": flags,
        }
    order = landmark_order_severity(columns(df, "landmarks").reshape(-1, 6, 2))
    counts = {s: 0 for s in LANDMARK_ORDER_SEVERITIES}
    flags = report["flagged_images"]
    for path, severity in zip(df["image_path"], order, strict=True):
        if severity:
            counts[severity] += 1
            flags[path] = [*flags.get(path, []), f"landmark_order_{severity}"]
    report["landmark_order"] = counts
    report["flagged_images"] = flags
    report["passed"] = bool(
        report["gt_from_screen_max_err_mm"] <= GT_RECONSTRUCTION_TOL_MM
        and report["face_rigid_offset_mm"]["spread"] <= RIGID_FACE_TOL_MM
        and report["fc_behind_camera"] == 0
        and report["gaze_away_from_camera"] == 0
        and not report["missing_images"]
        and not report["landmarks_outside_image"]
        and not report["unexpected_image_size"]
        and not any(counts.values())
    )
    return report


def landmark_order_severity(landmarks: np.ndarray) -> list[str | None]:
    """V8 rule for (N, 6, 2) landmarks: 4 eye corners, then 2 mouth corners (image pixels).

    severe:   the eye corners are not strictly ordered in x (either direction), or a mouth corner
              is not strictly below every eye corner
    minor:    the mouth corners are within MOUTH_COINCIDENT_PX of each other in x
    moderate: the mouth corners are ordered in x opposite to the eye corners
    Precedence severe > minor > moderate; None if no rule fires.
    """
    lm = np.asarray(landmarks, np.float64).reshape(-1, 6, 2)
    d = np.diff(lm[:, :4, 0], axis=1)
    ordered = (d > 0).all(axis=1) | (d < 0).all(axis=1)
    below = lm[:, 4:, 1].min(axis=1) > lm[:, :4, 1].max(axis=1)
    mouth_dx = lm[:, 5, 0] - lm[:, 4, 0]
    coincident = np.abs(mouth_dx) <= MOUTH_COINCIDENT_PX
    opposite = (mouth_dx > 0) != (d[:, 0] > 0)
    out: list[str | None] = []
    for o, b, c, op in zip(ordered, below, coincident, opposite, strict=True):
        if not (o and b):
            out.append("severe")
        elif c:
            out.append("minor")
        elif op:
            out.append("moderate")
        else:
            out.append(None)
    return out


def landmark_order_report(raw_root: Path) -> dict:
    """Read-only V8 report over all participants: flagged image IDs and their severity."""
    flagged, counts = {}, {s: 0 for s in LANDMARK_ORDER_SEVERITIES}
    for pid in PARTICIPANTS:
        df = read_annotations(Path(raw_root) / pid / f"{pid}.txt")
        sev = landmark_order_severity(columns(df, "landmarks").reshape(-1, 6, 2))
        hits = {p: s for p, s in zip(df["image_path"], sev, strict=True) if s}
        if hits:
            flagged[pid] = hits
        for s in hits.values():
            counts[s] += 1
    return {
        "dataset": "mpiifacegaze",
        "decision": "V8 (MPIIFACEGAZE_REVIEW_DECISIONS.md)",
        "rule": "severe: eye corners not strictly x-ordered or mouth not below eyes; "
        "minor: mouth corners within 3 px in x; moderate: mouth x-order opposite to eyes; "
        "precedence severe > minor > moderate",
        "mouth_coincident_px": MOUTH_COINCIDENT_PX,
        "counts": counts,
        "flagged": flagged,
    }


# ----------------------------------------------------------------------------------------------
# §1.2 gaze vectors, §1.3 normalisation, §1.6 pitch/yaw


def gaze_vectors(df: pd.DataFrame) -> np.ndarray:
    """Documented definition (readme): gaze direction = gt - fc, camera coordinates, in mm."""
    return columns(df, "gt") - columns(df, "fc")


def vectors_to_pitch_yaw(v: np.ndarray) -> np.ndarray:
    """(N, 3) -> (N, 2) degrees; same convention as mpiifacegaze.vector_to_pitch_yaw."""
    v = np.asarray(v, np.float64)
    norm = np.linalg.norm(v, axis=-1)
    if (norm == 0).any():
        raise ValueError("zero-length gaze vector")
    pitch = np.arcsin(np.clip(-v[..., 1] / norm, -1.0, 1.0))
    yaw = np.arctan2(-v[..., 0], -v[..., 2])
    return np.degrees(np.stack([pitch, yaw], axis=-1))


def pitch_yaw_to_vectors(py: np.ndarray) -> np.ndarray:
    """Exact inverse of vectors_to_pitch_yaw, returning unit vectors."""
    p, y = np.radians(np.asarray(py, np.float64)).T
    return np.stack([-np.cos(p) * np.sin(y), -np.sin(p), -np.cos(p) * np.cos(y)], axis=-1)


def rotation_matrices(rvecs: np.ndarray) -> np.ndarray:
    """Rodrigues vectors (N, 3) -> rotation matrices (N, 3, 3); equals cv2.Rodrigues."""
    return Rotation.from_rotvec(np.asarray(rvecs, np.float64).reshape(-1, 3)).as_matrix()


def normalization_rotation(head_rvec: np.ndarray, face_center: np.ndarray) -> np.ndarray:
    """R (N, 3, 3): virtual camera looking at fc, x-axis along the head x-axis (no roll)."""
    fc = np.asarray(face_center, np.float64).reshape(-1, 3)
    hrx = rotation_matrices(head_rvec)[:, :, 0]
    forward = fc / np.linalg.norm(fc, axis=1, keepdims=True)
    down = np.cross(forward, hrx)
    down /= np.linalg.norm(down, axis=1, keepdims=True)
    right = np.cross(down, forward)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    return np.stack([right, down, forward], axis=1)


def virtual_camera(params: NormalizationParams) -> np.ndarray:
    c = params.size_px / 2
    return np.array([[params.focal_px, 0, c], [0, params.focal_px, c], [0, 0, 1.0]])


def warp_matrix(
    rotation: np.ndarray, face_center: np.ndarray, camera_matrix: np.ndarray, params
) -> np.ndarray:
    """W = C_norm S R C^-1 for one image (rotation (3, 3), face_center (3,))."""
    scale = np.diag([1.0, 1.0, params.distance_mm / np.linalg.norm(face_center)])
    return virtual_camera(params) @ scale @ rotation @ np.linalg.inv(camera_matrix)


def normalize_gaze(gaze: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Unit gaze in the normalised camera: R g (rotation only, as §1.3 states)."""
    g = np.einsum("nij,nj->ni", rotation, np.asarray(gaze, np.float64).reshape(-1, 3))
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def normalize_head(head_rvec: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Head rotation in the normalised camera, R hR, as Rodrigues vectors (N, 3)."""
    m = rotation @ rotation_matrices(head_rvec)
    return Rotation.from_matrix(m).as_rotvec()


def warp_face(
    image_bgr: np.ndarray,
    warp: np.ndarray,
    params: NormalizationParams,
    camera_matrix: np.ndarray | None = None,
    dist_coeffs: np.ndarray | None = None,
    undistort: bool = False,
) -> np.ndarray:
    """§1.3 warp; returns RGB uint8 (size, size, 3). Undistortion only if explicitly requested."""
    if image_bgr.dtype != np.uint8 or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("expected an 8-bit 3-channel image")
    if undistort:
        if camera_matrix is None or dist_coeffs is None:
            raise ValueError("undistortion needs the camera matrix and distortion coefficients")
        image_bgr = cv2.undistort(image_bgr, camera_matrix, dist_coeffs)
    out = cv2.warpPerspective(image_bgr, warp, (params.size_px, params.size_px))
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


# ----------------------------------------------------------------------------------------------
# §1.4 resize, §1.5 pixel normalisation


def resize_rgb(image: np.ndarray, size: int = OUTPUT_SIZE, interpolation: int | None = None):
    """§1.4: 224 x 224, 8-bit RGB. No-op when the warp already produced that size.

    A resize is needed only if the approved warp size differs from 224; the interpolation is not
    documented, so it must then be given explicitly.
    """
    if image.dtype != np.uint8:
        raise ValueError("§1.4 keeps 8-bit RGB")
    if image.shape[:2] == (size, size):
        return image
    if interpolation is None:
        raise ValueError("resize interpolation is not documented; pass it explicitly")
    return cv2.resize(image, (size, size), interpolation=interpolation)


def imagenet_normalize(image_rgb: np.ndarray) -> np.ndarray:
    """§1.5: uint8 HWC RGB -> float32 CHW, (x / 255 - mean) / std. Applied at load time."""
    if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("expected an 8-bit RGB image")
    x = image_rgb.astype(np.float32) / 255.0
    return ((x - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)


def imagenet_denormalize(tensor: np.ndarray) -> np.ndarray:
    """Inverse of imagenet_normalize (for checks and display)."""
    x = tensor.transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------------------------
# Labels (§1.2 + §1.3 + §1.6) and the LOPO split


def participant_labels(folder: Path) -> pd.DataFrame:
    """Per-image targets. Independent of the unapproved focal length, distance and undistortion."""
    folder = Path(folder)
    df = read_annotations(folder / f"{folder.name}.txt")
    g = gaze_vectors(df)
    rot = normalization_rotation(columns(df, "head_rot"), columns(df, "fc"))
    g_norm = normalize_gaze(g, rot)
    py_cam = vectors_to_pitch_yaw(g)
    py_norm = vectors_to_pitch_yaw(g_norm)
    head_norm = normalize_head(columns(df, "head_rot"), rot)
    return pd.DataFrame(
        {
            "participant": folder.name,
            "image_path": df["image_path"],
            "eval_eye": df["eval_eye"],
            "gaze_pitch_cam_deg": py_cam[:, 0],
            "gaze_yaw_cam_deg": py_cam[:, 1],
            "gaze_pitch_norm_deg": py_norm[:, 0],
            "gaze_yaw_norm_deg": py_norm[:, 1],
            "head_rvec_norm_x": head_norm[:, 0],
            "head_rvec_norm_y": head_norm[:, 1],
            "head_rvec_norm_z": head_norm[:, 2],
            "face_distance_mm": np.linalg.norm(columns(df, "fc"), axis=1),
        }
    )


def lopo_splits(participants=PARTICIPANTS, n_validation: int = N_VALIDATION) -> list[dict]:
    """One fold per participant. Validation: the next n participants in cyclic order.

    MODEL_EVALUATION_PLAN §2 asks for 2 validation participants drawn from the training
    participants; the cyclic rule is deterministic and uses every participant for validation
    exactly n times.
    """
    ids = sorted(participants)
    if len(set(ids)) != len(ids) or len(ids) < n_validation + 2:
        raise ValueError("need distinct participants, at least n_validation + 2")
    folds = []
    for i, test in enumerate(ids):
        val = [ids[(i + k) % len(ids)] for k in range(1, n_validation + 1)]
        train = [p for p in ids if p != test and p not in val]
        folds.append({"fold": i, "test": [test], "validation": val, "train": train})
    return folds


def check_splits(folds: list[dict], participants=PARTICIPANTS) -> None:
    """Raise if any fold shares a participant between partitions or misses one."""
    everyone = set(participants)
    tested = []
    for f in folds:
        parts = [set(f["train"]), set(f["validation"]), set(f["test"])]
        if any(a & b for i, a in enumerate(parts) for b in parts[i + 1 :]):
            raise ValueError(f"fold {f['fold']}: a participant is in two partitions")
        if set().union(*parts) != everyone:
            raise ValueError(f"fold {f['fold']}: partitions do not cover every participant")
        tested += f["test"]
    if sorted(tested) != sorted(everyone):
        raise ValueError("every participant must be the test participant exactly once")


def split_document(rows_per_participant: dict | None = None) -> dict:
    folds = lopo_splits()
    check_splits(folds)
    return {
        "dataset": "mpiifacegaze",
        "scheme": "leave-one-participant-out",
        "source": "DATASET_ANALYSIS.md §5, MODEL_EVALUATION_PLAN.md §2",
        "validation_rule": "next 2 participants in cyclic order of pXX (deterministic)",
        "participants": list(PARTICIPANTS),
        "rows_per_participant": rows_per_participant,
        "folds": folds,
    }


# ----------------------------------------------------------------------------------------------
# §1.3 visual check


def review_sample(n_rows: int, participant: str, n: int = N_REVIEW, seed: int = REVIEW_SEED):
    """Row indices of the visual-check sample: fixed seed, distinct per participant."""
    rng = np.random.default_rng([seed, int(participant[1:])])
    return np.sort(rng.choice(n_rows, size=min(n, n_rows), replace=False))


def gaze_arrow_2d(pitch_yaw_deg: np.ndarray, length: float) -> np.ndarray:
    """Image-plane arrow (dx, dy) of a gaze direction in a camera looking along +z.

    It is the projection direction of the unit vector: dx = -L sin(yaw) cos(pitch),
    dy = -L sin(pitch), the same drawing as in the authors' demo.
    """
    p, y = np.radians(np.asarray(pitch_yaw_deg, np.float64))
    return np.array([-length * np.sin(y) * np.cos(p), -length * np.sin(p)])


def _draw_arrow(img, start, delta, colour):
    s = tuple(int(round(v)) for v in start)
    e = tuple(int(round(a + b)) for a, b in zip(start, delta, strict=True))
    cv2.arrowedLine(img, s, e, colour, 2, cv2.LINE_AA, tipLength=0.2)


def review_sheets(folder: Path, params: NormalizationParams, undistort: bool) -> dict:
    """Two contact sheets (RGB) for one participant, plus the sampled rows.

    normalised: 20 warped crops with the normalised gaze arrow from the image centre.
    original:   the same 20 source images (downscaled) with the 6 landmarks and the
                gt - fc arrow projected from fc with the camera matrix (sign-convention check).
    """
    folder = Path(folder)
    df = read_annotations(folder / f"{folder.name}.txt")
    cal = read_calibration(folder)
    idx = review_sample(len(df), folder.name)
    labels = participant_labels(folder).iloc[idx]
    hr, fc, g = columns(df, "head_rot")[idx], columns(df, "fc")[idx], gaze_vectors(df)[idx]
    lm = columns(df, "landmarks")[idx].reshape(-1, 6, 2)
    rot = normalization_rotation(hr, fc)
    crops, originals = [], []
    for k, row in enumerate(idx):
        image = cv2.imread(str(folder / df["image_path"].iloc[row]), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(df["image_path"].iloc[row])
        w = warp_matrix(rot[k], fc[k], cal["camera_matrix"], params)
        crop = warp_face(image, w, params, cal["camera_matrix"], cal["dist_coeffs"], undistort)
        centre = (params.size_px / 2, params.size_px / 2)
        py = labels[["gaze_pitch_norm_deg", "gaze_yaw_norm_deg"]].to_numpy()[k]
        _draw_arrow(crop, centre, gaze_arrow_2d(py, params.size_px * 0.4), (0, 255, 0))
        cv2.putText(crop, str(k + 1), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        crops.append(crop)
        orig = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        for x, y in lm[k]:
            cv2.circle(orig, (int(x), int(y)), 4, (255, 0, 0), -1)
        tip = fc[k] + 150.0 * g[k] / np.linalg.norm(g[k])
        proj, _ = cv2.projectPoints(
            np.stack([fc[k], tip]), np.zeros(3), np.zeros(3), cal["camera_matrix"], None
        )
        a, b = proj.reshape(2, 2)
        _draw_arrow(orig, a, b - a, (0, 255, 0))
        originals.append(cv2.resize(orig, (320, 180), interpolation=cv2.INTER_AREA))

    def grid(tiles, cols=5):
        rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
        width = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows]
        return np.vstack(rows)

    return {
        "normalized": grid(crops),
        "original": grid(originals),
        "rows": [int(i) for i in idx],
        "images": list(df["image_path"].iloc[idx]),
    }


# ----------------------------------------------------------------------------------------------
# Command line


def _write_atomic(path: Path, write: Callable[[Path], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp" + path.suffix)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _json(path: Path, obj) -> None:
    text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    _write_atomic(path, lambda p: p.write_text(text, encoding="utf-8"))


def write_split_once(path: Path, split: dict) -> bool:
    """Write the split file only if it is missing. An existing file is never rewritten.

    Returns True when the file on disk equals `split` (written now or already identical),
    False when an existing file differs; it is then left untouched.
    """
    text = json.dumps(split, indent=2, allow_nan=False) + "\n"
    if path.is_file():
        return path.read_text(encoding="utf-8") == text
    _json(path, split)
    return True


def _decision_status(key: str) -> str:
    path = REPO_ROOT / "data" / "metadata" / "mpiifacegaze_decisions.json"
    if not path.is_file():
        return "not recorded"
    return json.loads(path.read_text(encoding="utf-8"))["decisions"][key]["status"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MPIIFaceGaze preprocessing (§1.1-1.6).")
    parser.add_argument(
        "--review-candidate",
        action="store_true",
        help="also write visual-check sheets with the CANDIDATE normalisation parameters",
    )
    args = parser.parse_args(argv)
    root = data_dir()
    raw = root / RAW_SUBDIR
    missing = [p for p in PARTICIPANTS if not (raw / p).is_dir()]
    if missing:
        print(f"error: participant folders missing under {RAW_SUBDIR}: {missing}", file=sys.stderr)
        return 2

    validation, labels = {}, []
    for pid in PARTICIPANTS:
        validation[pid] = validate_participant(raw / pid)
        part = participant_labels(raw / pid)
        flags = validation[pid]["flagged_images"]
        # Flagged rows are kept and marked, never dropped: exclusion is a review decision (§1.1).
        part["integrity_flags"] = [";".join(flags.get(p, [])) for p in part["image_path"]]
        labels.append(part)
    table = pd.concat(labels, ignore_index=True)
    out = root / INTERIM_SUBDIR
    _write_atomic(out / "labels.csv", lambda p: table.to_csv(p, index=False))

    split = split_document({p: validation[p]["rows"] for p in PARTICIPANTS})
    if not write_split_once(SPLIT_PATH, split):
        print(
            f"error: {SPLIT_PATH} differs from the computed split; not overwritten", file=sys.stderr
        )
        return 3

    def stats(col):
        v = table[col]
        return {
            "min": round(float(v.min()), 2),
            "max": round(float(v.max()), 2),
            "mean": round(float(v.mean()), 2),
            "std": round(float(v.std()), 2),
        }

    meta = {
        "dataset": "mpiifacegaze",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "labels prepared; crops are written separately (mpiifacegaze_crops --all)",
        "steps": "PREPROCESSING_STRATEGY.md §1.1-1.3, §1.6 (labels); §1.4-1.5 implemented, "
        "applied when crops are written",
        "pitch_yaw_convention": "pitch = asin(-y/|v|), yaw = atan2(-x, -z), degrees",
        "normalization": {
            "rotation": "R = [right; down; forward], forward = fc/|fc|, from head x-axis",
            "gaze": "R (gt - fc), unit",
            "candidate_params": asdict(CANDIDATE_PARAMS),
            "candidate_undistort": CANDIDATE_UNDISTORT,
            "candidate_source": CANDIDATE_SOURCE,
            # Recorded decision, never set here: MPIIFACEGAZE_REVIEW_DECISIONS.md / V1.
            "v1_status": _decision_status("V1"),
            "v2_status": _decision_status("V2"),
        },
        "rows": len(table),
        "participants_passed_integrity": sum(v["passed"] for v in validation.values()),
        "flagged_rows": int((table["integrity_flags"] != "").sum()),
        # labels.csv keeps every row; exclusions (V3, V5, V6) are applied at load time only.
        "excluded_rows": 0,
        "exclusions_applied_at_load": "data/metadata/mpiifacegaze_exclusions.json",
        "label_stats_deg": {
            c: stats(c)
            for c in (
                "gaze_pitch_cam_deg",
                "gaze_yaw_cam_deg",
                "gaze_pitch_norm_deg",
                "gaze_yaw_norm_deg",
            )
        },
    }
    _json(out / "preprocess_meta.json", meta)
    _json(METADATA_PATH, meta | {"per_participant": validation})

    if args.review_candidate:
        index = {
            "params": asdict(CANDIDATE_PARAMS),
            "undistort": CANDIDATE_UNDISTORT,
            "source": CANDIDATE_SOURCE,
            "seed": REVIEW_SEED,
            "participants": {},
        }
        for pid in PARTICIPANTS:
            sheets = review_sheets(raw / pid, CANDIDATE_PARAMS, CANDIDATE_UNDISTORT)
            for kind in ("normalized", "original"):
                path = out / "visual_check" / f"{pid}_{kind}.png"
                image = cv2.cvtColor(sheets[kind], cv2.COLOR_RGB2BGR)
                _write_atomic(path, lambda p, im=image: cv2.imwrite(str(p), im))
            index["participants"][pid] = {"rows": sheets["rows"], "images": sheets["images"]}
        _json(out / "visual_check" / "index.json", index)

    summary = {k: meta[k] for k in ("status", "rows", "participants_passed_integrity")}
    print(
        json.dumps(
            summary | {"failed": [p for p, v in validation.items() if not v["passed"]]}, indent=2
        )
    )
    return 0 if meta["participants_passed_integrity"] == len(PARTICIPANTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
