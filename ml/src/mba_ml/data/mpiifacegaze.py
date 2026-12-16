"""MPIIFaceGaze annotation layout as documented in the DaRUS metadata (DOI 10.18419/DARUS-3240).

Each participant folder pXX/ is documented to contain pXX.txt with one row per image
and 28 whitespace-separated dimensions, plus a Calibration/ folder. Image format,
resolution and the location of the pupil-centre annotations are NOT documented in
the metadata we could read; mba_ml.data.verify measures them from the files.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Dimension index (1-based in the documentation) -> column name.
ANNOTATION_COLUMNS: tuple[str, ...] = (
    "image_path",  # dim 1
    "screen_gaze_x_px",  # dim 2
    "screen_gaze_y_px",  # dim 3
    *(f"landmark_{i}_{axis}" for i in range(1, 7) for axis in ("x", "y")),  # dims 4-15
    "head_rot_x",  # dims 16-18: head pose rotation (camera coordinates)
    "head_rot_y",
    "head_rot_z",
    "head_trans_x",  # dims 19-21: head pose translation
    "head_trans_y",
    "head_trans_z",
    "face_center_x",  # dims 22-24: fc, face centre (camera coordinates)
    "face_center_y",
    "face_center_z",
    "gaze_target_x",  # dims 25-27: gt, 3D gaze target (camera coordinates)
    "gaze_target_y",
    "gaze_target_z",
    "eval_eye",  # dim 28: eye used in the Zhang et al. 2015 evaluation subset
)
assert len(ANNOTATION_COLUMNS) == 28

CALIBRATION_FILES = ("Camera.mat", "monitorPose.mat")  # screen-size file name verified on disk


@dataclass(frozen=True)
class GazeAngles:
    pitch_deg: float
    yaw_deg: float


def gaze_vector(face_center: tuple[float, float, float], gaze_target: tuple[float, float, float]):
    """Documented definition: gaze direction = gt - fc (camera coordinates)."""
    return tuple(t - c for t, c in zip(gaze_target, face_center, strict=True))


def vector_to_pitch_yaw(vec: tuple[float, float, float]) -> GazeAngles:
    """Convert a 3D gaze direction (camera coordinates, camera looking along +z) to angles.

    Convention used throughout this project (and common in the MPIIGaze literature):
    pitch = asin(-y / |v|), yaw = atan2(-x, -z). The sign convention is checked against
    the data in Phase 4 before any model is trained.
    """
    x, y, z = vec
    norm = math.sqrt(x * x + y * y + z * z)
    if norm == 0:
        raise ValueError("Zero-length gaze vector")
    pitch = math.asin(-y / norm)
    yaw = math.atan2(-x, -z)
    return GazeAngles(math.degrees(pitch), math.degrees(yaw))


def angular_error_deg(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    """Angle between two 3D gaze vectors, in degrees (the standard gaze-estimation error)."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    cos = max(-1.0, min(1.0, dot / (na * nb)))
    return math.degrees(math.acos(cos))
