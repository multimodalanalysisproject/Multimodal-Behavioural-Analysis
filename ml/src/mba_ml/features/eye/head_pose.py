"""Head pose and face centre from six facial landmarks, in the MPIIFaceGaze convention.

The gaze CNN is trained on crops normalised with the dataset's head pose and face centre
(`mpiifacegaze_prep.normalization_rotation`). At webcam time both must be estimated from landmarks,
in the same convention:

- Face model: the 6-point model fitted by least squares to the dataset's own clean annotated poses
  (`data/metadata/verification/mpiifacegaze_v6_headpose.json`, `model_mm`). Points, in order: the
  four eye corners left to right in the image, then the two mouth corners left to right (for a
  non-mirrored image: subject's right eye outer, right eye inner, left eye inner, left eye outer,
  right mouth corner, left mouth corner). Head frame: x to the image right, y down, z away from
  the camera for a frontal face (a frontal face has a rotation near identity).
- Face centre: fc = R @ mean(model) + t. On the real annotations this reproduces the dataset's fc
  within 0.024 mm (checked 2026-12-24; `pnp_validation_report`).

Known limit, measured on the real annotations (`pnp_validation_report`): the six points are almost
coplanar (depth spread +-0.6 mm), so out-of-plane head rotation is ambiguous for landmark noise of
1-3 px. The two mirror solutions fit about equally well, and the fitted head yaw/pitch can be tens
of degrees from the dataset's value. The NORMALISATION is barely affected, because it uses only the
head x-axis (roll) and the face centre: its rotation differs from the dataset's by a median of
about 0.1 deg. Use the head pose here for normalisation only; do not report its yaw/pitch as
head-orientation features.

Webcam intrinsics are usually unknown. `CameraModel.from_fov` assumes a pinhole camera with a
horizontal field of view, the principal point at the image centre and no distortion. See
documentation/WEBCAM_GAZE_PIPELINE.md for what this assumption costs.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from mba_ml.data.verify import REPO_ROOT, data_dir

# Least-squares 6-point face model, mm (mpiifacegaze_v6_headpose.json "model_mm"; a test pins it).
FACE_MODEL_MM = np.array(
    [
        [-45.373, -0.399, 0.589],
        [-20.882, 0.025, -0.159],
        [21.093, 0.125, -0.233],
        [45.146, -0.185, 0.296],
        [-25.721, 68.988, -0.044],
        [25.703, 68.586, -0.578],
    ]
)
FACE_MODEL_SOURCE = "data/metadata/verification/mpiifacegaze_v6_headpose.json (model_mm)"
FACE_CENTER_MM = FACE_MODEL_MM.mean(axis=0)  # fc = R @ FACE_CENTER_MM + t

DEFAULT_HFOV_DEG = 60.0  # ASSUMPTION for an uncalibrated webcam; see the module docstring
# Reprojection RMS / outer-eye-corner span above this rejects a pose. On the real annotations the
# ratio has median 0.010, p99 0.043 and max 0.048 (checked 2026-12-24, every 61st image).
MAX_REPROJECTION_REL = 0.06
FACE_DISTANCE_RANGE_MM = (200.0, 1500.0)  # plausible camera-to-face distances for a desk webcam
VALIDATION_PATH = REPO_ROOT / "data" / "metadata" / "verification" / "webcam_headpose_pnp.json"


@dataclass(frozen=True)
class CameraModel:
    """Pinhole intrinsics for one camera and image size."""

    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]  # (width, height)
    source: str  # "assumed_fov" or "calibrated"

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float = DEFAULT_HFOV_DEG) -> CameraModel:
        """Square pixels, principal point at the centre, no distortion, given horizontal FOV."""
        if width <= 0 or height <= 0 or not 10.0 < hfov_deg < 170.0:
            raise ValueError("need a positive image size and a horizontal FOV in (10, 170) deg")
        f = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
        k = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
        return cls(k, np.zeros(5), (int(width), int(height)), "assumed_fov")

    @classmethod
    def calibrated(cls, camera_matrix, dist_coeffs, width: int, height: int) -> CameraModel:
        """Intrinsics from a real calibration (e.g. cv2.calibrateCamera with a chessboard)."""
        k = np.asarray(camera_matrix, np.float64).reshape(3, 3)
        d = np.asarray(dist_coeffs, np.float64).ravel()
        return cls(k, d, (int(width), int(height)), "calibrated")

    def to_dict(self) -> dict:
        return {
            "camera_matrix": self.camera_matrix.tolist(),
            "dist_coeffs": self.dist_coeffs.tolist(),
            "image_size": list(self.image_size),
            "source": self.source,
        }


@dataclass(frozen=True)
class HeadPose:
    rvec: np.ndarray  # (3,) Rodrigues, model -> camera
    tvec: np.ndarray  # (3,) mm
    face_center: np.ndarray  # (3,) mm, camera frame
    reprojection_rms_px: float

    @property
    def rotation(self) -> np.ndarray:
        return cv2.Rodrigues(self.rvec)[0]

    @property
    def distance_mm(self) -> float:
        return float(np.linalg.norm(self.face_center))


def _rms(model, rvec, tvec, points, camera: CameraModel) -> float:
    proj, _ = cv2.projectPoints(model, rvec, tvec, camera.camera_matrix, camera.dist_coeffs)
    return float(np.sqrt(((proj.reshape(-1, 2) - points) ** 2).sum(axis=1).mean()))


def estimate_head_pose(
    points: np.ndarray, camera: CameraModel, model: np.ndarray = FACE_MODEL_MM
) -> HeadPose | None:
    """6-point PnP in the dataset convention; None if no plausible pose exists.

    Both planar (IPPE) solutions are refined on the full model and the one with the lower
    reprojection error is kept. A solution is rejected if the face is not in front of the camera or
    faces away from it (head z-axis against the camera's; R[2, 2] <= 0). The second rule matters:
    a mirrored image of a near-planar face fits a turned-away pose almost perfectly. In the real
    annotations R[2, 2] is at least 0.51. None if no solution survives or a point is not finite.
    """
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    if pts.shape != (6, 2) or not np.isfinite(pts).all():
        return None
    planar = model.copy()
    planar[:, 2] = 0.0
    try:
        n, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            planar, pts, camera.camera_matrix, camera.dist_coeffs, flags=cv2.SOLVEPNP_IPPE
        )
    except cv2.error:
        return None
    best = None
    for r0, t0 in zip(rvecs[:n], tvecs[:n], strict=True):
        try:
            ok, r, t = cv2.solvePnP(
                model,
                pts,
                camera.camera_matrix,
                camera.dist_coeffs,
                r0.copy(),
                t0.copy(),
                True,
                cv2.SOLVEPNP_ITERATIVE,
            )
        except cv2.error:
            continue
        if not ok or t.ravel()[2] <= 0 or cv2.Rodrigues(r)[0][2, 2] <= 0:
            continue
        err = _rms(model, r, t, pts, camera)
        if best is None or err < best[0]:
            best = (err, r.ravel(), t.ravel())
    if best is None:
        return None
    err, r, t = best
    fc = cv2.Rodrigues(r)[0] @ model.mean(axis=0) + t
    if fc[2] <= 0:
        return None
    return HeadPose(r, t, fc, err)


def rotation_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle of the rotation taking b to a."""
    c = (np.trace(np.asarray(a).T @ np.asarray(b)) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


# ----------------------------------------------------------------------------------------------
# Validation on the real MPIIFaceGaze annotations (read-only)


def pnp_validation_report(raw_root: Path, step: int = 61) -> dict:
    """Compare PnP on the annotated landmarks with the dataset's own head pose and fc.

    Uses every `step`-th image of every participant with the participant's real calibration. Reads
    the annotation and calibration files only.
    """
    from mba_ml.features.eye import mpiifacegaze_prep as prep

    def stats(v):
        v = np.asarray(v, np.float64)
        return {
            "median": round(float(np.median(v)), 3),
            "p95": round(float(np.quantile(v, 0.95)), 3),
            "p99": round(float(np.quantile(v, 0.99)), 3),
            "max": round(float(v.max()), 3),
        }

    out = {k: [] for k in ("head_deg", "norm_deg", "fc_mm", "gaze_cam_deg", "rms_px", "fc_model")}
    failed = 0
    for pid in prep.PARTICIPANTS:
        folder = Path(raw_root) / pid
        df = prep.read_annotations(folder / f"{pid}.txt")
        cal = prep.read_calibration(folder)
        w, h = prep.CALIBRATED_IMAGE_SIZE
        camera = CameraModel.calibrated(cal["camera_matrix"], cal["dist_coeffs"], w, h)
        hr, ht = prep.columns(df, "head_rot"), prep.columns(df, "head_trans")
        fc = prep.columns(df, "fc")
        lm = prep.columns(df, "landmarks").reshape(-1, 6, 2)
        rot = prep.rotation_matrices(hr)
        out["fc_model"].extend(
            np.linalg.norm(np.einsum("nij,j->ni", rot, FACE_CENTER_MM) + ht - fc, axis=1)
        )
        r_true = prep.normalization_rotation(hr, fc)
        g = prep.gaze_vectors(df)
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        for i in range(0, len(df), step):
            pose = estimate_head_pose(lm[i], camera)
            if pose is None:
                failed += 1
                continue
            r_est = prep.normalization_rotation(pose.rvec[None], pose.face_center[None])[0]
            # a perfect CNN predicts the true normalised gaze; de-normalise with the estimate
            g_cam = r_est.T @ (r_true[i] @ g[i])
            out["head_deg"].append(rotation_angle_deg(pose.rotation, rot[i]))
            out["norm_deg"].append(rotation_angle_deg(r_est, r_true[i]))
            out["fc_mm"].append(np.linalg.norm(pose.face_center - fc[i]))
            out["gaze_cam_deg"].append(np.degrees(np.arccos(np.clip(g_cam @ g[i], -1, 1))))
            out["rms_px"].append(pose.reprojection_rms_px)
    return {
        "purpose": "webcam head pose: 6-point PnP vs the MPIIFaceGaze annotated pose and fc",
        "read_only": True,
        "face_model": FACE_MODEL_SOURCE,
        "sample": {"step": step, "images": len(out["rms_px"]), "pnp_failed": failed},
        "fc_from_model_vs_annotated_mm": stats(out["fc_model"]),
        "pnp_vs_annotated": {
            "head_rotation_deg": stats(out["head_deg"]),
            "normalisation_rotation_deg": stats(out["norm_deg"]),
            "face_center_mm": stats(out["fc_mm"]),
            "gaze_camera_frame_deg_if_cnn_perfect": stats(out["gaze_cam_deg"]),
            "reprojection_rms_px": stats(out["rms_px"]),
        },
        "conclusion": (
            "Head yaw/pitch from 6 near-coplanar points is ambiguous (large head_rotation_deg "
            "tail); the normalisation rotation and the de-normalised gaze are not. Use the pose "
            "for normalisation only."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate 6-point PnP on MPIIFaceGaze (read-only)."
    )
    parser.add_argument("--step", type=int, default=61)
    parser.add_argument("--output", type=Path, default=VALIDATION_PATH)
    args = parser.parse_args(argv)
    from mba_ml.features.eye.mpiifacegaze_prep import RAW_SUBDIR

    raw = data_dir() / RAW_SUBDIR
    if not raw.is_dir():
        print(f"error: {raw} not found", file=sys.stderr)
        return 2
    report = pnp_validation_report(raw, args.step)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["pnp_vs_annotated"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
