"""Webcam intrinsic calibration with a printed chessboard (Phase 4).

    python -m mba_ml.features.eye.camera_calibration calibrate --images DIR --cols 9 --rows 6 \
        --square-mm 25 --output camera.json [--label NAME] [--free-k3]
    python -m mba_ml.features.eye.camera_calibration capture --camera 0 --width 1280 --height 720 \
        --cols 9 --rows 6 --output-dir DIR --consent-confirmed

`calibrate` reads still images only. It finds the inner chessboard corners, estimates the camera
matrix and distortion coefficients (cv2.calibrateCameraExtended), computes the RMS and per-view
reprojection errors, runs the quality checks (`QualityThresholds`) and writes a JSON file
(schema SCHEMA). `load_calibration` reads that file back as a `head_pose.CameraModel`, refusing
a wrong schema, non-finite values, a different image size or a failed calibration; the webcam
pipeline (`webcam_gaze --calibration`) uses it.

`capture` (never run by the project so far) opens a live camera at a fixed resolution, shows a
preview with the detected corners, and saves a single still image only when SPACE is pressed and
the board is visible. It saves no video and refuses to start without --consent-confirmed. See
documentation/WEBCAM_CALIBRATION.md for how to collect images.

Distortion model: (k1, k2, p1, p2, k3) with k3 fixed at 0 by default (--free-k3 frees it); k3
tends to overfit on webcams. The images are referenced in the JSON by file name and SHA-256 only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from mba_ml.features.eye.head_pose import CameraModel

SCHEMA = "mba-camera-calibration/1"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
MIN_VIEWS_TO_SOLVE = 4  # below this the solver is not attempted at all
COVERAGE_GRID = 3  # the image is split into COVERAGE_GRID x COVERAGE_GRID cells
HOLDOUT_EVERY = 5  # hold-out validation keeps out every 5th usable view
HOLDOUT_MIN_VIEWS = 10  # fewer usable views: hold-out validation is not assessable
PAGES_MM = {"A4 landscape": (297.0, 210.0), "US Letter landscape": (279.4, 215.9)}


class CalibrationError(ValueError):
    """The images cannot be calibrated, or a calibration file is not usable."""


@dataclass(frozen=True)
class Board:
    """Chessboard by its INNER corners (a board of 10 x 7 squares has 9 x 6 inner corners)."""

    cols: int
    rows: int
    square_mm: float

    def __post_init__(self) -> None:
        if self.cols < 3 or self.rows < 3:
            raise ValueError("the board needs at least 3 x 3 inner corners")
        if not self.square_mm > 0:
            raise ValueError("square size must be positive (mm)")

    @property
    def pattern_size(self) -> tuple[int, int]:
        return (self.cols, self.rows)

    def object_points(self) -> np.ndarray:
        """(rows*cols, 3) float32, mm, z = 0, row by row: OpenCV's corner order."""
        grid = np.mgrid[0 : self.cols, 0 : self.rows].T.reshape(-1, 2)
        pts = np.zeros((self.cols * self.rows, 3), np.float32)
        pts[:, :2] = grid * self.square_mm
        return pts


@dataclass(frozen=True)
class QualityThresholds:
    """Pass / warn / fail limits. These are common calibration practice, not values measured in
    this project; record a deviation in the calibration notes if a camera cannot meet them."""

    min_views_fail: int = 10
    min_views_warn: int = 15
    rms_warn_px: float = 0.5
    rms_fail_px: float = 1.0
    view_error_warn_px: float = 1.0  # any single view above this
    view_error_outlier_factor: float = 2.0  # a view above factor x median ...
    view_error_outlier_floor_px: float = 0.3  # ... and above this is an outlier
    coverage_warn: float = 1.0  # share of the 3 x 3 image cells containing corners
    coverage_fail: float = 6 / 9
    max_tilt_warn_deg: float = 20.0  # largest board tilt from fronto-parallel
    max_tilt_fail_deg: float = 10.0
    tilt_range_warn_deg: float = 15.0  # horizontal and vertical tilt must each vary this much
    principal_offset_warn: float = 0.10  # |c - centre| / size, per axis
    principal_offset_fail: float = 0.25
    aspect_warn: float = 0.03  # |fx / fy - 1|
    aspect_fail: float = 0.10
    hfov_range_deg: tuple[float, float] = (30.0, 120.0)
    focal_std_warn: float = 0.01  # std(fx) / fx, likewise fy
    focal_std_fail: float = 0.03
    principal_std_warn: float = 0.02  # std(cx) / width, likewise cy / height
    principal_std_fail: float = 0.05


def _gray(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def detect_corners(image: np.ndarray, board: Board) -> np.ndarray | None:
    """(rows*cols, 2) float32 subpixel inner corners, or None if the whole board is not found.

    Tries the sector-based detector (cv2.findChessboardCornersSB) first, then the classic one
    with cornerSubPix refinement."""
    gray = _gray(image)
    found, corners = cv2.findChessboardCornersSB(
        gray, board.pattern_size, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    )
    if not found:
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        found, corners = cv2.findChessboardCorners(gray, board.pattern_size, flags=flags)
        if not found:
            return None
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    pts = np.asarray(corners, np.float32).reshape(-1, 2)
    return pts if len(pts) == board.cols * board.rows else None


def calibrate_points(
    image_points: Sequence[np.ndarray],
    board: Board,
    image_size: tuple[int, int],
    *,
    fix_k3: bool = True,
) -> dict:
    """Intrinsics from detected corners. image_size is (width, height)."""
    if len(image_points) < MIN_VIEWS_TO_SOLVE:
        raise CalibrationError(
            f"{len(image_points)} usable views; at least {MIN_VIEWS_TO_SOLVE} are needed to solve"
        )
    obj = [board.object_points() for _ in image_points]
    img = [np.asarray(p, np.float32).reshape(-1, 1, 2) for p in image_points]
    flags = cv2.CALIB_FIX_K3 if fix_k3 else 0
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-9)
    rms, k, d, rvecs, tvecs, std_intr, _, per_view = cv2.calibrateCameraExtended(
        obj, img, tuple(int(v) for v in image_size), None, None, flags=flags, criteria=criteria
    )
    return {
        "rms_px": float(rms),
        "camera_matrix": np.asarray(k, np.float64),
        "dist_coeffs": np.asarray(d, np.float64).ravel()[:5],
        "rvecs": [np.asarray(r, np.float64).ravel() for r in rvecs],
        "tvecs": [np.asarray(t, np.float64).ravel() for t in tvecs],
        "std_intrinsics": np.asarray(std_intr, np.float64).ravel(),
        "per_view_rms_px": np.asarray(per_view, np.float64).ravel(),
        "fix_k3": fix_k3,
    }


def reprojection_errors(
    image_points: Sequence[np.ndarray], board: Board, solution: dict
) -> np.ndarray:
    """Per-view RMS reprojection error (px), recomputed with cv2.projectPoints."""
    out = []
    for pts, r, t in zip(image_points, solution["rvecs"], solution["tvecs"], strict=True):
        proj, _ = cv2.projectPoints(
            board.object_points(), r, t, solution["camera_matrix"], solution["dist_coeffs"]
        )
        diff = proj.reshape(-1, 2) - np.asarray(pts, np.float64).reshape(-1, 2)
        out.append(float(np.sqrt((diff**2).sum(axis=1).mean())))
    return np.asarray(out)


def board_tilts_deg(rvecs: Sequence[np.ndarray]) -> np.ndarray:
    """(N, 3): total tilt from fronto-parallel, tilt about the vertical axis (horizontal tilt)
    and about the horizontal axis (vertical tilt), degrees."""
    out = []
    for r in rvecs:
        n = cv2.Rodrigues(np.asarray(r, np.float64))[0][:, 2]
        n = n if n[2] >= 0 else -n
        out.append(
            [
                np.degrees(np.arccos(np.clip(n[2], -1, 1))),
                np.degrees(np.arctan2(n[0], n[2])),
                np.degrees(np.arctan2(n[1], n[2])),
            ]
        )
    return np.asarray(out, np.float64).reshape(-1, 3)


def coverage(image_points: Sequence[np.ndarray], image_size: tuple[int, int]) -> float:
    """Share of the COVERAGE_GRID x COVERAGE_GRID image cells that contain a detected corner."""
    w, h = image_size
    cells = set()
    for pts in image_points:
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        cx = np.clip((p[:, 0] / w * COVERAGE_GRID).astype(int), 0, COVERAGE_GRID - 1)
        cy = np.clip((p[:, 1] / h * COVERAGE_GRID).astype(int), 0, COVERAGE_GRID - 1)
        cells.update(zip(cx.tolist(), cy.tolist(), strict=True))
    return len(cells) / COVERAGE_GRID**2


def max_distortion_px(camera_matrix: np.ndarray, dist: np.ndarray, image_size) -> float:
    """Largest shift between distorted and undistorted position over the image border points."""
    w, h = image_size
    xs, ys = np.linspace(0, w - 1, 9), np.linspace(0, h - 1, 9)
    top_bottom = [(x, y) for x in xs for y in (0, h - 1)]
    sides = [(x, y) for y in ys for x in (0, w - 1)]
    border = np.array(top_bottom + sides, np.float64)
    und = cv2.undistortPoints(border.reshape(-1, 1, 2), camera_matrix, dist, P=camera_matrix)
    return float(np.linalg.norm(und.reshape(-1, 2) - border, axis=1).max())


def calibration_measures(
    image_points: Sequence[np.ndarray], board: Board, image_size, solution: dict
) -> dict:
    w, h = image_size
    k, std = solution["camera_matrix"], solution["std_intrinsics"]
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    errors = solution["per_view_rms_px"]
    median = float(np.median(errors))
    tilts = board_tilts_deg(solution["rvecs"])
    return {
        "views": len(image_points),
        "rms_px": solution["rms_px"],
        "per_view_rms_px": errors.tolist(),
        "max_view_rms_px": float(errors.max()),
        "median_view_rms_px": median,
        "coverage": coverage(image_points, image_size),
        "tilt_deg": tilts[:, 0].tolist(),
        "max_tilt_deg": float(tilts[:, 0].max()),
        "horizontal_tilt_range_deg": float(np.ptp(tilts[:, 1])),
        "vertical_tilt_range_deg": float(np.ptp(tilts[:, 2])),
        "board_distance_mm": [
            float(np.linalg.norm(cv2.Rodrigues(r)[0] @ board.object_points().mean(0) + t))
            for r, t in zip(solution["rvecs"], solution["tvecs"], strict=True)
        ],
        "hfov_deg": float(np.degrees(2 * np.arctan(w / (2 * fx)))),
        "vfov_deg": float(np.degrees(2 * np.arctan(h / (2 * fy)))),
        "aspect_error": float(abs(fx / fy - 1)),
        "principal_offset": [float(abs(cx - w / 2) / w), float(abs(cy - h / 2) / h)],
        "focal_std_rel": [float(std[0] / fx), float(std[1] / fy)],
        "principal_std_rel": [float(std[2] / w), float(std[3] / h)],
        "max_distortion_px": max_distortion_px(k, solution["dist_coeffs"], image_size),
    }


def assess_quality(m: dict, t: QualityThresholds | None = None) -> dict:
    """Checks on calibration_measures output; verdict = worst status (fail > warn > pass)."""
    t = t or QualityThresholds()
    checks = []

    def add(name, value, status, detail):
        checks.append({"name": name, "value": value, "status": status, "detail": detail})

    def grade(bad_fail: bool, bad_warn: bool) -> str:
        return "fail" if bad_fail else "warn" if bad_warn else "pass"

    add("views", m["views"], grade(m["views"] < t.min_views_fail, m["views"] < t.min_views_warn),
        f"fail < {t.min_views_fail}, warn < {t.min_views_warn}")  # fmt: skip
    add("rms_px", round(m["rms_px"], 4),
        grade(m["rms_px"] > t.rms_fail_px, m["rms_px"] > t.rms_warn_px),
        f"fail > {t.rms_fail_px}, warn > {t.rms_warn_px}")  # fmt: skip
    worst = m["max_view_rms_px"]
    errors = np.asarray(m["per_view_rms_px"], np.float64)
    limit = max(t.view_error_outlier_factor * np.median(errors), t.view_error_outlier_floor_px)
    outliers = [int(i) for i in np.flatnonzero(errors > limit)]
    add("worst_view_rms_px", round(worst, 4),
        grade(False, worst > t.view_error_warn_px or bool(outliers)),
        f"warn > {t.view_error_warn_px} px, or any view > {t.view_error_outlier_factor} x "
        f"median and > {t.view_error_outlier_floor_px} px; outlier views: {outliers}")  # fmt: skip
    add("coverage", round(m["coverage"], 4),
        grade(m["coverage"] < t.coverage_fail - 1e-9, m["coverage"] < t.coverage_warn - 1e-9),
        f"share of {COVERAGE_GRID}x{COVERAGE_GRID} image cells with corners; "
        f"fail < {t.coverage_fail:.3f}, warn < {t.coverage_warn:.3f}")  # fmt: skip
    add("max_tilt_deg", round(m["max_tilt_deg"], 2),
        grade(m["max_tilt_deg"] < t.max_tilt_fail_deg, m["max_tilt_deg"] < t.max_tilt_warn_deg),
        f"fail < {t.max_tilt_fail_deg}, warn < {t.max_tilt_warn_deg}")  # fmt: skip
    spread = min(m["horizontal_tilt_range_deg"], m["vertical_tilt_range_deg"])
    add("tilt_variety_deg", round(spread, 2), grade(False, spread < t.tilt_range_warn_deg),
        f"smaller of horizontal/vertical tilt range; warn < {t.tilt_range_warn_deg}")  # fmt: skip
    po = max(m["principal_offset"])
    add("principal_point_offset", round(po, 4),
        grade(po > t.principal_offset_fail, po > t.principal_offset_warn),
        f"share of image size; fail > {t.principal_offset_fail}, "
        f"warn > {t.principal_offset_warn}")  # fmt: skip
    add("aspect_error", round(m["aspect_error"], 4),
        grade(m["aspect_error"] > t.aspect_fail, m["aspect_error"] > t.aspect_warn),
        f"|fx/fy - 1|; fail > {t.aspect_fail}, warn > {t.aspect_warn}")  # fmt: skip
    lo, hi = t.hfov_range_deg
    add("hfov_deg", round(m["hfov_deg"], 2), grade(not lo <= m["hfov_deg"] <= hi, False),
        f"fail outside [{lo}, {hi}]")  # fmt: skip
    fs = max(m["focal_std_rel"])
    add("focal_std_rel", round(fs, 5), grade(fs > t.focal_std_fail, fs > t.focal_std_warn),
        f"std(f)/f; fail > {t.focal_std_fail}, warn > {t.focal_std_warn}")  # fmt: skip
    ps = max(m["principal_std_rel"])
    add("principal_std_rel", round(ps, 5),
        grade(ps > t.principal_std_fail, ps > t.principal_std_warn),
        f"std(c)/size; fail > {t.principal_std_fail}, warn > {t.principal_std_warn}")  # fmt: skip
    statuses = [c["status"] for c in checks]
    verdict = "fail" if "fail" in statuses else "warn" if "warn" in statuses else "pass"
    return {
        "verdict": verdict,
        "checks": checks,
        "problems": [
            f"{c['name']}: {c['status']} ({c['value']}; {c['detail']})"
            for c in checks
            if c["status"] != "pass"
        ],  # fmt: skip
        "outlier_views": outliers,
        "thresholds": asdict(t),
    }


def holdout_validation(
    image_points: Sequence[np.ndarray],
    board: Board,
    image_size: tuple[int, int],
    full: dict,
    *,
    fix_k3: bool = True,
    every: int = HOLDOUT_EVERY,
) -> dict:
    """Advisory check on views the solver did not see. Every `every`-th view is held out, the
    camera is calibrated on the rest, and each held-out board is posed with those fixed
    intrinsics (cv2.solvePnP); its RMS reprojection error and the change in intrinsics relative to
    the full calibration are reported. It does not change the quality verdict.

    Heuristic flags (warn): held-out median RMS above max(2 x full RMS, 0.5 px), or a focal length
    or principal point that moves by more than 2% of its value or of the image size."""
    n = len(image_points)
    if n < HOLDOUT_MIN_VIEWS:
        return {"verdict": "not_assessable", "reason": f"{n} usable views (< {HOLDOUT_MIN_VIEWS})"}
    held = [i for i in range(n) if i % every == every - 1]
    train = [i for i in range(n) if i not in held]
    sol = calibrate_points([image_points[i] for i in train], board, image_size, fix_k3=fix_k3)
    k, d = sol["camera_matrix"], sol["dist_coeffs"]
    obj = board.object_points().astype(np.float64)
    errors = []
    for i in held:
        pts = np.asarray(image_points[i], np.float64).reshape(-1, 2)
        ok, r, tv = cv2.solvePnP(obj, pts, k, d)
        if not ok:
            errors.append(float("inf"))
            continue
        proj, _ = cv2.projectPoints(obj, r, tv, k, d)
        errors.append(float(np.sqrt(((proj.reshape(-1, 2) - pts) ** 2).sum(axis=1).mean())))
    errors_arr = np.asarray(errors)
    kf, w, h = full["camera_matrix"], *image_size
    change = {
        "fx": abs(k[0, 0] - kf[0, 0]) / kf[0, 0],
        "fy": abs(k[1, 1] - kf[1, 1]) / kf[1, 1],
        "cx": abs(k[0, 2] - kf[0, 2]) / w,
        "cy": abs(k[1, 2] - kf[1, 2]) / h,
    }
    limit = max(2 * full["rms_px"], 0.5)
    problems = []
    if not np.isfinite(errors_arr).all():
        problems.append("a held-out board could not be posed")
    elif float(np.median(errors_arr)) > limit:
        problems.append(f"held-out median RMS {np.median(errors_arr):.3f} px > {limit:.3f} px")
    problems += [f"{k_} moved {v:.1%}" for k_, v in change.items() if v > 0.02]
    finite = errors_arr[np.isfinite(errors_arr)]
    return {
        "verdict": "warn" if problems else "pass",
        "problems": problems,
        "held_out_views": len(held),
        "calibration_views": len(train),
        "held_out_rms_px": {
            "median": round(float(np.median(finite)), 4) if len(finite) else None,
            "max": round(float(finite.max()), 4) if len(finite) else None,
        },
        "calibration_rms_px": round(sol["rms_px"], 5),
        "intrinsics_change": {k_: round(float(v), 5) for k_, v in change.items()},
        "advisory": True,
    }


def render_board(
    board: Board, dpi: int = 300, margin_squares: float = 1.0
) -> tuple[np.ndarray, dict]:
    """A printable chessboard of (cols+1) x (rows+1) squares on a white margin, at `dpi`.

    The square is rounded to whole pixels, so the size printed at 100% can differ slightly from
    board.square_mm; the returned info gives the exact value. Always measure the print."""
    if dpi < 72 or margin_squares < 1:
        raise ValueError("dpi must be >= 72 and the margin at least one square")
    sq = round(board.square_mm / 25.4 * dpi)
    margin = round(margin_squares * sq)
    nx, ny = board.cols + 1, board.rows + 1
    img = np.full((ny * sq + 2 * margin, nx * sq + 2 * margin), 255, np.uint8)
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                img[
                    margin + j * sq : margin + (j + 1) * sq, margin + i * sq : margin + (i + 1) * sq
                ] = 0
    h, w = img.shape
    page = (w * 25.4 / dpi, h * 25.4 / dpi)
    info = {
        "inner_corners": [board.cols, board.rows],
        "squares": [nx, ny],
        "dpi": dpi,
        "square_px": sq,
        "square_mm_requested": board.square_mm,
        "square_mm_at_100_percent": round(sq * 25.4 / dpi, 4),
        "image_px": [w, h],
        "print_size_mm": [round(page[0], 1), round(page[1], 1)],
        "fits": {name: page[0] <= pw and page[1] <= ph for name, (pw, ph) in PAGES_MM.items()},
        "self_check_corners_found": detect_corners(img, board) is not None,
    }
    return img, info


def write_board(path: Path, board: Board, dpi: int = 300) -> dict:
    """Save the board as PNG with its DPI recorded (so 100% printing gives the stated size)."""
    from PIL import Image

    img, info = render_board(board, dpi)
    path = Path(path)
    if path.exists():
        raise CalibrationError(f"{path} exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path, dpi=(dpi, dpi))
    return info | {"file": str(path), "sha256": _sha256(path)}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def calibrate_images(
    paths: Sequence[Path],
    board: Board,
    *,
    fix_k3: bool = True,
    label: str | None = None,
    thresholds: QualityThresholds | None = None,
) -> dict:
    """Full calibration report (the JSON document) from image files. Reads the files only."""
    if not paths:
        raise CalibrationError("no images given")
    found, rejected, size = [], [], None
    for p in paths:
        p = Path(p)
        image = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if image is None:
            rejected.append({"image": p.name, "reason": "unreadable"})
            continue
        h, w = image.shape[:2]
        if size is None:
            size = (w, h)
        if (w, h) != size:
            rejected.append({"image": p.name, "reason": f"size {w}x{h} != {size[0]}x{size[1]}"})
            continue
        corners = detect_corners(image, board)
        if corners is None:
            rejected.append({"image": p.name, "reason": "board_not_found"})
            continue
        found.append((p, corners))
    if size is None:
        raise CalibrationError("no readable image")
    points = [c for _, c in found]
    solution = calibrate_points(points, board, size, fix_k3=fix_k3)
    measures = calibration_measures(points, board, size, solution)
    quality = assess_quality(measures, thresholds)
    outliers = set(quality["outlier_views"])
    k = solution["camera_matrix"]
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "camera_label": label,
        "image_size": list(size),
        "camera_matrix": k.tolist(),
        "dist_coeffs": solution["dist_coeffs"].tolist(),
        "distortion_model": "k1,k2,p1,p2,k3" + (" (k3 fixed at 0)" if fix_k3 else ""),
        "rms_px": round(solution["rms_px"], 5),
        "intrinsics": {
            "fx": k[0, 0],
            "fy": k[1, 1],
            "cx": k[0, 2],
            "cy": k[1, 2],
            "std": dict(
                zip(("fx", "fy", "cx", "cy"), solution["std_intrinsics"][:4].tolist(), strict=True)
            ),
        },  # fmt: skip
        "derived": {
            "hfov_deg": round(measures["hfov_deg"], 3),
            "vfov_deg": round(measures["vfov_deg"], 3),
            "max_distortion_px": round(measures["max_distortion_px"], 3),
            "coverage": round(measures["coverage"], 4),
            "max_tilt_deg": round(measures["max_tilt_deg"], 2),
        },
        "board": asdict(board),
        "views_used": len(found),
        "views_rejected": rejected,
        "per_view": [
            {
                "image": p.name,
                "sha256": _sha256(p),
                "rms_px": round(float(measures["per_view_rms_px"][i]), 4),
                "recomputed_rms_px": round(float(e), 4),
                "tilt_deg": round(measures["tilt_deg"][i], 2),
                "board_distance_mm": round(measures["board_distance_mm"][i], 1),
                "outlier": i in outliers,
            }
            for i, ((p, _), e) in enumerate(
                zip(found, reprojection_errors(points, board, solution), strict=True)
            )
        ],
        "quality": quality,
        "holdout_validation": holdout_validation(points, board, size, solution, fix_k3=fix_k3),
        "opencv_version": cv2.__version__,
        "method": (
            "Inner chessboard corners by cv2.findChessboardCornersSB (fallback "
            "findChessboardCorners + cornerSubPix); cv2.calibrateCameraExtended; RMS and per-view "
            "errors in pixels; quality checks in 'quality'."
        ),
    }


def load_calibration(
    path: str | Path, image_size: tuple[int, int], *, allow_failed: bool = False
) -> tuple[CameraModel, dict]:
    """CameraModel and a short summary from a calibration JSON. Refuses a wrong schema,
    non-finite or implausible values, a different image size, or a 'fail' verdict."""
    path = Path(path)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise CalibrationError(f"cannot read calibration {path}: {e}") from e
    if doc.get("schema") != SCHEMA:
        raise CalibrationError(
            f"{path.name}: schema {doc.get('schema')!r} is not {SCHEMA!r}; "
            "create it with `camera_calibration calibrate`"
        )
    k = np.asarray(doc.get("camera_matrix"), np.float64)
    d = np.asarray(doc.get("dist_coeffs"), np.float64).ravel()
    if k.shape != (3, 3) or d.size not in (4, 5, 8, 12, 14):
        raise CalibrationError(f"{path.name}: malformed camera_matrix or dist_coeffs")
    if not (np.isfinite(k).all() and np.isfinite(d).all()):
        raise CalibrationError(f"{path.name}: non-finite intrinsics")
    if k[0, 0] <= 0 or k[1, 1] <= 0 or abs(k[2, 2] - 1) > 1e-9 or k[1, 0] or k[2, 0] or k[2, 1]:
        raise CalibrationError(f"{path.name}: implausible camera matrix")
    size = tuple(int(v) for v in doc.get("image_size", ()))
    want = tuple(int(v) for v in image_size)
    if size != want:
        raise CalibrationError(
            f"{path.name}: calibrated for {size[0] if size else '?'}x{size[1] if size else '?'} "
            f"but frames are {want[0]}x{want[1]}; intrinsics depend on the capture mode, "
            "so calibrate at the resolution used"
        )
    verdict = doc.get("quality", {}).get("verdict")
    if verdict == "fail" and not allow_failed:
        raise CalibrationError(
            f"{path.name}: calibration quality verdict is 'fail': "
            + "; ".join(doc["quality"].get("problems", []))
        )
    summary = {
        "file": path.name,
        "sha256": _sha256(path),
        "camera_label": doc.get("camera_label"),
        "created_utc": doc.get("created_utc"),
        "rms_px": doc.get("rms_px"),
        "verdict": verdict,
        "views_used": doc.get("views_used"),
    }
    return CameraModel.calibrated(k, d, *want), summary


# ----------------------------------------------------------------------------------------------
# Capture of still calibration images (live camera; consent required; never run so far)


def capture_stills(
    camera: int,
    width: int,
    height: int,
    board: Board,
    output_dir: Path,
    max_images: int = 30,
) -> int:  # pragma: no cover - needs a camera and a person
    """Preview with detected corners; SPACE saves the current frame if the full board is visible,
    Q or ESC quits. Only still images are written. Returns the number saved."""
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise OSError(f"cannot open camera {camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    try:
        while saved < max_images:
            ok, frame = cap.read()
            if not ok:
                continue
            if frame.shape[1] != width or frame.shape[0] != height:
                raise OSError(
                    f"camera delivers {frame.shape[1]}x{frame.shape[0]}, not {width}x{height}"
                )
            corners = detect_corners(frame, board)
            view = frame.copy()
            if corners is not None:
                cv2.drawChessboardCorners(view, board.pattern_size, corners.reshape(-1, 1, 2), True)
            cv2.putText(view, f"{saved}/{max_images}  SPACE=save  Q=quit", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)  # fmt: skip
            cv2.imshow("calibration (stills only)", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" ") and corners is not None:
                stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
                cv2.imwrite(str(output_dir / f"calib_{stamp}.png"), frame)
                saved += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Webcam chessboard calibration.")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("board", help="write a printable chessboard PNG (no camera)")
    b.add_argument("--cols", type=int, required=True, help="inner corners per row")
    b.add_argument("--rows", type=int, required=True, help="inner corners per column")
    b.add_argument("--square-mm", type=float, required=True)
    b.add_argument("--dpi", type=int, default=300)
    b.add_argument("--output", type=Path, required=True, help="PNG file (never overwritten)")
    for name in ("calibrate", "capture"):
        p = sub.add_parser(name)
        p.add_argument("--cols", type=int, required=True, help="inner corners per row")
        p.add_argument("--rows", type=int, required=True, help="inner corners per column")
        if name == "calibrate":
            p.add_argument("--square-mm", type=float, required=True)
            p.add_argument("--images", type=Path, required=True, help="folder of still images")
            p.add_argument("--output", type=Path, required=True, help="calibration JSON")
            p.add_argument("--label", help="camera name, e.g. 'lab-logitech-c920'")
            p.add_argument("--free-k3", action="store_true", help="estimate k3 too")
        else:
            p.add_argument("--camera", type=int, required=True)
            p.add_argument("--width", type=int, required=True)
            p.add_argument("--height", type=int, required=True)
            p.add_argument("--output-dir", type=Path, required=True)
            p.add_argument("--max-images", type=int, default=30)
            p.add_argument(
                "--consent-confirmed",
                action="store_true",
                help="confirms that everyone visible has consented (see WEBCAM_CALIBRATION.md)",
            )
    args = parser.parse_args(argv)

    if args.command == "board":
        try:
            info = write_board(args.output, Board(args.cols, args.rows, args.square_mm), args.dpi)
        except (CalibrationError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(json.dumps(info, indent=2))
        return 0

    if args.command == "capture":
        if not args.consent_confirmed:
            print("refused: capture needs --consent-confirmed (see WEBCAM_CALIBRATION.md)",
                  file=sys.stderr)  # fmt: skip
            return 3
        board = Board(args.cols, args.rows, 1.0)
        n = capture_stills(args.camera, args.width, args.height, board, args.output_dir,
                           args.max_images)  # fmt: skip
        print(f"saved {n} still images to {args.output_dir}")
        return 0

    try:
        board = Board(args.cols, args.rows, args.square_mm)
        if not args.images.is_dir():
            raise CalibrationError(f"{args.images} is not a folder")
        report = calibrate_images(
            list_images(args.images), board, fix_k3=not args.free_k3, label=args.label
        )
    except (CalibrationError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    q = report["quality"]
    print(json.dumps({"verdict": q["verdict"], "rms_px": report["rms_px"],
                      "views_used": report["views_used"],
                      "views_rejected": len(report["views_rejected"]),
                      "hfov_deg": report["derived"]["hfov_deg"], "problems": q["problems"]},
                     indent=2))  # fmt: skip
    return 1 if q["verdict"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
