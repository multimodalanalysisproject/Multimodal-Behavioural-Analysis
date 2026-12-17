
"""Multi-TPC gaze loading, validation, masking and axis-invariant features."""

from __future__ import annotations

from pathlib import Path

import numpy as np

FRAME_RATE_HZ = 60
MAX_VELOCITY_DEG_S = 1000.0


def load_gaze(path: str | Path) -> np.ndarray:
    """Load a two-column Multi-TPC gaze file without modifying its source."""
    data = np.loadtxt(path, dtype=np.float64, ndmin=2)

    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError("Gaze data must contain exactly two columns.")

    return data


def validate_gaze(data: np.ndarray) -> np.ndarray:
    """Validate gaze array shape and return a copy."""
    gaze = np.asarray(data, dtype=np.float64)

    if gaze.ndim != 2 or gaze.shape[1] != 2:
        raise ValueError("Gaze data must have shape (frames, 2).")

    return gaze.copy()


def gaze_validity_mask(data: np.ndarray) -> np.ndarray:
    """Return True for rows where both gaze angles are available."""
    gaze = validate_gaze(data)
    return np.isfinite(gaze).all(axis=1)


def clean_gaze(
    data: np.ndarray,
    fps: int = FRAME_RATE_HZ,
    max_velocity_deg_s: float = MAX_VELOCITY_DEG_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Mask missing samples and both endpoints of impossible velocity jumps.

    Does not interpolate or modify the original input.
    """
    if fps <= 0 or max_velocity_deg_s <= 0:
        raise ValueError("fps and max_velocity_deg_s must be positive.")

    gaze = validate_gaze(data)
    valid = gaze_validity_mask(gaze)

    invalid = ~valid

    if len(gaze) > 1:
        differences = np.diff(gaze, axis=0)
        consecutive = valid[:-1] & valid[1:]
        speeds = np.linalg.norm(differences, axis=1) * fps

        bad_transitions = consecutive & (speeds > max_velocity_deg_s)

        invalid[:-1] |= bad_transitions
        invalid[1:] |= bad_transitions

    cleaned = gaze.copy()
    cleaned[invalid] = np.nan

    return cleaned, ~invalid


def axis_invariant_features(
    data: np.ndarray,
    fps: int = FRAME_RATE_HZ,
) -> dict[str, float]:
    """Calculate features that do not depend on column order."""
    if fps <= 0:
        raise ValueError("fps must be positive.")

    gaze = validate_gaze(data)
    valid = gaze_validity_mask(gaze)

    if not np.any(valid):
        return {
            "valid_fraction": 0.0,
            "mean_speed_deg_s": float("nan"),
            "total_dispersion_deg": float("nan"),
            "distance_from_median_deg": float("nan"),
        }

    points = gaze[valid]
    median = np.median(points, axis=0)

    distances = np.linalg.norm(points - median, axis=1)

    speed_mask = valid[1:] & valid[:-1]

    if np.any(speed_mask):
        differences = np.diff(gaze, axis=0)
        speeds = np.linalg.norm(differences[speed_mask], axis=1) * fps
        mean_speed = float(np.mean(speeds))
    else:
        mean_speed = float("nan")

    return {
        "valid_fraction": float(np.mean(valid)),
        "mean_speed_deg_s": mean_speed,
        "total_dispersion_deg": float(np.percentile(distances, 95)),
        "distance_from_median_deg": float(np.mean(distances)),
    }
