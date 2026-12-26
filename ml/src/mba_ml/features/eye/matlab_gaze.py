"""MATLAB-inspired Multi-TPC gaze preprocessing."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from mba_ml.features.eye.gaze import validate_gaze

DEFAULT_WINDOW_RADIUS = 1000
DEFAULT_Z_THRESHOLD = 10.0


def _rolling_mean_std(
    values: np.ndarray,
    window_radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate local mean and sample standard deviation."""
    n = len(values)
    finite = np.isfinite(values)

    if not np.any(finite):
        return np.full(n, np.nan), np.full(n, np.nan)

    center = float(np.mean(values[finite]))
    shifted = np.where(finite, values - center, 0.0)

    counts = np.concatenate(([0], np.cumsum(finite.astype(np.int64))))
    sums = np.concatenate(([0.0], np.cumsum(shifted)))
    squares = np.concatenate(([0.0], np.cumsum(shifted**2)))

    indices = np.arange(n)
    starts = np.maximum(0, indices - window_radius)
    ends = np.minimum(n, indices + window_radius + 1)

    count = counts[ends] - counts[starts]
    total = sums[ends] - sums[starts]
    total_squares = squares[ends] - squares[starts]

    mean = np.full(n, np.nan)
    std = np.full(n, np.nan)

    enough = count >= 2
    mean[enough] = center + total[enough] / count[enough]

    numerator = total_squares[enough] - total[enough] ** 2 / count[enough]
    variance = np.maximum(numerator / (count[enough] - 1), 0.0)
    std[enough] = np.sqrt(variance)

    return mean, std


def detect_zscore_outliers(
    data: np.ndarray,
    window_radius: int = DEFAULT_WINDOW_RADIUS,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
) -> np.ndarray:
    """Detect outliers using combined local squared Z-scores."""
    gaze = validate_gaze(data)

    if window_radius < 1:
        raise ValueError("window_radius must be positive.")

    if z_threshold <= 0:
        raise ValueError("z_threshold must be positive.")

    x, y = gaze[:, 0], gaze[:, 1]

    mean_x, std_x = _rolling_mean_std(x, window_radius)
    mean_y, std_y = _rolling_mean_std(y, window_radius)

    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(std_x)
        & np.isfinite(std_y)
        & (std_x > 0)
        & (std_y > 0)
    )

    scores = np.full(len(gaze), np.nan)

    zx = (x[valid] - mean_x[valid]) / std_x[valid]
    zy = (y[valid] - mean_y[valid]) / std_y[valid]

    scores[valid] = zx**2 + zy**2

    return np.isfinite(scores) & (scores > z_threshold)


def apply_consecutive_gap_rules(data: np.ndarray) -> np.ndarray:
    """Apply the two consecutive-gap rules."""
    gaze = validate_gaze(data)

    x = gaze[:, 0].copy()
    y = gaze[:, 1].copy()
    n = len(x)

    for i in range(1, n - 1):
        if np.isnan(x[i + 1]) and np.isnan(x[i - 1]):
            x[i] = np.nan
            y[i] = np.nan

    for i in range(1, n - 2):
        if np.isnan(x[i - 1]) and np.isnan(x[i + 2]):
            x[i] = np.nan
            x[i + 1] = np.nan
            y[i] = np.nan
            y[i + 1] = np.nan

    return np.column_stack((x, y))


def interpolate_gaze_pchip(data: np.ndarray) -> np.ndarray:
    """Interpolate missing X and Y values independently using PCHIP."""
    gaze = validate_gaze(data)
    result = gaze.copy()
    positions = np.arange(len(gaze))

    for column in range(2):
        values = result[:, column]
        valid = np.isfinite(values)

        if valid.sum() < 2:
            continue

        interpolator = PchipInterpolator(
            positions[valid],
            values[valid],
            extrapolate=True,
        )

        missing = ~valid
        result[missing, column] = interpolator(positions[missing])

    return result


def preprocess_gaze_matlab(
    data: np.ndarray,
    window_radius: int = DEFAULT_WINDOW_RADIUS,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    interpolate: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run MATLAB-inspired gaze preprocessing.

    Returns:
        processed: Processed gaze data.
        missing_mask: Rows marked missing before interpolation.
    """
    gaze = validate_gaze(data)
    working = gaze.copy()

    # Preserve zero values because zero is a valid pitch/yaw angle.

    # Detect and mark Z-score outliers.
    outliers = detect_zscore_outliers(
        working,
        window_radius=window_radius,
        z_threshold=z_threshold,
    )
    working[outliers] = np.nan

    # Apply consecutive-gap rules.
    working = apply_consecutive_gap_rules(working)

    # Preserve missing-data information before interpolation.
    missing_mask = ~np.isfinite(working).all(axis=1)

    if interpolate:
        working = interpolate_gaze_pchip(working)

    return working, missing_mask
