"""Strictly causal gaze features for Multi-TPC (RESEARCH_TASK_DEFINITION.md, Task A2).

Every value in row t is computed from samples at or before t. Nothing is interpolated or
forward-filled: a missing sample stays NaN and is left out of the rolling statistics.

Input is a recording as released (`load_gaze`). Do NOT pass the output of `preprocess_gaze_matlab`
or `batch_gaze`: both use future samples, so features built from it would not be causal.
`clean_gaze` is not used here for the same reason (it also masks the sample BEFORE a jump).

The released `_gapfilled` files were already cleaned and spline-filled by the dataset authors,
which may have used future samples. Nothing in this module can detect or undo that.

Which column is pitch and which is yaw is UNRESOLVED (issue I-4, MULTITPC_VERIFICATION_PROTOCOL.md
section 4). The order is therefore a required setting without a default. With "unresolved", only
features that do not change when the columns are swapped are returned.

Fixations and gaze shifts (approximate I-VT, RESEARCH_TASK_DEFINITION.md Task A2) use only the
combined speed, so they never depend on the column order. Each speed value spans one frame interval
(1/fps s) between two consecutive valid samples:
- slow: speed < ivt_threshold_deg_s; fast: speed >= ivt_threshold_deg_s (the boundary is fast).
  A missing speed (first row, missing or rejected sample, or its successor) is neither.
- A fixation is CONFIRMED at row t once the slow intervals since the last non-slow one span at least
  min_fixation_s (6 intervals = 100 ms at 60 Hz). Earlier rows of that run are never relabelled,
  because that would need the future; `in_fixation` is therefore true only from confirmation on.
- A shift onset is a fast interval whose preceding interval is not fast (slow or missing).
  Samples above max_velocity_deg_s are rejected as missing first, so they are never shifts.
Every event value depends on a bounded number of past samples, never on later ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

import numpy as np
import pandas as pd

from mba_ml.features.eye.gaze import (
    FRAME_RATE_HZ,
    MAX_VELOCITY_DEG_S,
    gaze_validity_mask,
    validate_gaze,
)

ColumnOrder = Literal["pitch_yaw", "yaw_pitch", "unresolved"]

_CHUNK_ROWS = 8192  # limits memory use; does not affect the results

# RESEARCH_TASK_DEFINITION.md Task A2: I-VT threshold (initially 30 deg/s), minimum fixation 100 ms.
IVT_THRESHOLD_DEG_S = 30.0
MIN_FIXATION_S = 0.1


@dataclass(frozen=True)
class CausalGazeConfig:
    """Settings for `causal_gaze_features`.

    column_order: meaning of the two input columns; required, see the module docstring.
    windows_s: lengths of the trailing windows in seconds. Each includes the current sample.
    min_valid_samples: a rolling statistic with fewer values in its window is NaN.
    max_velocity_deg_s: a sample reached faster than this is treated as missing.
    ivt_threshold_deg_s: I-VT speed threshold; below is slow, at or above is a shift.
    min_fixation_s: minimum fixation duration, rounded to whole frame intervals.
    """

    column_order: ColumnOrder
    windows_s: tuple[float, ...] = (0.5, 1.0, 4.0)
    fps: int = FRAME_RATE_HZ
    min_valid_samples: int = 2
    max_velocity_deg_s: float = MAX_VELOCITY_DEG_S
    ivt_threshold_deg_s: float = IVT_THRESHOLD_DEG_S
    min_fixation_s: float = MIN_FIXATION_S

    def __post_init__(self) -> None:
        if self.column_order not in get_args(ColumnOrder):
            raise ValueError(f"column_order must be one of {get_args(ColumnOrder)}.")
        if self.fps <= 0 or not self.max_velocity_deg_s > 0:
            raise ValueError("fps and max_velocity_deg_s must be positive.")
        if self.min_valid_samples < 2:
            raise ValueError("min_valid_samples must be at least 2 (needed for a deviation).")
        if not self.windows_s or not np.isfinite(self.windows_s).all():
            raise ValueError("windows_s must contain at least one finite length.")
        frames = self.window_frames
        if min(frames) < self.min_valid_samples:
            raise ValueError("Every window must hold at least min_valid_samples frames.")
        if len(set(frames)) != len(frames):
            raise ValueError("windows_s must differ by at least one frame.")
        if not 0 < self.ivt_threshold_deg_s < self.max_velocity_deg_s:
            raise ValueError("ivt_threshold_deg_s must be positive and below max_velocity_deg_s.")
        if not np.isfinite(self.min_fixation_s) or self.min_fixation_frames < 1:
            raise ValueError("min_fixation_s must span at least one frame interval.")

    @property
    def min_fixation_frames(self) -> int:
        """Minimum fixation length in frame intervals (6 for 100 ms at 60 Hz)."""
        return round(self.min_fixation_s * self.fps)

    @property
    def window_frames(self) -> tuple[int, ...]:
        return tuple(round(w * self.fps) for w in self.windows_s)


def causal_validity_mask(
    data: np.ndarray,
    fps: int = FRAME_RATE_HZ,
    max_velocity_deg_s: float = MAX_VELOCITY_DEG_S,
) -> np.ndarray:
    """True where both angles are available and the sample was not reached impossibly fast.

    Only the later sample of a jump is rejected, because the jump is unknown at the earlier one.
    For a one-frame spike, the spike and the first sample after it are both rejected.
    """
    if fps <= 0 or not max_velocity_deg_s > 0:
        raise ValueError("fps and max_velocity_deg_s must be positive.")

    gaze = validate_gaze(data)
    valid = gaze_validity_mask(gaze)
    gaze[~valid] = np.nan
    speeds = np.linalg.norm(np.diff(gaze, axis=0), axis=1) * fps  # NaN next to a missing sample
    valid[1:] &= ~(speeds > max_velocity_deg_s)
    return valid


def backward_velocity(values: np.ndarray, fps: int = FRAME_RATE_HZ) -> np.ndarray:
    """(current - previous) * fps; NaN in the first row and when either sample is missing."""
    values = np.asarray(values, dtype=np.float64)
    velocity = np.full(values.shape, np.nan)
    velocity[1:] = np.diff(values, axis=0) * fps
    return velocity


def trailing_stats(
    values: np.ndarray, window: int, min_valid_samples: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, sample standard deviation and valid count over rows [t - window + 1, t].

    NaN values are left out. Rows before the recording count as missing. Each window is computed
    on its own, so samples outside it cannot affect the result, not even through rounding.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("values must be one-dimensional.")
    if min_valid_samples < 2 or window < min_valid_samples:
        raise ValueError("Need window >= min_valid_samples >= 2.")

    n = len(values)
    mean, std = np.full(n, np.nan), np.full(n, np.nan)
    count = np.zeros(n, dtype=np.int64)
    if n == 0:
        return mean, std, count

    padded = np.concatenate((np.full(window - 1, np.nan), values))
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)
    for start in range(0, n, _CHUNK_ROWS):
        rows = slice(start, start + _CHUNK_ROWS)
        block = windows[rows]
        present = np.isfinite(block)
        k = present.sum(axis=1)
        enough = k >= min_valid_samples

        block, present, kept = block[enough], present[enough], k[enough]
        m = np.where(present, block, 0.0).sum(axis=1) / kept
        squares = np.where(present, block - m[:, None], 0.0) ** 2
        count[rows] = k
        mean[rows][enough] = m
        std[rows][enough] = np.sqrt(squares.sum(axis=1) / (kept - 1))
    return mean, std, count


def ivt_events(speed: np.ndarray, threshold_deg_s: float, min_fixation_frames: int) -> dict:
    """Causal I-VT events from a combined-speed series (deg/s, NaN where missing).

    Returns boolean arrays, one value per row:
        in_fixation      the current run of slow intervals spans >= min_fixation_frames
        fixation_onset   the row at which a fixation is confirmed (once per fixation)
        shift_onset      a fast interval that follows a non-fast (slow or missing) interval
    """
    speed = np.asarray(speed, dtype=np.float64)
    if speed.ndim != 1:
        raise ValueError("speed must be one-dimensional.")
    if not threshold_deg_s > 0 or min_fixation_frames < 1:
        raise ValueError("Need threshold_deg_s > 0 and min_fixation_frames >= 1.")

    slow = speed < threshold_deg_s  # NaN compares False
    fast = speed >= threshold_deg_s
    # Length of the run of slow intervals ending at each row (0 where the row is not slow).
    total = np.cumsum(slow)
    run = total - np.maximum.accumulate(np.where(slow, 0, total))
    previous_fast = np.concatenate(([False], fast[:-1]))
    return {
        "in_fixation": run >= min_fixation_frames,
        "fixation_onset": run == min_fixation_frames,
        "shift_onset": fast & ~previous_fast,
    }


def trailing_count(flags: np.ndarray, window: int) -> np.ndarray:
    """Number of True values in rows [t - window + 1, t]; rows before the recording count as 0."""
    flags = np.asarray(flags, dtype=bool)
    if flags.ndim != 1 or window < 1:
        raise ValueError("Need one-dimensional flags and window >= 1.")
    total = np.concatenate(([0], np.cumsum(flags, dtype=np.int64)))
    end = np.arange(1, len(flags) + 1)
    return total[end] - total[np.maximum(end - window, 0)]


def causal_gaze_features(data: np.ndarray, config: CausalGazeConfig) -> pd.DataFrame:
    """Causal features, one row per input frame. The input is not modified.

    Always returned (they do not depend on the column order):
        valid                     sample present and not rejected
        speed                     combined angular speed, deg/s
        speed_{mean,std}_<w>s     over the trailing window
        dispersion_<w>s           sqrt(var(column 1) + var(column 2)), deg
        valid_fraction_<w>s       valid samples / window length; low at the start of a recording
        in_fixation               I-VT fixation confirmed and ongoing at this row
        fixation_onset            row at which a fixation is confirmed
        shift_onset               first fast interval of a gaze shift
        fixation_count_<w>s       fixations confirmed within the trailing window
        shift_count_<w>s          shift onsets within the trailing window

    Only when the column order is given:
        pitch, yaw                                deg
        pitch_velocity, yaw_velocity              backward difference, deg/s
        <each of these four>_{mean,std}_<w>s      over the trailing window

    In a missing row the sample values and velocities are NaN. Rolling statistics may still have a
    value there, taken from the earlier valid samples; use `valid` and `valid_fraction_<w>s`.
    """
    gaze = validate_gaze(data)
    valid = causal_validity_mask(gaze, config.fps, config.max_velocity_deg_s)
    gaze[~valid] = np.nan
    velocity = backward_velocity(gaze, config.fps)

    signals = {"speed": np.linalg.norm(velocity, axis=1)}
    if config.column_order != "unresolved":
        first, second = config.column_order.split("_")
        axes = {first: 0, second: 1}
        signals |= {axis: gaze[:, axes[axis]] for axis in ("pitch", "yaw")}
        signals |= {f"{axis}_velocity": velocity[:, axes[axis]] for axis in ("pitch", "yaw")}

    events = ivt_events(signals["speed"], config.ivt_threshold_deg_s, config.min_fixation_frames)
    features: dict[str, np.ndarray] = {"valid": valid, **signals, **events}
    for seconds, window in zip(config.windows_s, config.window_frames, strict=True):
        suffix = f"{seconds:g}s"
        _, std_1, count = trailing_stats(gaze[:, 0], window, config.min_valid_samples)
        _, std_2, _ = trailing_stats(gaze[:, 1], window, config.min_valid_samples)
        features[f"valid_fraction_{suffix}"] = count / window
        features[f"dispersion_{suffix}"] = np.hypot(std_1, std_2)
        features[f"fixation_count_{suffix}"] = trailing_count(events["fixation_onset"], window)
        features[f"shift_count_{suffix}"] = trailing_count(events["shift_onset"], window)
        for name, values in signals.items():
            mean, std, _ = trailing_stats(values, window, config.min_valid_samples)
            features[f"{name}_mean_{suffix}"] = mean
            features[f"{name}_std_{suffix}"] = std
    return pd.DataFrame(features)
