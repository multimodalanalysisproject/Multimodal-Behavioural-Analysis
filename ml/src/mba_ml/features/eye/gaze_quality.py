"""The Multi-TPC gaze-quality rules for Task C: the single definition used everywhere.

`gaze_diagnostics` (screening) and model-side point selection both call these functions, so the
two cannot drift apart. Rules approved 2026-12-18 (GAZE_QUALITY_REPORT.md section 8, D1-D4).
They are to be frozen before any training; the 1000 deg/s velocity limit is not part of this
module and is unchanged (`gaze.MAX_VELOCITY_DEG_S`).

A sample is UNUSABLE if it is missing or was reached faster than the velocity limit
(`causal_gaze.causal_validity_mask`).

1. Context rule: a prediction point is DEGRADED if more than 5% of the samples in its preceding
   4 s context (the 240 frames ending at t0) are unusable. Exactly 5% passes. It applies to every
   point of every recording, whatever the recording's category.
2. Recording category, from the share of its prediction points that rule 1 degrades (not from the
   share of unusable samples): suitable <= 10%, questionable > 10% and <= 50%, unsuitable > 50%.
   Primary comparison: suitable and questionable recordings, rule 1 applied to both. Unsuitable
   recordings are kept for sensitivity analysis only. The category never changes rule 1.

All comparisons use exact fractions, so a boundary value is never decided by rounding.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Literal

import numpy as np

from mba_ml.features.eye.gaze import FRAME_RATE_HZ

Category = Literal["suitable", "questionable", "unsuitable"]

CONTEXT_S = 4.0
CONTEXT_FRAMES = round(CONTEXT_S * FRAME_RATE_HZ)  # 240
VALID_FRACTION_COLUMN = "valid_fraction_4s"  # the matching column of causal_gaze_features

MAX_CONTEXT_UNUSABLE = Fraction(5, 100)
SUITABLE_MAX_DEGRADED = Fraction(10, 100)
QUESTIONABLE_MAX_DEGRADED = Fraction(50, 100)
PRIMARY_CATEGORIES: tuple[Category, ...] = ("suitable", "questionable")


def context_degraded(unusable_frames, context_frames: int = CONTEXT_FRAMES) -> np.ndarray:
    """Rule 1 on counts: True where more than 5% of the context frames are unusable."""
    unusable = np.asarray(unusable_frames)
    limit = MAX_CONTEXT_UNUSABLE
    return unusable * limit.denominator > limit.numerator * context_frames


def usable_points(valid_fraction, context_frames: int = CONTEXT_FRAMES) -> np.ndarray:
    """Rule 1 for model-side selection, from `causal_gaze_features(...)["valid_fraction_4s"]`.

    The fraction is turned back into a frame count, so the decision is exactly that of
    `context_degraded`.
    """
    valid = np.rint(np.asarray(valid_fraction, dtype=float) * context_frames)
    return ~context_degraded(context_frames - valid, context_frames)


def recording_category(degraded_points: int, prediction_points: int) -> Category:
    """Rule 2. A recording without prediction points has nothing usable: unsuitable."""
    if prediction_points <= 0:
        return "unsuitable"
    share = Fraction(degraded_points, prediction_points)
    if share <= SUITABLE_MAX_DEGRADED:
        return "suitable"
    return "questionable" if share <= QUESTIONABLE_MAX_DEGRADED else "unsuitable"


def in_primary_comparison(category: Category) -> bool:
    """Whether a recording's points enter the primary comparison (after rule 1)."""
    return category in PRIMARY_CATEGORIES


def rules_summary() -> dict:
    """The rules as plain values, for reports."""
    return {
        "context_s": CONTEXT_S,
        "max_context_unusable": float(MAX_CONTEXT_UNUSABLE),
        "exactly_at_limit_passes": True,
        "category_basis": "share of prediction points degraded by the context rule",
        "suitable_max_degraded": float(SUITABLE_MAX_DEGRADED),
        "questionable_max_degraded": float(QUESTIONABLE_MAX_DEGRADED),
        "primary_comparison": list(PRIMARY_CATEGORIES),
        "status": "approved 2026-12-18 (D1-D4); freeze before training",
    }
