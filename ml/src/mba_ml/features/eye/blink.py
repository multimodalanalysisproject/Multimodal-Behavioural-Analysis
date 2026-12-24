"""Eye aspect ratio (EAR) and causal blink detection from MediaPipe face-mesh landmarks.

EAR (Soukupova & Cech, 2016) for one eye with contour points p1..p6 (p1, p4 the corners; p2, p3
on the upper lid; p6, p5 below them on the lower lid):

    EAR = (|p2 - p6| + |p3 - p5|) / (2 |p1 - p4|)

It is scale-invariant, near 0.25-0.35 for an open eye and near 0 for a closed one. The face-mesh
indices below are the commonly used six-point eye contours of the 468-point mesh.

Blinks are detected strictly causally, one frame at a time:
- closed: EAR < ear_threshold (the mean of both eyes; a missing EAR is neither open nor closed and
  ends any run);
- a blink is CONFIRMED at the first open frame after a closed run lasting min_blink_s to
  max_blink_s; it cannot be known earlier without the future;
- a longer closed run is reported as `long_closure`, not a blink. The flag is True on every
  frame of the run past max_blink_s, so ONE continuous closure is one event: `event_onsets` and
  `count_long_closures` count events (the frames where the flag turns True), never flagged frames.
  The quality report (`webcam_gaze`) and the session scorer (`blink_validation`) both count this
  way.

The fixed threshold is an assumption that varies between people and camera angles; it is a
setting, and should be checked on the first real recordings (WEBCAM_GAZE_PIPELINE.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# (p1, p2, p3, p4, p5, p6) in face-mesh indices; "right"/"left" are the subject's.
RIGHT_EYE_EAR = (33, 160, 158, 133, 153, 144)
LEFT_EYE_EAR = (362, 385, 387, 263, 373, 380)

EAR_THRESHOLD = 0.2
MIN_BLINK_S = 0.05
MAX_BLINK_S = 0.5


@dataclass(frozen=True)
class BlinkConfig:
    fps: float
    ear_threshold: float = EAR_THRESHOLD
    min_blink_s: float = MIN_BLINK_S
    max_blink_s: float = MAX_BLINK_S

    def __post_init__(self) -> None:
        if self.fps <= 0 or not 0 < self.ear_threshold < 1:
            raise ValueError("fps must be positive and ear_threshold in (0, 1)")
        if not 0 < self.min_blink_s <= self.max_blink_s:
            raise ValueError("need 0 < min_blink_s <= max_blink_s")

    @property
    def min_frames(self) -> int:
        return max(1, round(self.min_blink_s * self.fps))

    @property
    def max_frames(self) -> int:
        return max(self.min_frames, round(self.max_blink_s * self.fps))


def eye_aspect_ratio(landmarks: np.ndarray, indices: tuple[int, ...]) -> float:
    """EAR of one eye from (N, >=2) landmarks in pixels; NaN if undefined."""
    p = np.asarray(landmarks, np.float64)[list(indices), :2]
    if not np.isfinite(p).all():
        return float("nan")
    width = np.linalg.norm(p[0] - p[3])
    if width <= 0:
        return float("nan")
    return float((np.linalg.norm(p[1] - p[5]) + np.linalg.norm(p[2] - p[4])) / (2 * width))


def both_eyes_ear(landmarks: np.ndarray) -> tuple[float, float]:
    """(right EAR, left EAR), the subject's eyes."""
    return eye_aspect_ratio(landmarks, RIGHT_EYE_EAR), eye_aspect_ratio(landmarks, LEFT_EYE_EAR)


class CausalBlinkDetector:
    """Feed one EAR value per frame; each call returns that frame's blink state."""

    def __init__(self, config: BlinkConfig) -> None:
        self.config = config
        self._closed_run = 0

    def update(self, ear: float) -> dict:
        cfg = self.config
        out = {"eyes_closed": False, "blink": False, "long_closure": False, "blink_frames": 0}
        if not np.isfinite(ear):
            self._closed_run = 0  # unknown frame: the run cannot be measured across it
            return out
        if ear < cfg.ear_threshold:
            self._closed_run += 1
            out["eyes_closed"] = True
            out["long_closure"] = self._closed_run > cfg.max_frames
            return out
        run, self._closed_run = self._closed_run, 0
        if cfg.min_frames <= run <= cfg.max_frames:
            out["blink"], out["blink_frames"] = True, run
        return out


def event_onsets(flags) -> np.ndarray:
    """Positions where a per-frame boolean flag turns True: one index per continuous event.

    For `long_closure` this is one index per closure longer than max_blink_s, however many frames
    it lasts. A missing EAR ends a closed run in the detector, so a closure interrupted by a
    missing frame is two events if both parts exceed max_blink_s (and none if neither does).
    Missing flag values count as False."""
    f = pd.Series(flags, dtype=object).fillna(False).astype(bool).to_numpy()
    if f.size == 0:
        return np.zeros(0, dtype=np.int64)
    return np.flatnonzero(f & ~np.concatenate([[False], f[:-1]]))


def count_long_closures(features: pd.DataFrame | None) -> int:
    """Number of distinct long-closure events in a `blink_features` table (0 if none)."""
    if features is None or not len(features) or "long_closure" not in features:
        return 0
    return int(len(event_onsets(features["long_closure"])))


def long_closure_frames(features: pd.DataFrame | None) -> int:
    """Number of frames (grid slots) flagged `long_closure`; NOT a count of closures."""
    if features is None or not len(features) or "long_closure" not in features:
        return 0
    return int(features["long_closure"].fillna(False).astype(bool).sum())


def blink_features(
    ear: np.ndarray, config: BlinkConfig, windows_s=(1.0, 4.0, 60.0)
) -> pd.DataFrame:
    """Per-frame blink state for a uniformly sampled EAR series, plus trailing blink counts."""
    detector = CausalBlinkDetector(config)
    rows = [detector.update(float(e)) for e in np.asarray(ear, np.float64)]
    table = pd.DataFrame(rows, columns=["eyes_closed", "blink", "long_closure", "blink_frames"])
    blinks = table["blink"].to_numpy(int)
    for w in windows_s:
        n = max(1, round(w * config.fps))
        table[f"blink_count_{w:g}s"] = pd.Series(blinks).rolling(n, min_periods=1).sum().to_numpy()
    return table
