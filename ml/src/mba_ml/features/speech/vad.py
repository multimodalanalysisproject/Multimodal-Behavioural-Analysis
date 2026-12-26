"""Offline energy-based voice activity detection (SPCH-3).

Frames are speech when their level rises clearly above the recording's own noise floor:

1. High-pass at 80 Hz (4th order), so that DC, rumble and mains hum do not count as energy.
2. RMS level of 25 ms frames every 10 ms.
3. Noise floor = 10th percentile of the frame levels, ignoring digital silence.
4. Threshold = the highest of: noise floor + margin, peak - maximum range, absolute floor.
   A run starts at the threshold and continues down to `hysteresis_db` below it.
5. Merge gaps shorter than 200 ms (DATASET_ANALYSIS.md §5.1), drop runs shorter than 100 ms,
   then pad both ends, because quiet consonants fall below any energy threshold.

THIS DETECTOR IS NOT CAUSAL. The threshold uses the whole recording, so it is only valid for
RAVDESS clips and for analysing finished app recordings. It must never feed a Multi-TPC model input
or the pause baseline: those need the separate causal track 5b (PREPROCESSING_STRATEGY.md §3),
which is Phase 6 work.

It detects level changes, not speech as such: a door slam longer than 100 ms or music counts as
speech, and a sound with a constant level does not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfilt

from mba_ml.features.speech.audio_io import SILENCE_DBFS

PEAK_MEDIAN_FRAMES = 7  # a click spans 3 frames, so it cannot set the peak level


@dataclass(frozen=True)
class VadConfig:
    frame_ms: float = 25.0
    hop_ms: float = 10.0
    highpass_hz: float = 80.0
    noise_percentile: float = 10.0
    margin_db: float = 8.0
    hysteresis_db: float = 3.0
    max_range_db: float = 40.0
    absolute_floor_dbfs: float = -65.0
    min_gap_ms: float = 200.0
    min_speech_ms: float = 100.0
    pad_ms: float = 50.0

    def __post_init__(self):
        if not 0 < self.hop_ms <= self.frame_ms:
            raise ValueError("need 0 < hop_ms <= frame_ms")
        if not 0 <= self.noise_percentile <= 100:
            raise ValueError("noise_percentile must be in [0, 100]")
        if not 0 <= self.hysteresis_db < self.margin_db:
            raise ValueError("need 0 <= hysteresis_db < margin_db")
        if self.highpass_hz <= 0 or self.max_range_db <= 0:
            raise ValueError("highpass_hz and max_range_db must be positive")
        if min(self.min_gap_ms, self.min_speech_ms, self.pad_ms) < 0:
            raise ValueError("min_gap_ms, min_speech_ms and pad_ms must not be negative")


@dataclass(frozen=True)
class SpeechSegment:
    start: int  # first sample
    end: int  # one past the last sample
    sample_rate: int

    @property
    def start_s(self) -> float:
        return self.start / self.sample_rate

    @property
    def end_s(self) -> float:
        return self.end / self.sample_rate

    @property
    def duration_s(self) -> float:
        return (self.end - self.start) / self.sample_rate


@dataclass(frozen=True, eq=False)
class VadResult:
    segments: tuple[SpeechSegment, ...]  # ordered and never overlapping
    sample_mask: np.ndarray  # bool per sample: True inside a segment
    frame_dbfs: np.ndarray  # level per frame, after the high-pass filter
    noise_floor_dbfs: float
    threshold_dbfs: float

    @property
    def speech_ratio(self) -> float:
        return float(self.sample_mask.mean())


def _frame_levels(x: np.ndarray, win: int, hop: int) -> np.ndarray:
    """RMS level in dBFS of each frame. The last frame may be shorter; none is zero-padded."""
    starts = np.arange(1 + -(-max(0, len(x) - win) // hop)) * hop
    ends = np.minimum(starts + win, len(x))
    total = np.concatenate([[0.0], np.cumsum(x**2)])
    power = (total[ends] - total[starts]) / (ends - starts)
    return 10 * np.log10(np.maximum(power, 10 ** (SILENCE_DBFS / 10)))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of every run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(np.int8)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist(), strict=True))


def _merge(spans: list[tuple[int, int]], min_gap: int) -> list[tuple[int, int]]:
    """Join neighbouring spans that overlap, touch, or are less than `min_gap` apart."""
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start - merged[-1][1] < max(min_gap, 1):
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def detect_speech(
    samples: np.ndarray, sample_rate: int, config: VadConfig | None = None
) -> VadResult:
    """Find the speech segments of finite mono audio. No speech gives an empty result, no error."""
    config = config or VadConfig()
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("detect_speech expects non-empty mono audio")
    if not np.isfinite(x).all():
        raise ValueError("detect_speech expects finite samples")
    if sample_rate <= 2 * config.highpass_hz:
        raise ValueError(f"sample rate {sample_rate} Hz is too low")

    n = len(x)
    win = max(1, round(config.frame_ms * sample_rate / 1000))
    hop = max(1, round(config.hop_ms * sample_rate / 1000))
    sos = butter(4, config.highpass_hz, "highpass", fs=sample_rate, output="sos")
    levels = _frame_levels(sosfilt(sos, x - x.mean()), win, hop)

    audible = levels[levels > SILENCE_DBFS + 1]
    floor = float(np.percentile(audible, config.noise_percentile)) if len(audible) else SILENCE_DBFS
    peak = float(median_filter(levels, PEAK_MEDIAN_FRAMES, mode="nearest").max())
    threshold = max(
        floor + config.margin_db, peak - config.max_range_db, config.absolute_floor_dbfs
    )

    loud = levels >= threshold
    runs = [(a, b) for a, b in _runs(levels >= threshold - config.hysteresis_db) if loud[a:b].any()]

    # Frame k stands for the `hop` samples around its centre; the outer frames reach the ends.
    offset = (win - hop) // 2
    spans = [
        (0 if a == 0 else a * hop + offset, n if b == len(levels) else min(n, b * hop + offset))
        for a, b in runs
    ]

    def in_samples(ms: float) -> int:
        return round(ms * sample_rate / 1000)

    pad = in_samples(config.pad_ms)
    spans = _merge(spans, in_samples(config.min_gap_ms))
    spans = [(a, b) for a, b in spans if b - a >= in_samples(config.min_speech_ms)]
    spans = _merge([(max(0, a - pad), min(n, b + pad)) for a, b in spans], 0)

    mask = np.zeros(n, dtype=bool)
    for a, b in spans:
        mask[a:b] = True
    return VadResult(
        segments=tuple(SpeechSegment(a, b, sample_rate) for a, b in spans),
        sample_mask=mask,
        frame_dbfs=levels,
        noise_floor_dbfs=floor,
        threshold_dbfs=threshold,
    )
