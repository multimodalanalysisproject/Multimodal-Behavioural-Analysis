"""Audio loading, validation, mono downmix and resampling (SPCH-1, PREPROCESSING_STRATEGY.md §2-§3).

Every speech pipeline starts here and gets the same thing: finite float32 mono samples at one
sample rate (16 kHz by default), plus a record of what the file originally contained.

- The sample rate and channel count are always read from the file, never assumed.
- Unusable input raises `AudioError` with a machine-readable `code`. Usable input with a problem
  (clipping, upsampling, cancelling channels) loads with a warning instead.
- Levels are never changed here: no loudness normalisation, no trimming, no clipping. Those steps
  depend on the dataset and belong to the feature stage.
- Files are only read, never written.

Formats: whatever libsndfile decodes (WAV, FLAC, OGG, MP3). Browser recordings (WebM, MP4) must be
converted with ffmpeg first, which is the backend worker's job (SYSTEM_ARCHITECTURE.md).

Resampling is an offline, zero-phase operation: an output sample depends on a few milliseconds of
later input. For Multi-TPC prediction at t0, that would break the causality rule
(PREPROCESSING_STRATEGY.md §3), so Phase 6 must cut the audio at t0 before resampling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from mba_ml.data.audio_alignment import read_wav_header

SILENCE_DBFS = -100.0  # reported level of digital silence, instead of -inf
STREAMED_WAV_SIZE = 0xFFFFFFFF  # data size written by encoders that stream to a pipe
# Averaging a live and a dead channel costs 6 dB; more than this means the channels cancel.
MAX_DOWNMIX_LOSS_DB = 9.0


class AudioError(ValueError):
    """Audio that cannot be used. `code` is stable and safe to show or store."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16_000
    min_source_sample_rate: int = 8_000
    min_duration_s: float = 0.3
    max_duration_s: float | None = None  # checked from the header, before decoding
    silence_peak_dbfs: float = -60.0  # a peak below this, after removing DC, is a silent file
    clipping_level: float = 0.999
    max_clipped_ratio: float = 0.01  # above this: a warning, not an error

    def __post_init__(self):
        if self.sample_rate < 8_000 or self.min_source_sample_rate < 1:
            raise ValueError("sample_rate must be >= 8000 and min_source_sample_rate positive")
        if self.min_duration_s <= 0:
            raise ValueError("min_duration_s must be positive")
        if self.max_duration_s is not None and self.max_duration_s < self.min_duration_s:
            raise ValueError("max_duration_s must not be below min_duration_s")
        if not 0 < self.clipping_level <= 1 or not 0 <= self.max_clipped_ratio <= 1:
            raise ValueError("clipping_level must be in (0, 1] and max_clipped_ratio in [0, 1]")


@dataclass(frozen=True, eq=False)
class Audio:
    """Mono float32 samples at `sample_rate`, with facts about the source."""

    samples: np.ndarray
    sample_rate: int
    source_sample_rate: int
    source_channels: int
    source_frames: int
    source_format: str  # e.g. "WAV/PCM_16"; "array" for in-memory input
    peak_dbfs: float  # of the source channels
    rms_dbfs: float  # of the mono downmix, at the source rate
    clipped_ratio: float  # share of source samples at or above the clipping level
    warnings: tuple[str, ...] = ()

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate


def dbfs(amplitude: float) -> float:
    """Amplitude (1.0 = full scale) in dB, floored at SILENCE_DBFS."""
    return max(SILENCE_DBFS, 20 * math.log10(amplitude)) if amplitude > 0 else SILENCE_DBFS


def _rms(x: np.ndarray) -> float:
    return math.sqrt(float(np.mean(np.square(x, dtype=np.float64))))


def to_mono(samples: np.ndarray) -> np.ndarray:
    """Average the channels of (frames, channels) audio. 1-D input is already mono."""
    samples = np.asarray(samples)
    if samples.ndim == 1:
        return samples
    if samples.ndim != 2 or samples.shape[1] == 0:
        raise ValueError(f"expected (frames,) or (frames, channels), got shape {samples.shape}")
    return samples[:, 0] if samples.shape[1] == 1 else samples.mean(axis=1)


def resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Band-limited resampling of mono audio (soxr HQ). Output length: ceil(n * target / source)."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1:
        raise ValueError("resample expects mono audio; call to_mono first")
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")
    if source_rate == target_rate or len(samples) == 0:
        return samples
    out = soxr.resample(samples, source_rate, target_rate, quality="HQ")
    expected = -(-len(samples) * target_rate // source_rate)
    return np.pad(out[:expected], (0, max(0, expected - len(out))))


def _check_duration(frames: int, sample_rate: int, config: AudioConfig) -> None:
    if frames == 0:
        raise AudioError("empty", "The audio contains no samples.")
    duration = frames / sample_rate
    if duration < config.min_duration_s:
        raise AudioError(
            "too_short", f"The audio lasts {duration:.3f} s; {config.min_duration_s} s is needed."
        )
    if config.max_duration_s is not None and duration > config.max_duration_s:
        raise AudioError(
            "too_long", f"The audio lasts {duration:.1f} s; the limit is {config.max_duration_s} s."
        )


def _check_sample_rate(sample_rate: int, config: AudioConfig) -> None:
    if sample_rate < config.min_source_sample_rate:
        raise AudioError(
            "sample_rate_too_low",
            f"The sample rate is {sample_rate} Hz; "
            f"at least {config.min_source_sample_rate} Hz is needed.",
        )


def prepare_samples(
    samples: np.ndarray,
    sample_rate: int,
    config: AudioConfig | None = None,
    source_format: str = "array",
) -> Audio:
    """Validate decoded float audio, (frames,) or (frames, channels), and convert it.

    Integer arrays are rejected, because their full-scale value would have to be guessed.
    """
    config = config or AudioConfig()
    samples = np.asarray(samples)
    if not np.issubdtype(samples.dtype, np.floating):
        raise ValueError(f"expected float samples in [-1, 1], got {samples.dtype}")
    _check_sample_rate(sample_rate, config)
    _check_duration(len(samples), sample_rate, config)
    if not np.isfinite(samples).all():
        raise AudioError("non_finite", "The audio contains NaN or infinite samples.")

    mono = to_mono(samples).astype(np.float32, copy=False)
    channels = 1 if samples.ndim == 1 else samples.shape[1]
    warnings = []

    mono_rms = _rms(mono)
    if channels > 1:
        loudest = max(_rms(samples[:, c]) for c in range(channels))
        if dbfs(loudest) - dbfs(mono_rms) > MAX_DOWNMIX_LOSS_DB:
            warnings.append("channels_cancel")

    mono_peak = dbfs(float(np.abs(mono - mono.mean(dtype=np.float64)).max()))
    if mono_peak < config.silence_peak_dbfs:
        why = " because its channels cancel out" if warnings else ""
        raise AudioError("silent", f"The audio is silent{why} (peak {mono_peak:.1f} dBFS).")

    magnitude = np.abs(samples)
    clipped_ratio = float(np.mean(magnitude >= config.clipping_level))
    if clipped_ratio > config.max_clipped_ratio:
        warnings.append("clipping")
    if sample_rate < config.sample_rate:
        warnings.append("upsampled")  # nothing above the source's Nyquist frequency

    return Audio(
        samples=resample(mono, sample_rate, config.sample_rate),
        sample_rate=config.sample_rate,
        source_sample_rate=sample_rate,
        source_channels=channels,
        source_frames=len(samples),
        source_format=source_format,
        peak_dbfs=dbfs(float(magnitude.max())),
        rms_dbfs=dbfs(mono_rms),
        clipped_ratio=clipped_ratio,
        warnings=tuple(warnings),
    )


def _reject_truncated_wav(path: Path) -> None:
    """libsndfile silently reads what is left of a cut-off WAV file, so compare sizes here."""
    try:
        header = read_wav_header(path)
    except ValueError:
        return  # a WAV variant this parser does not cover; libsndfile has already accepted it
    if not header["data_complete"] and header["data_bytes"] != STREAMED_WAV_SIZE:
        raise AudioError("truncated", f"{path.name} is cut off: its header promises more audio.")


def load_audio(path: str | Path, config: AudioConfig | None = None) -> Audio:
    """Read an audio file and return validated mono audio at `config.sample_rate`.

    Raises AudioError with code not_found, undecodable, truncated, empty, too_short, too_long,
    sample_rate_too_low, non_finite or silent.
    """
    config = config or AudioConfig()
    path = Path(path)
    if not path.is_file():
        raise AudioError("not_found", f"No such audio file: {path.name}")
    if path.stat().st_size == 0:
        raise AudioError("empty", f"{path.name} is an empty file.")
    try:
        with sf.SoundFile(str(path)) as f:
            _check_sample_rate(f.samplerate, config)
            if f.format in ("WAV", "WAVEX"):
                _reject_truncated_wav(path)
            _check_duration(f.frames, f.samplerate, config)
            expected, rate = f.frames, f.samplerate
            source_format = f"{f.format}/{f.subtype}"
            samples = f.read(dtype="float32", always_2d=True)
    except (sf.LibsndfileError, TypeError) as exc:  # TypeError: headerless .raw files
        raise AudioError(
            "undecodable",
            f"{path.name} is corrupt or not a supported format (WAV, FLAC, OGG, MP3). "
            "Convert WebM or MP4 recordings with ffmpeg first.",
        ) from exc
    # MP3 frame counts can be estimates, so only the other formats are held to them.
    if len(samples) < expected and not source_format.startswith("MP3"):
        raise AudioError("truncated", f"{path.name}: decoded {len(samples)} of {expected} frames.")
    return prepare_samples(samples, rate, config, source_format)
