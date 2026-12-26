"""Optional noise reduction by spectral gating with `noisereduce` (SPCH-2, TD-15).

Off by default, because gating can distort pitch and spectral features. The caller decides whether
to call `denoise`; `DenoiseConfig.enabled` is the switch used by `preprocess`.

The method is stationary: one noise threshold per frequency for the whole recording. It suits fans
and hiss, not other voices, music or keyboard noise.

The gate is smoothed over time only. noisereduce also smooths it over 500 Hz by default, which pulls
down the harmonics of a voice: on synthetic speech at 10 dB SNR that cost 3.3 dB of speech level,
against 0.4 dB without it, for the same noise reduction (SPEECH_PREPROCESSING.md §4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MASK_SMOOTH_MS = 50


@dataclass(frozen=True)
class DenoiseConfig:
    enabled: bool = False
    strength: float = 0.8  # 0 = no reduction, 1 = remove everything below the noise threshold
    threshold_std: float = 1.5  # noise threshold: mean + this many standard deviations
    fft_ms: float = 32.0
    min_noise_s: float = 0.5  # with less non-speech than this, profile the whole recording

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be true or false")
        if not 0 <= self.strength <= 1:
            raise ValueError("strength must be in [0, 1]")
        if not 8 <= self.fft_ms <= 100:
            raise ValueError("fft_ms must be in [8, 100]")
        if self.min_noise_s < self.fft_ms / 1000:
            raise ValueError("min_noise_s must cover at least one FFT frame")


def denoise(
    samples: np.ndarray,
    sample_rate: int,
    speech_mask: np.ndarray | None = None,
    config: DenoiseConfig | None = None,
) -> tuple[np.ndarray, str]:
    """Return (denoised copy, noise profile source). Length and sample rate do not change.

    The profile comes from the samples outside `speech_mask` ("non_speech"). If they are too few or
    no mask is given, it comes from everything ("whole_recording"), which also weakens speech.
    """
    import noisereduce  # imported here: it is slow to load and most runs do not need it

    config = config or DenoiseConfig()
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 1 or len(samples) == 0:
        raise ValueError("denoise expects non-empty mono audio")

    noise, source = None, "whole_recording"
    if speech_mask is not None:
        if speech_mask.shape != samples.shape:
            raise ValueError("speech_mask must have one value per sample")
        non_speech = samples[~speech_mask]
        if len(non_speech) >= config.min_noise_s * sample_rate:
            noise, source = non_speech, "non_speech"

    out = noisereduce.reduce_noise(
        y=samples,
        sr=sample_rate,
        y_noise=noise,
        stationary=True,
        prop_decrease=config.strength,
        n_std_thresh_stationary=config.threshold_std,
        n_fft=round(config.fft_ms * sample_rate / 1000),
        freq_mask_smooth_hz=None,
        time_mask_smooth_ms=MASK_SMOOTH_MS,
        n_jobs=1,
    )
    out = np.asarray(out, dtype=np.float32)
    if out.shape != samples.shape or not np.isfinite(out).all():
        raise RuntimeError("noise reduction returned invalid audio")
    return out, source
