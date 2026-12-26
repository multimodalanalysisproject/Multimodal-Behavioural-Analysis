"""Speech preprocessing pipeline: load -> validate -> mono -> resample -> VAD -> optional denoise.

    uv run python -m mba_ml.features.speech.preprocess recording.wav
    uv run python -m mba_ml.features.speech.preprocess --denoise recording.wav
    uv run python -m mba_ml.features.speech.preprocess --output report.json folder/

VAD runs before denoising and is not repeated after it. The segments are therefore identical with
denoising on or off, the non-speech part supplies the noise profile, and artefacts of the noise
gate cannot be mistaken for speech.

This is the input of feature extraction (Phase 5 Task 2). No features are computed here.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from mba_ml.features.speech.audio_io import (
    Audio,
    AudioConfig,
    AudioError,
    load_audio,
    prepare_samples,
)
from mba_ml.features.speech.denoise import DenoiseConfig, denoise
from mba_ml.features.speech.vad import VadConfig, VadResult, detect_speech

logger = logging.getLogger(__name__)

AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3"}


@dataclass(frozen=True)
class SpeechPreprocessingConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    denoise: DenoiseConfig = field(default_factory=DenoiseConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> SpeechPreprocessingConfig:
        """Missing settings keep their defaults. Unknown sections or settings are errors."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        sections = {"audio": AudioConfig, "vad": VadConfig, "denoise": DenoiseConfig}
        if not isinstance(data, dict) or (unknown := set(data) - set(sections)):
            raise ValueError(f"{path}: expected only the sections {sorted(sections)}")
        parsed = {}
        for name, values in data.items():
            values = values or {}
            known = {f.name for f in dataclasses.fields(sections[name])}
            if unknown := set(values) - known:
                raise ValueError(f"{path}: unknown {name} settings {sorted(unknown)}")
            parsed[name] = sections[name](**values)
        return cls(**parsed)


@dataclass(frozen=True, eq=False)
class PreprocessedSpeech:
    """Input of the feature stage. `samples` is what features should be computed from."""

    samples: np.ndarray  # audio.samples, denoised if that was enabled
    sample_rate: int
    audio: Audio  # always the audio before denoising
    vad: VadResult
    noise_profile: str | None  # None when denoising was not applied
    warnings: tuple[str, ...]

    @property
    def denoised(self) -> bool:
        return self.noise_profile is not None

    def segment_samples(self) -> list[np.ndarray]:
        return [self.samples[s.start : s.end] for s in self.vad.segments]

    def summary(self) -> dict:
        """JSON-ready facts about the run. Contains no audio."""
        a = self.audio
        return {
            "source": {
                "format": a.source_format,
                "sample_rate": a.source_sample_rate,
                "channels": a.source_channels,
                "frames": a.source_frames,
                "peak_dbfs": round(a.peak_dbfs, 2),
                "rms_dbfs": round(a.rms_dbfs, 2),
                "clipped_ratio": round(a.clipped_ratio, 6),
            },
            "sample_rate": self.sample_rate,
            "duration_s": round(a.duration_s, 4),
            "denoised": self.denoised,
            "noise_profile": self.noise_profile,
            "noise_floor_dbfs": round(self.vad.noise_floor_dbfs, 2),
            "vad_threshold_dbfs": round(self.vad.threshold_dbfs, 2),
            "speech_ratio": round(self.vad.speech_ratio, 4),
            "segments": [[round(s.start_s, 3), round(s.end_s, 3)] for s in self.vad.segments],
            "warnings": list(self.warnings),
        }


def preprocess(audio: Audio, config: SpeechPreprocessingConfig | None = None) -> PreprocessedSpeech:
    """Run VAD and optional denoising on loaded audio.

    Audio without speech is returned with the warning `no_speech` and no segments, because "nobody
    spoke" is a valid result. The caller must handle an empty segment list.
    """
    config = config or SpeechPreprocessingConfig()
    vad = detect_speech(audio.samples, audio.sample_rate, config.vad)
    warnings = list(audio.warnings)
    if not vad.segments:
        warnings.append("no_speech")

    samples, noise_profile = audio.samples, None
    if config.denoise.enabled:
        samples, noise_profile = denoise(
            audio.samples, audio.sample_rate, vad.sample_mask, config.denoise
        )
        logger.info("Noise reduction applied (profile: %s)", noise_profile)
        if noise_profile == "whole_recording":
            warnings.append("noise_profile_includes_speech")
    return PreprocessedSpeech(
        samples, audio.sample_rate, audio, vad, noise_profile, tuple(warnings)
    )


def preprocess_file(
    path: str | Path, config: SpeechPreprocessingConfig | None = None
) -> PreprocessedSpeech:
    """Load a file and preprocess it. Raises AudioError if the file is unusable."""
    config = config or SpeechPreprocessingConfig()
    return preprocess(load_audio(path, config.audio), config)


def preprocess_samples(
    samples: np.ndarray, sample_rate: int, config: SpeechPreprocessingConfig | None = None
) -> PreprocessedSpeech:
    """Like `preprocess_file`, for float audio that is already in memory."""
    config = config or SpeechPreprocessingConfig()
    return preprocess(prepare_samples(samples, sample_rate, config.audio), config)


def _find_files(paths: list[Path]) -> list[Path]:
    files = []
    for path in paths:
        if path.is_dir():
            files += sorted(p for p in path.rglob("*") if p.suffix.lower() in AUDIO_SUFFIXES)
        else:
            files.append(path)
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate audio files and find their speech.")
    parser.add_argument("paths", nargs="+", type=Path, help="audio files, or folders to search")
    parser.add_argument("--config", type=Path, help="YAML file; default: the built-in settings")
    parser.add_argument(
        "--denoise",
        action=argparse.BooleanOptionalAction,
        help="override the configuration's denoise.enabled",
    )
    parser.add_argument("--output", type=Path, help="write the JSON report here, not to stdout")
    args = parser.parse_args(argv)

    config = SpeechPreprocessingConfig()
    if args.config:
        config = SpeechPreprocessingConfig.from_yaml(args.config)
    if args.denoise is not None:
        switched = dataclasses.replace(config.denoise, enabled=args.denoise)
        config = dataclasses.replace(config, denoise=switched)

    files = _find_files(args.paths)
    if not files:
        parser.error("no audio files found")
    results, rejected = {}, 0
    for path in files:
        try:
            results[str(path)] = {"status": "ok"} | preprocess_file(path, config).summary()
        except AudioError as exc:
            rejected += 1
            results[str(path)] = {"status": "rejected", "code": exc.code, "message": str(exc)}
    report = {
        "config": dataclasses.asdict(config),
        "files": len(files),
        "rejected": rejected,
        "results": results,
    }
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"{len(files)} files, {rejected} rejected. Report: {args.output}")
    else:
        print(text)
    return 1 if rejected else 0


if __name__ == "__main__":
    raise SystemExit(main())
