"""Speech audio I/O, resampling, VAD and denoising on synthetic audio with known answers.

"Speech" here is a harmonic tone with a 4 Hz syllable rhythm. It has speech-like level changes and
pitch, but it is not speech: these tests check the algorithms, not accuracy on real voices.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mba_ml.features.speech import preprocess as pp
from mba_ml.features.speech.audio_io import (
    AudioConfig,
    AudioError,
    dbfs,
    load_audio,
    prepare_samples,
    resample,
    to_mono,
)
from mba_ml.features.speech.denoise import DenoiseConfig, denoise
from mba_ml.features.speech.vad import VadConfig, detect_speech

SR = 16_000
SPEECH = [(1.0, 2.5), (3.5, 5.0)]  # seconds
CONFIG_FILE = Path(__file__).parents[1] / "configs" / "speech_preprocessing.yaml"
DENOISE_ON = pp.SpeechPreprocessingConfig(denoise=DenoiseConfig(enabled=True))


def speech(sr=SR, seconds=6.0, spans=SPEECH, level=0.3):
    t = np.arange(round(seconds * sr)) / sr
    voice = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 8))
    voice *= 0.25 + 0.75 * np.sin(np.pi * 4 * t) ** 2
    active = np.zeros(len(t))
    for a, b in spans:
        active[round(a * sr) : round(b * sr)] = 1
    out = voice * active
    return (level * out / np.abs(voice).max()).astype(np.float32)


def noise(n, rms, seed=0):
    return np.random.default_rng(seed).normal(0, rms, n).astype(np.float32)


def noisy_speech(snr_db, sr=SR, seed=0):
    clean = speech(sr)
    speech_rms = np.sqrt(np.mean(clean[clean != 0] ** 2))
    return clean + noise(len(clean), speech_rms / 10 ** (snr_db / 20), seed)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def assert_segments(result, expected, tolerance=0.1):
    """Boundaries within `tolerance`; the default allows for the 50 ms padding."""
    found = [(s.start_s, s.end_s) for s in result.segments]
    assert len(found) == len(expected), found
    np.testing.assert_allclose(found, expected, atol=tolerance)


# ---------------------------------------------------------------- loading


@pytest.mark.parametrize(
    ("suffix", "subtype", "tolerance"),
    [
        (".wav", "PCM_16", 1e-4),
        (".wav", "PCM_24", 1e-6),
        (".wav", "PCM_U8", 1e-2),
        (".wav", "FLOAT", 0),
        (".flac", "PCM_16", 1e-4),
    ],
)
def test_mono_file_round_trip(tmp_path, suffix, subtype, tolerance):
    x = speech()
    path = tmp_path / f"clip{suffix}"
    sf.write(path, x, SR, subtype=subtype)
    audio = load_audio(path)
    assert audio.samples.dtype == np.float32
    assert audio.samples.shape == x.shape
    np.testing.assert_allclose(audio.samples, x, atol=tolerance)
    assert (audio.source_channels, audio.source_sample_rate) == (1, SR)
    assert audio.source_format.endswith(subtype)
    assert audio.warnings == ()


def test_stereo_file_is_averaged_and_its_format_recorded(tmp_path):
    x = speech()
    path = tmp_path / "stereo.wav"
    sf.write(path, np.column_stack([x, 0.5 * x]), SR, subtype="FLOAT")
    audio = load_audio(path)
    assert audio.source_channels == 2
    np.testing.assert_allclose(audio.samples, 0.75 * x, atol=1e-6)


def test_non_ascii_path_loads(tmp_path):
    path = tmp_path / "enregistrement é 録音.wav"
    sf.write(path, speech(), SR)
    assert load_audio(path).duration_s == 6.0


def test_loading_does_not_change_the_file(tmp_path):
    path = tmp_path / "a.wav"
    sf.write(path, speech(48_000), 48_000)
    before = path.read_bytes()
    load_audio(path)
    assert path.read_bytes() == before


# ---------------------------------------------------------------- unusable files


def write_bytes(path, data):
    path.write_bytes(data)
    return path


def error_code(path, config=None):
    with pytest.raises(AudioError) as info:
        load_audio(path, config)
    return info.value.code


def test_missing_empty_and_garbage_files(tmp_path):
    assert error_code(tmp_path / "missing.wav") == "not_found"
    assert error_code(tmp_path) == "not_found"  # a folder
    assert error_code(write_bytes(tmp_path / "zero.wav", b"")) == "empty"
    garbage = np.random.default_rng(0).bytes(4096)
    assert error_code(write_bytes(tmp_path / "garbage.wav", garbage)) == "undecodable"
    assert error_code(write_bytes(tmp_path / "text.wav", b"not audio")) == "undecodable"
    assert error_code(write_bytes(tmp_path / "headerless.raw", garbage)) == "undecodable"
    webm = b"\x1a\x45\xdf\xa3" + garbage
    assert error_code(write_bytes(tmp_path / "clip.webm", webm)) == "undecodable"


def test_header_without_samples_is_empty(tmp_path):
    sf.write(tmp_path / "a.wav", np.zeros(0, dtype=np.float32), SR)
    assert error_code(tmp_path / "a.wav") == "empty"


@pytest.mark.parametrize("suffix", [".wav", ".flac"])
def test_cut_off_file_is_rejected(tmp_path, suffix):
    whole = tmp_path / f"whole{suffix}"
    sf.write(whole, noisy_speech(10), SR)
    data = whole.read_bytes()
    cut = write_bytes(tmp_path / f"cut{suffix}", data[: len(data) // 2])
    assert error_code(cut) in {"truncated", "undecodable"}


def test_wav_cut_inside_its_header_is_undecodable(tmp_path):
    sf.write(tmp_path / "a.wav", speech(), SR)
    data = (tmp_path / "a.wav").read_bytes()
    assert error_code(write_bytes(tmp_path / "b.wav", data[:20])) == "undecodable"


def test_streamed_wav_with_unknown_length_is_accepted(tmp_path):
    """ffmpeg writes 0xFFFFFFFF as the size when its output is a pipe."""
    x = speech()
    sf.write(tmp_path / "a.wav", x, SR, subtype="PCM_16")
    data = bytearray((tmp_path / "a.wav").read_bytes())
    at = data.index(b"data")
    data[4:8] = data[at + 4 : at + 8] = b"\xff\xff\xff\xff"
    audio = load_audio(write_bytes(tmp_path / "streamed.wav", bytes(data)))
    np.testing.assert_allclose(audio.samples, x, atol=1e-4)


def test_duration_limits(tmp_path):
    sf.write(tmp_path / "a.wav", speech(), SR)
    assert error_code(tmp_path / "a.wav", AudioConfig(max_duration_s=5)) == "too_long"
    assert error_code(tmp_path / "a.wav", AudioConfig(min_duration_s=7)) == "too_short"


def test_low_sample_rate_is_rejected(tmp_path):
    sf.write(tmp_path / "a.wav", speech(4000), 4000)
    assert error_code(tmp_path / "a.wav") == "sample_rate_too_low"


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_samples_are_rejected(tmp_path, bad):
    x = speech()
    x[100] = bad
    sf.write(tmp_path / "a.wav", x, SR, subtype="FLOAT")
    assert error_code(tmp_path / "a.wav") == "non_finite"


def test_silent_audio_is_rejected_even_with_a_dc_offset():
    for x in (np.zeros(SR), np.full(SR, 0.2), noise(SR, 1e-5)):
        with pytest.raises(AudioError) as info:
            prepare_samples(x, SR)
        assert info.value.code == "silent"


def test_integer_and_3d_arrays_are_rejected():
    with pytest.raises(ValueError, match="float"):
        prepare_samples(np.ones(SR, dtype=np.int16), SR)
    with pytest.raises(ValueError, match="shape"):
        to_mono(np.zeros((10, 2, 2)))


# ---------------------------------------------------------------- channels and warnings


def test_opposite_channels_are_reported():
    x = speech()
    with pytest.raises(AudioError, match="cancel") as info:
        prepare_samples(np.column_stack([x, -x]), SR)
    assert info.value.code == "silent"
    partly = prepare_samples(np.column_stack([x, -0.8 * x]), SR)
    assert "channels_cancel" in partly.warnings


def test_one_dead_channel_is_not_a_cancellation():
    x = speech()
    audio = prepare_samples(np.column_stack([x, np.zeros_like(x)]), SR)
    assert audio.warnings == ()
    np.testing.assert_allclose(audio.samples, x / 2, atol=1e-7)


def test_clipping_is_measured_and_warned_about():
    x = np.clip(speech() * 10, -1, 1)
    audio = prepare_samples(x, SR)
    assert audio.clipped_ratio == pytest.approx(np.mean(np.abs(x) >= 0.999))
    assert "clipping" in audio.warnings
    assert prepare_samples(speech(), SR).clipped_ratio == 0


# ---------------------------------------------------------------- resampling


@pytest.mark.parametrize("rate", [8000, 11_025, 16_000, 22_050, 32_000, 44_100, 48_000, 96_000])
def test_resampling_keeps_duration_pitch_level_and_timing(rate):
    t = np.arange(rate) / rate
    tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    out = resample(tone, rate, SR)
    assert (len(out), out.dtype) == (SR, np.float32)
    expected = 0.5 * np.sin(2 * np.pi * 440 * np.arange(SR) / SR)
    # Away from the ends, sample-exact agreement also rules out any delay.
    np.testing.assert_allclose(out[800:-800], expected[800:-800], atol=2e-3)


def test_downsampling_does_not_alias():
    rate = 48_000
    tone = np.sin(2 * np.pi * 12_000 * np.arange(rate) / rate).astype(np.float32)
    out = resample(tone, rate, SR)  # 12 kHz is above the new Nyquist frequency of 8 kHz
    assert dbfs(rms(out[800:-800])) < -80


@pytest.mark.parametrize("n", [1, 2, 7, 441, 44_099, 44_101])
def test_resampled_length_is_the_ceiling(n):
    assert len(resample(np.ones(n, dtype=np.float32), 44_100, SR)) == -(-n * SR // 44_100)


def test_equal_rates_change_nothing_and_bad_input_fails():
    x = speech()
    assert np.array_equal(resample(x, SR, SR), x)
    with pytest.raises(ValueError, match="mono"):
        resample(np.zeros((10, 2)), 48_000, SR)
    with pytest.raises(ValueError, match="positive"):
        resample(x, 0, SR)


def test_upsampling_is_flagged():
    assert prepare_samples(speech(8000), 8000).warnings == ("upsampled",)


# ---------------------------------------------------------------- VAD


def test_vad_finds_clean_speech_between_digital_silence():
    result = detect_speech(speech(), SR)
    assert_segments(result, SPEECH)
    assert result.speech_ratio == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize("snr_db", [30, 20, 10])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_vad_finds_speech_in_noise(snr_db, seed):
    assert_segments(detect_speech(noisy_speech(snr_db, seed=seed), SR), SPEECH, 0.15)


@pytest.mark.parametrize("rate", [8000, 22_050, 44_100, 48_000])
def test_vad_result_does_not_depend_on_the_sample_rate(rate):
    assert_segments(detect_speech(noisy_speech(20, rate), rate), SPEECH)


def test_vad_works_on_quiet_speech():
    x = speech(level=0.01) + noise(6 * SR, 1e-4)
    assert_segments(detect_speech(x, SR), SPEECH)


@pytest.mark.parametrize(
    "x",
    [
        np.zeros(SR),
        np.full(SR, 0.3),
        noise(5 * SR, 0.1),
        noise(5 * SR, 0.001),
        np.concatenate([np.zeros(SR), noise(5 * SR, 0.05)]),
        0.3 * np.sin(2 * np.pi * 50 * np.arange(5 * SR) / SR),
    ],
    ids=["zeros", "dc", "loud noise", "quiet noise", "noise after zeros", "mains hum"],
)
def test_vad_finds_no_speech_without_level_changes(x):
    result = detect_speech(x, SR)
    assert result.segments == ()
    assert result.speech_ratio == 0


def test_vad_ignores_low_frequency_rumble():
    t = np.arange(6 * SR) / SR
    rumble = 0.3 * np.sin(2 * np.pi * 15 * t) * (t > 5.3)
    assert_segments(detect_speech(speech() + rumble + noise(len(t), 1e-3), SR), SPEECH)


def test_vad_ignores_clicks():
    x = noise(6 * SR, 1e-3)
    x[3 * SR : 3 * SR + 16] = 0.9
    assert detect_speech(x, SR).segments == ()
    # A click must not raise the threshold and hide the speech around it either.
    y = speech(level=0.02) + noise(6 * SR, 1e-4)
    y[round(5.6 * SR)] = 1.0
    assert_segments(detect_speech(y, SR), SPEECH)


def test_speech_at_both_ends_reaches_the_ends():
    x = speech(seconds=3, spans=[(0, 1), (2, 3)]) + noise(3 * SR, 1e-4)
    segments = detect_speech(x, SR).segments
    assert (segments[0].start, segments[-1].end) == (0, len(x))


def test_short_gaps_merge_and_long_gaps_do_not():
    t = np.arange(3 * SR) / SR
    tone = 0.3 * np.sin(2 * np.pi * 300 * t)
    for gap, count in [(0.12, 1), (0.4, 2)]:
        active = ((t > 0.8) & (t < 1.4)) | ((t > 1.4 + gap) & (t < 2.4))
        x = tone * active + noise(len(t), 1e-4)
        assert len(detect_speech(x, SR).segments) == count


def test_minimum_speech_duration():
    t = np.arange(2 * SR) / SR
    x = 0.3 * np.sin(2 * np.pi * 300 * t) * ((t > 1) & (t < 1.2)) + noise(len(t), 1e-4)
    assert len(detect_speech(x, SR).segments) == 1
    assert detect_speech(x, SR, VadConfig(min_speech_ms=300)).segments == ()


def test_segments_are_ordered_inside_the_audio_and_match_the_mask():
    rng = np.random.default_rng(3)
    x = noise(20 * SR, 0.05) * np.repeat(rng.random(200) < 0.2, SR // 10)
    result = detect_speech(x, SR, VadConfig(pad_ms=150))  # pads can meet
    edges = [e for s in result.segments for e in (s.start, s.end)]
    assert len(result.segments) > 1
    assert edges == sorted(set(edges))
    assert edges[0] >= 0 and edges[-1] <= len(x)
    assert result.sample_mask.sum() == sum(s.end - s.start for s in result.segments)


@pytest.mark.parametrize("n", [1, 10, 399, 400, 401, 560, 561])
def test_vad_handles_very_short_audio(n):
    result = detect_speech(noise(n, 0.1), SR)
    assert len(result.sample_mask) == n
    assert len(result.frame_dbfs) == 1 + max(0, -(-(n - 400) // 160))


def test_vad_rejects_bad_input():
    for x in (np.zeros(0), np.zeros((10, 2)), np.array([0.0, np.nan])):
        with pytest.raises(ValueError):
            detect_speech(x, SR)
    with pytest.raises(ValueError, match="too low"):
        detect_speech(np.zeros(100), 100)


# ---------------------------------------------------------------- denoising


def test_denoising_lowers_noise_and_keeps_speech():
    clean, noisy = speech(), noisy_speech(10)
    mask = detect_speech(noisy, SR).sample_mask
    out, source = denoise(noisy, SR, mask)
    assert source == "non_speech"
    assert (out.shape, out.dtype) == (noisy.shape, np.float32)
    assert dbfs(rms(noisy[~mask])) - dbfs(rms(out[~mask])) > 6
    assert abs(dbfs(rms(out[clean != 0])) - dbfs(rms(clean[clean != 0]))) < 1
    assert rms(out - clean) < rms(noisy - clean)


def test_strength_zero_changes_nothing_audible_and_strength_is_monotonic():
    noisy = noisy_speech(10)
    mask = detect_speech(noisy, SR).sample_mask
    left = [rms(denoise(noisy, SR, mask, DenoiseConfig(strength=s))[0][~mask]) for s in (0, 0.5, 1)]
    assert left[0] == pytest.approx(rms(noisy[~mask]), rel=0.01)
    assert left[0] > left[1] > left[2]


def test_noise_profile_falls_back_to_the_whole_recording():
    x = noisy_speech(10)
    assert denoise(x, SR)[1] == "whole_recording"
    assert denoise(x, SR, np.ones(len(x), dtype=bool))[1] == "whole_recording"


def test_denoising_handles_digital_silence_and_short_audio():
    clean = speech()
    out, _ = denoise(clean, SR, clean != 0)
    assert np.isfinite(out).all()
    short = noise(round(0.3 * SR), 0.1)
    assert denoise(short, SR)[0].shape == short.shape


def test_denoise_rejects_a_mask_of_the_wrong_length():
    with pytest.raises(ValueError, match="speech_mask"):
        denoise(speech(), SR, np.zeros(5, dtype=bool))


# ---------------------------------------------------------------- pipeline


def test_denoising_is_off_by_default():
    result = pp.preprocess_samples(noisy_speech(10), SR)
    assert not result.denoised
    assert result.noise_profile is None
    assert np.array_equal(result.samples, result.audio.samples)


def test_denoising_when_enabled_keeps_the_original_and_the_segments():
    x = noisy_speech(10)
    off, on = pp.preprocess_samples(x, SR), pp.preprocess_samples(x, SR, DENOISE_ON)
    assert on.denoised and on.noise_profile == "non_speech"
    assert not np.array_equal(on.samples, off.samples)
    assert np.array_equal(on.audio.samples, off.audio.samples)
    assert on.vad.segments == off.vad.segments


def test_48k_stereo_file_end_to_end(tmp_path):
    x = noisy_speech(20, 48_000)
    path = tmp_path / "stereo.wav"
    sf.write(path, np.column_stack([x, x]), 48_000)
    result = pp.preprocess_file(path)
    assert (result.sample_rate, len(result.samples)) == (SR, 6 * SR)
    assert_segments(result.vad, SPEECH)
    lengths = [len(s) for s in result.segment_samples()]
    assert lengths == [s.end - s.start for s in result.vad.segments]
    summary = json.loads(json.dumps(result.summary()))
    assert (summary["source"]["channels"], summary["source"]["sample_rate"]) == (2, 48_000)


def test_noise_only_recording_reports_no_speech():
    result = pp.preprocess_samples(noise(3 * SR, 0.05), SR, DENOISE_ON)
    assert result.warnings == ("no_speech",)
    assert result.segment_samples() == []


def test_results_are_reproducible():
    x = noisy_speech(10, 44_100)
    a, b = (pp.preprocess_samples(x, 44_100, DENOISE_ON) for _ in range(2))
    assert np.array_equal(a.samples, b.samples)
    assert a.summary() == b.summary()


# ---------------------------------------------------------------- configuration and command line


def test_config_file_matches_the_built_in_defaults():
    assert pp.SpeechPreprocessingConfig.from_yaml(CONFIG_FILE) == pp.SpeechPreprocessingConfig()


def test_config_rejects_unknown_and_invalid_settings(tmp_path):
    path = tmp_path / "c.yaml"
    for text in (
        "vadd: {}",
        "vad: {margin: 3}",
        "vad: {margin_db: 1}",
        "vad: {hop_ms: 50}",
        "denoise: {strength: 2}",
        "denoise: {fft_ms: 250}",
        "denoise: {enabled: 'no'}",
        "audio: {sample_rate: 100}",
        "audio: {max_duration_s: 0.1}",
    ):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            pp.SpeechPreprocessingConfig.from_yaml(path)
    path.write_text("denoise:\n  enabled: true\n", encoding="utf-8")
    assert pp.SpeechPreprocessingConfig.from_yaml(path) == DENOISE_ON


def test_command_line_reports_good_and_rejected_files(tmp_path):
    folder, report = tmp_path / "in", tmp_path / "report.json"
    folder.mkdir()
    sf.write(folder / "good.wav", noisy_speech(20), SR)
    assert pp.main([str(folder), "--output", str(report)]) == 0
    assert not json.loads(report.read_text())["results"][str(folder / "good.wav")]["denoised"]

    (folder / "bad.wav").write_bytes(b"junk")
    args = ["--config", str(CONFIG_FILE), "--denoise", "--output", str(report), str(folder)]
    assert pp.main(args) == 1
    data = json.loads(report.read_text())
    assert (data["files"], data["rejected"]) == (2, 1)
    assert data["results"][str(folder / "good.wav")]["denoised"]
    assert data["results"][str(folder / "bad.wav")]["code"] == "undecodable"


def test_command_line_without_audio_files_is_a_usage_error(tmp_path):
    with pytest.raises(SystemExit) as info:
        pp.main([str(tmp_path)])
    assert info.value.code == 2
