"""A4 audio alignment audit on synthetic sessions with known faults."""

import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from mba_ml.data.audio_alignment import (
    FPS,
    audit_session,
    best_lag,
    build_report,
    fit_offsets,
    frame_energy_from_samples,
    gcc_phat,
    lag_profile,
    read_wav_header,
    trim_boundaries,
)

SR = 8000  # any rate works; the audit reads it from the header
SECONDS = 420
DATE = "01-01-2022"


def speaking_labels(seconds=SECONDS, seed=0):
    """Three people taking turns: runs of 1-6 s speech and 1-5 s silence at 60 Hz."""
    rng = np.random.default_rng(seed)
    labels = np.zeros((3, seconds * FPS), dtype=int)
    for person in range(3):
        t, talking = 0, bool(person == 0)
        while t < labels.shape[1]:
            length = round(rng.uniform(1, 6 if talking else 5) * FPS)
            labels[person, t : t + length] = int(talking)
            t, talking = t + length, not talking
    return labels


def make_session(
    root,
    lead_s=(0.0, 0.0, 0.0),
    extra_end_s=0.0,
    keep_s=None,
    gap=None,
    labels=None,
    seed=1,
):
    """Write three WAV files and the annotation file; return the stream lengths.

    lead_s:      audio that comes before label frame 0, per slot (audio later than labels)
    extra_end_s: audio after the last label frame
    keep_s:      cut every file to this length (audio shorter than the labels)
    gap:         (start_s, length_s) removed from every file (an internal gap)
    """
    rng = np.random.default_rng(seed)
    labels = speaking_labels() if labels is None else labels
    n = labels.shape[1] * SR // FPS
    on = labels[:, (np.arange(n) * FPS) // SR].astype(float)
    sources = on * rng.normal(0, 0.2, (3, n))
    mix = np.array([sources[k] + 0.3 * (sources.sum(0) - sources[k]) for k in range(3)])
    (root / f"Audio/{DATE}").mkdir(parents=True)
    (root / "AudioGazeGBack").mkdir()
    for k in range(3):
        noise = lambda s: rng.normal(0, 0.002, round(s * SR))  # noqa: E731
        audio = np.concatenate((noise(lead_s[k]), mix[k] + noise(n / SR), noise(extra_end_s)))
        if gap is not None:
            start = round(gap[0] * SR)
            audio = np.delete(audio, np.s_[start : start + round(gap[1] * SR)])
        if keep_s is not None:
            audio = audio[: round(keep_s * SR)]
        path = root / f"Audio/{DATE}/Session_1_PC_{k + 1}_audio.wav"
        sf.write(path, np.clip(audio, -1, 1), SR, subtype="PCM_16")
    pd.DataFrame({f"P{k + 1} audio": labels[k] for k in range(3)}).to_csv(
        root / f"AudioGazeGBack/{DATE}_Session_1_audio_gaze_gback.csv", index=False
    )
    frames = labels.shape[1]
    return {"annotation": frames} | {f"gaze_PC_{k}": frames + 3 for k in (1, 2, 3)}


def audit(root, lengths):
    return audit_session(root, DATE, 1, lengths)


# ----------------------------------------------------------------------------------------------
# Headers and envelopes


def test_header_is_read_from_the_file_not_assumed(tmp_path):
    path = tmp_path / "a.wav"
    sf.write(path, np.zeros((16001, 2)), 16000, subtype="PCM_16")
    header = read_wav_header(path)
    assert (header["sample_rate"], header["channels"], header["bits_per_sample"]) == (16000, 2, 16)
    assert header["frames"] == 16001
    assert header["duration_s"] == pytest.approx(16001 / 16000)
    assert header["frames60"] == 60  # floor(16001 * 60 / 16000)
    assert header["data_complete"]


def test_truncated_and_foreign_files_are_detected(tmp_path):
    path = tmp_path / "a.wav"
    sf.write(path, np.zeros(48000), 48000, subtype="PCM_16")
    path.write_bytes(path.read_bytes()[:-1000])
    assert not read_wav_header(path)["data_complete"]
    other = tmp_path / "b.wav"
    other.write_bytes(b"not a wave file at all")
    with pytest.raises(ValueError):
        read_wav_header(other)


def test_energy_frames_follow_the_sample_rate():
    # 16 kHz: 266.67 samples per frame, so frames hold 267 or 266 samples.
    first, energy, count = frame_energy_from_samples(np.ones(16000), 16000)
    assert first == 0 and len(count) == 60 and count.sum() == 16000
    assert set(count) == {266, 267}
    first, _, count = frame_energy_from_samples(np.ones(800), 48000, start=800 * 5)
    assert first == 5 and list(count) == [800]


# ----------------------------------------------------------------------------------------------
# Lags


def test_lag_profile_sign_and_values():
    rng = np.random.default_rng(0)
    y = rng.normal(size=3000)
    x = np.concatenate((rng.normal(size=120), y + 0.5 * rng.normal(size=3000)))
    lags, r = lag_profile(x, y, 0, 300)
    peak = int(lags[np.nanargmax(r)])
    assert peak == 120  # audio has 2 s before label frame 0: positive lag
    assert r[np.nanargmax(r)] == pytest.approx(np.corrcoef(x[120:3120], y)[0, 1])
    assert best_lag(lags, r)["clear"] is False  # +-5 s: too little background to judge


def test_noise_is_not_a_clear_match():
    rng = np.random.default_rng(1)
    lags, r = lag_profile(rng.normal(size=20000), rng.normal(size=12000), 0, 3000)
    assert best_lag(lags, r)["clear"] is False


def test_gcc_phat_finds_the_offset_between_files():
    rng = np.random.default_rng(2)
    shared = rng.normal(size=20000)
    a = np.concatenate((np.zeros(37), shared))[:20000] + 0.1 * rng.normal(size=20000)
    lag, quality = gcc_phat(a, shared, 500)
    assert lag == 37 and quality > 10


def test_offset_fit_ignores_outlier_chunks():
    times = np.arange(0, 600, 30.0)
    offsets = 5 - 0.1 * times  # 5 ms at the start, -100 ppm
    offsets[7] = 180.0
    fit = fit_offsets(times, offsets, 600.0)
    assert fit["outlier_chunks"] == 1
    assert fit["start_ms"] == pytest.approx(5, abs=0.1)
    assert fit["end_ms"] == pytest.approx(-55, abs=0.1)
    assert fit["drift_ppm"] == pytest.approx(-100, abs=0.1)
    assert fit["max_abs_ms"] == pytest.approx(55, abs=0.1)


def test_trim_boundaries_are_exact():
    # 03-04-2022 S1: annotations and mocap 47,308 frames, gaze about 48,116, audio 803 s at 48 kHz.
    streams = {"annotation": 47308, "mocap_PC_1": 47308, "gaze_PC_1": 48116}
    headers = {"PC_1": {"sample_rate": 48000, "frames": 803 * 48000, "frames60": 48180}}
    trim = trim_boundaries(streams, headers)
    assert trim["end_frame_exclusive"] == 47308
    assert trim["limited_by"] == ["annotation", "mocap_PC_1"]
    assert trim["frames_removed"] == {"gaze_PC_1": 808, "audio_PC_1": 872}
    assert trim["audio_samples"]["PC_1"] == {"first": 0, "end_exclusive": 47308 * 800}


# ----------------------------------------------------------------------------------------------
# Whole sessions


def test_extra_audio_at_the_end_is_verified_and_trimmed(tmp_path):
    lengths = make_session(tmp_path, extra_end_s=14.5)
    result = audit(tmp_path, lengths)
    assert result["alignment_status"] == "verified"
    lag = result["audio_label"]
    assert abs(lag["first_third"]["lag_s"]) <= 0.05 and abs(lag["last_third"]["lag_s"]) <= 0.05
    assert result["slot_sync"]["verdict"]["status"] == "synchronous"
    trim = result["trim_boundaries"]
    assert trim["end_frame_exclusive"] == SECONDS * FPS
    assert trim["limited_by"] == ["annotation"]
    assert trim["audio_samples"]["PC_1"]["end_exclusive"] == SECONDS * SR


def test_shorter_audio_that_starts_with_the_labels_is_verified(tmp_path):
    lengths = make_session(tmp_path, keep_s=300)
    result = audit(tmp_path, lengths)
    assert result["alignment_status"] == "verified"
    assert result["trim_boundaries"]["end_frame_exclusive"] == 300 * FPS


def test_shorter_audio_that_covers_the_end_is_an_offset(tmp_path):
    # Audio starts 60 s into the labels: label frame t is audio frame t - 3600.
    labels = speaking_labels()
    lengths = make_session(tmp_path, labels=labels)
    for k in (1, 2, 3):
        path = tmp_path / f"Audio/{DATE}/Session_1_PC_{k}_audio.wav"
        audio, _ = sf.read(path)
        sf.write(path, audio[60 * SR :], SR, subtype="PCM_16")
    result = audit(tmp_path, lengths)
    assert result["audio_label"]["whole"]["lag_s"] == pytest.approx(-60, abs=0.05)
    assert result["alignment_status"] in ("offset", "exclude")
    assert result["trim_boundaries"] is None


def test_audio_starting_before_the_labels_is_an_offset(tmp_path):
    result = audit(tmp_path, make_session(tmp_path, lead_s=(2.0, 2.0, 2.0)))
    assert result["audio_label"]["whole"]["lag_s"] == pytest.approx(2.0, abs=0.05)
    assert result["alignment_status"] == "offset"
    assert result["trim_boundaries"] is None


def test_internal_gap_is_found(tmp_path):
    result = audit(tmp_path, make_session(tmp_path, gap=(200, 20)))
    lag = result["audio_label"]
    assert lag["last_third"]["lag_s"] - lag["first_third"]["lag_s"] == pytest.approx(-20, abs=0.1)
    assert result["alignment_status"] == "exclude"


def test_one_slot_file_offset_from_the_others(tmp_path):
    result = audit(tmp_path, make_session(tmp_path, lead_s=(0.0, 0.3, 0.0)))
    sync = result["slot_sync"]
    assert sync["pairs"]["PC_1-PC_2"]["start_ms"] == pytest.approx(-300, abs=2)
    assert sync["pairs"]["PC_1-PC_3"]["max_abs_ms"] < 2
    assert sync["verdict"]["status"] == "offset"
    assert result["alignment_status"] == "slot_offset"
    assert result["trim_boundaries"] is None


def test_slot_that_stops_matching_its_labels_excludes_the_session(tmp_path):
    labels = speaking_labels()
    lengths = make_session(tmp_path, labels=labels)
    # PC_3's labels after 280 s belong to a different conversation.
    swapped = labels.copy()
    swapped[2, 280 * FPS :] = speaking_labels(seed=9)[2, 280 * FPS :]
    pd.DataFrame({f"P{k + 1} audio": swapped[k] for k in range(3)}).to_csv(
        tmp_path / f"AudioGazeGBack/{DATE}_Session_1_audio_gaze_gback.csv", index=False
    )
    result = audit(tmp_path, lengths)
    assert result["alignment_status"] == "exclude"
    assert any("PC_3" in reason for reason in result["audio_label"]["verdict"]["reasons"])


def test_report_is_json_and_leaves_the_files_unchanged(tmp_path):
    lengths = make_session(tmp_path, extra_end_s=3)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    report = build_report(tmp_path, {f"{DATE}_S1": lengths})
    json.dumps(report, allow_nan=False)
    assert report["sessions"][f"{DATE}_S1"]["alignment_status"] == "verified"
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
