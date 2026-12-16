"""Tests for the Phase 3 dataset tools, using small synthetic fixtures only (no real data)."""

import json
import math
import zipfile

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from mba_ml.data import multitpc, ravdess, verify
from mba_ml.data.mpiifacegaze import angular_error_deg, gaze_vector, vector_to_pitch_yaw
from mba_ml.data.registry import DATASETS, write_manifest

# ---------------------------------------------------------------- RAVDESS


def test_ravdess_parses_official_example():
    lab = ravdess.parse_filename("03-01-06-01-02-01-12.wav")
    assert lab.modality == "audio-only"
    assert lab.vocal_channel == "speech"
    assert lab.emotion == "fearful"
    assert lab.intensity == "normal"
    assert lab.statement == "Dogs are sitting by the door"
    assert lab.repetition == 1
    assert lab.actor == 12
    assert lab.actor_sex == "female"


@pytest.mark.parametrize(
    "name",
    ["03-01-09-01-01-01-01.wav", "03-01-01-02-01-01-01.wav", "03-01-01-01-01-01-25.wav", "x.wav"],
)
def test_ravdess_rejects_invalid_names(name):
    with pytest.raises(ValueError):
        ravdess.parse_filename(name)


def test_ravdess_design_counts_sum_to_1440():
    counts = ravdess.expected_speech_counts()
    assert counts["neutral"] == 96
    assert counts["angry"] == 192
    assert sum(counts.values()) == 1440


# ---------------------------------------------------------------- MPIIFaceGaze geometry


def test_gaze_straight_into_camera_is_zero_angles():
    vec = gaze_vector((0.0, 0.0, 600.0), (0.0, 0.0, 0.0))  # face 600 mm away, looking at camera
    angles = vector_to_pitch_yaw(vec)
    assert abs(angles.pitch_deg) < 1e-9 and abs(angles.yaw_deg) < 1e-9


def test_angular_error_of_perpendicular_vectors():
    assert math.isclose(angular_error_deg((1, 0, 0), (0, 1, 0)), 90.0)


# ---------------------------------------------------------------- Multi-TPC


def test_expected_inventory_matches_official_preview_counts():
    files = multitpc.expected_files()
    # Zenodo preview: 69 files in each of 4 per-participant folders + 23 x 2 session files
    assert len(files) == 322
    assert len(multitpc.all_sessions()) == 23


def test_file_name_parsing():
    assert multitpc.parse_per_participant("Session_3_PC_2_words.csv") == {
        "session": 3,
        "pc": 2,
        "kind": "words.csv",
    }
    assert multitpc.parse_per_session("03-04-2022_Session_1_prosody.csv")["date"] == "03-04-2022"
    assert multitpc.parse_per_participant("Session_3_PC_4_words.csv") is None


def test_merge_short_gaps_and_runs():
    x = np.array([1, 1, 0, 1, 1, 0, 0, 0, 1])
    assert multitpc.runs(x) == [(0, 2), (3, 5), (8, 9)]
    merged = multitpc.merge_short_gaps(x, max_gap_frames=1)
    assert multitpc.runs(merged) == [(0, 5), (8, 9)]


def _state(seconds_silent: float, seconds_speaking: float, fps: int = 60, tail_s: float = 3.0):
    return np.concatenate(
        [
            np.zeros(round(seconds_silent * fps), dtype=int),
            np.ones(round(seconds_speaking * fps), dtype=int),
            np.zeros(round(tail_s * fps), dtype=int),
        ]
    )


def test_turn_onset_labels_are_causal_and_correct():
    cfg = multitpc.TurnOnsetConfig(ignore_first_s=0.0)
    state = _state(seconds_silent=10.0, seconds_speaking=2.0)  # onset at frame 600
    t0, y = multitpc.turn_onset_windows(state, cfg)
    positives = t0[y == 1]
    # Positive iff onset (frame 600) is in (t0, t0 + 60]: t0 in [540, 599]; stride 30 -> 540, 570.
    assert positives.tolist() == [540, 570]
    # No eligible window while the person is speaking.
    assert not np.any((t0 >= 600) & (t0 < 600 + 120 + 30))


def test_short_utterances_and_backchannels_are_not_turns():
    cfg = multitpc.TurnOnsetConfig(ignore_first_s=0.0)
    short = _state(seconds_silent=6.0, seconds_speaking=0.3)  # below 0.5 s minimum
    assert multitpc.turn_onsets(short, cfg) == []
    backchannel = _state(6.0, 2.0) * 2  # state 2 = verbal backchannel
    assert multitpc.turn_onsets(backchannel, cfg) == []


def test_windows_skip_ignored_start():
    cfg = multitpc.TurnOnsetConfig()  # ignore_first_s = 10
    t0, _ = multitpc.turn_onset_windows(np.zeros(60 * 30, dtype=int), cfg)
    assert t0.min() >= 600


# ---------------------------------------------------------------- verification tool


def test_safe_extract_rejects_path_traversal(tmp_path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(ValueError):
        verify.safe_extract(archive, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_manifest_contains_all_datasets(tmp_path):
    manifest = write_manifest(tmp_path / "m.json")
    assert set(manifest["datasets"]) == set(DATASETS)
    assert json.loads((tmp_path / "m.json").read_text())["datasets"]["ravdess"]["licence"]


def test_verify_ravdess_on_synthetic_files(tmp_path, monkeypatch):
    monkeypatch.setenv("MBA_DATA_DIR", str(tmp_path))
    actor = tmp_path / "raw" / "Actor_01"
    actor.mkdir(parents=True)
    for name in ("03-01-01-01-01-01-01.wav", "03-01-05-02-02-02-01.wav"):
        sf.write(actor / name, np.zeros(4800, dtype=np.float32), 48000, subtype="PCM_16")
    report = verify.verify_ravdess(tmp_path / "raw")
    assert report["wav_files"] == 2
    assert report["sample_rates_hz"] == {48000: 2}
    assert report["emotion_counts"] == {"neutral": 1, "angry": 1}
    assert report["duration_s"]["max"] == pytest.approx(0.1)


def test_verify_multitpc_reads_annotation_columns(tmp_path, monkeypatch):
    monkeypatch.setenv("MBA_DATA_DIR", str(tmp_path))
    root = tmp_path / "raw" / "Data" / "AudioGazeGBack"
    root.mkdir(parents=True)
    state = _state(12.0, 2.0)
    df = pd.DataFrame(
        {
            "P1 audio": state,
            "P2 audio": 0,
            "P3 audio": 0,
            "P1 Gaze": 1,
            "P2 Gaze": 2,
            "P3 Gaze": 0,
            "p1_nodding": 0,
        }
    )
    df.to_csv(root / "12-15-2021_Session_1_audio_gaze_gback.csv", index=False)
    report = verify.verify_multitpc(tmp_path / "raw")
    s1 = report["sessions"]["12-15-2021_S1"]
    assert s1["annotation_rows"] == len(state)
    assert s1["turn_taking_provisional"]["P1 audio"]["turn_onsets"] == 1
    assert s1["turn_taking_provisional"]["P1 audio"]["positive_windows"] == 2
    assert "Data/Audio/12-15-2021/Session_1_PC_1_audio.wav" in report["missing_files"]


def test_data_dir_resolution_order(tmp_path, monkeypatch):
    dotenv = tmp_path / ".env"
    dotenv.write_text("# comment\nOTHER=x\nMBA_DATA_DIR=~/from-dotenv\n")
    monkeypatch.setattr(verify, "REPO_ROOT", tmp_path)
    monkeypatch.delenv("MBA_DATA_DIR", raising=False)
    assert verify.data_dir() == (verify.Path.home() / "from-dotenv").resolve()
    monkeypatch.setenv("MBA_DATA_DIR", str(tmp_path / "from-env"))
    assert verify.data_dir() == (tmp_path / "from-env").resolve()
    monkeypatch.delenv("MBA_DATA_DIR")
    dotenv.unlink()
    assert verify.data_dir() == tmp_path / "data"
