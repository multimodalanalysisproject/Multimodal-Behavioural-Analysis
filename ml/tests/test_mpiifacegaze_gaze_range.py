"""Per-participant gaze angle range (synthetic data and committed metadata only)."""

import numpy as np
import pandas as pd
import pytest

from mba_ml.data.verify import REPO_ROOT
from mba_ml.features.eye import mpiifacegaze_gaze_range as gr
from mba_ml.features.eye.mpiifacegaze_crops import (
    apply_exclusions,
    canonical_sha256,
    load_json,
    load_labels,
)
from mba_ml.features.eye.mpiifacegaze_prep import PARTICIPANTS

META = REPO_ROOT / "data" / "metadata"


def synthetic_labels(n=101):
    """Participant i: pitch = linspace(-10 - i, 10 + i), yaw = 2 * pitch; camera = norm + 1."""
    frames = []
    for i, pid in enumerate(PARTICIPANTS):
        pitch = np.linspace(-10 - i, 10 + i, n)
        frames.append(
            pd.DataFrame(
                {
                    "participant": pid,
                    "image_path": [f"day01/{k:04d}.jpg" for k in range(n)],
                    "gaze_pitch_norm_deg": pitch,
                    "gaze_yaw_norm_deg": 2 * pitch,
                    "gaze_pitch_cam_deg": pitch + 1,
                    "gaze_yaw_cam_deg": 2 * pitch + 1,
                    "integrity_flags": "",
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_angle_summary_known_values():
    s = gr.angle_summary(np.linspace(-10, 10, 101))
    assert (s["min"], s["max"], s["range"], s["mean"], s["median"]) == (-10, 10, 20, 0, 0)
    assert (s["p1"], s["p99"], s["range_p1_p99"]) == (-9.8, 9.8, 19.6)
    assert s["sd"] == pytest.approx(np.std(np.linspace(-10, 10, 101), ddof=1), abs=0.005)


@pytest.mark.parametrize("values", [[], [1.0, np.nan], [np.inf]])
def test_angle_summary_rejects_empty_or_non_finite(values):
    with pytest.raises(ValueError):
        gr.angle_summary(np.array(values, float))


def test_report_per_participant_and_frame():
    labels = synthetic_labels()
    report = gr.gaze_range_report(labels, labels["participant"].value_counts().to_dict())
    p03 = report["per_participant"]["p03"]
    assert p03["rows_used"] == 101 and p03["rows_before_exclusions"] == 101
    assert p03["normalised"]["pitch"]["range"] == 26.0  # -13 .. 13
    assert p03["normalised"]["yaw"]["range"] == 52.0
    assert p03["camera"]["pitch"]["min"] == -12.0
    assert report["pooled"]["normalised"]["pitch"]["min"] == -24.0  # p14
    assert report["pooled"]["normalised"]["pitch"]["max"] == 24.0


def test_exclusions_are_applied_before_summarising():
    labels = synthetic_labels()
    extreme = labels.index[(labels["participant"] == "p00")][[0, -1]]  # pitch -10 and +10
    excluded = {("p00", labels.at[i, "image_path"]) for i in extreme}
    used = apply_exclusions(labels, excluded)
    report = gr.gaze_range_report(used, labels["participant"].value_counts().to_dict())
    p00 = report["per_participant"]["p00"]
    assert p00["rows_before_exclusions"] == 101 and p00["rows_used"] == 99
    assert p00["normalised"]["pitch"]["min"] == -9.8 and p00["normalised"]["pitch"]["max"] == 9.8
    assert labels.shape == synthetic_labels().shape  # source table unchanged


def test_missing_participant_is_an_error():
    labels = synthetic_labels()
    with pytest.raises(ValueError, match="p07"):
        gr.gaze_range_report(labels[labels["participant"] != "p07"], {})


def test_main_reads_labels_and_writes_only_the_output(tmp_path):
    path = tmp_path / "labels.csv"
    synthetic_labels().to_csv(path, index=False)
    before = path.read_bytes()
    out = tmp_path / "range.json"
    assert gr.main(["--labels", str(path), "--output", str(out)]) == 0
    assert path.read_bytes() == before
    doc = load_json(out)
    assert doc["source"]["rows"] == 15 * 101 and doc["source"]["excluded_ids"] == 1025
    assert doc["source"]["rows_used"] == 15 * 101  # synthetic IDs match no real exclusion
    assert set(doc["per_participant"]) == set(PARTICIPANTS)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["labels.csv", "range.json"]


def test_committed_report_matches_the_recorded_exclusions():
    doc = load_json(META / "verification" / "mpiifacegaze_gaze_range.json")
    exclusions = load_json(META / "mpiifacegaze_exclusions.json")
    rerun = load_json(META / "verification" / "mpiifacegaze_labels_v8_rerun.json")
    src = doc["source"]
    assert src["labels_csv_sha256"] == rerun["labels_csv"]["after_sha256"]
    assert src["exclusions_canonical_sha256"] == canonical_sha256(exclusions)
    assert (src["rows"], src["excluded_ids"], src["rows_used"]) == (37667, 1025, 36642)
    per = doc["per_participant"]
    assert set(per) == set(PARTICIPANTS)
    assert sum(p["rows_used"] for p in per.values()) == 36642
    assert sum(p["rows_before_exclusions"] for p in per.values()) == 37667
    for p in per.values():
        for frame in ("normalised", "camera"):
            for axis in ("pitch", "yaw"):
                s = p[frame][axis]
                assert s["min"] <= s["p1"] <= s["median"] <= s["p99"] <= s["max"]


def test_load_labels_is_the_loader_used(monkeypatch, tmp_path):
    """The report goes through the same exclusion-applying loader as training."""
    calls = []
    monkeypatch.setattr(gr, "load_labels", lambda p, e: calls.append(len(e)) or load_labels(p, e))
    path = tmp_path / "labels.csv"
    synthetic_labels().to_csv(path, index=False)
    gr.main(["--labels", str(path), "--output", str(tmp_path / "r.json")])
    assert calls == [1025]
