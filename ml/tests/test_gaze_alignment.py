"""A5 gaze-to-audio alignment logic on synthetic recordings with known faults."""

import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from mba_ml.data import gaze_alignment as a5
from mba_ml.data.gaze_alignment import (
    FPS,
    behaviour_reference,
    behaviour_verdict,
    build_report,
    criteria_fingerprint,
    eta2_profile,
    gaze_label_lags,
    gaze_label_verdict,
    masked_corr_profile,
    peak,
    recording_status,
    timeline_preconditions,
)

SECONDS = 360
TARGET_MEANS = np.array([[0.0, 0.0], [-20.0, 3.0], [18.0, -4.0]])


def targets(seconds=SECONDS, seed=0):
    """Gaze-target labels 0/1/2 with dwells of 0.5-4 s."""
    rng = np.random.default_rng(seed)
    out, t = np.zeros(seconds * FPS, dtype=int), 0
    while t < len(out):
        length = round(rng.uniform(0.5, 4) * FPS)
        out[t : t + length] = rng.integers(0, 3)
        t += length
    return out


def gaze_for(labels, seed=1):
    """Gaze that fixates the labelled target, with fixational noise."""
    rng = np.random.default_rng(seed)
    return TARGET_MEANS[labels] + rng.normal(0, 3.0, (len(labels), 2))


def eta2_direct(gaze, labels):
    valid = np.isfinite(gaze).all(axis=1)
    g, lab = gaze[valid], labels[valid]
    mean = g.mean(axis=0)
    total = ((g - mean) ** 2).sum()
    between = sum((lab == c).sum() * ((g[lab == c].mean(0) - mean) ** 2).sum() for c in (0, 1, 2))
    return between / total


# ----------------------------------------------------------------------------------------------
# Pre-registration


def test_criteria_are_pinned():
    # Changing any acceptance criterion must be a deliberate, visible edit of this value.
    assert criteria_fingerprint() == (
        "7f8c9f0f7b63d48704fc1500ffafecbc0231e688df0371aaf37f76073ef02890"
    )
    assert a5.A5A_WARN_S == 0.1 and a5.A5A_EXCLUDE_S == 0.5  # the protocol's A5 limits
    assert a5.NEGATIVE_CONTROLS == ("02-11-2022_S2",)


# ----------------------------------------------------------------------------------------------
# Profiles


def test_eta2_profile_matches_direct_computation_and_ignores_missing_gaze():
    labels = targets()
    gaze = gaze_for(labels)
    gaze[1000:1300] = np.nan
    lags, eta = eta2_profile(gaze, labels, 0, 600)
    assert lags[np.nanargmax(eta)] == 0
    assert eta[lags == 0][0] == pytest.approx(eta2_direct(gaze, labels))
    shifted = eta[lags == 30][0]
    assert shifted == pytest.approx(eta2_direct(gaze[30:], labels[:-30]))


def test_eta2_profile_does_not_depend_on_the_column_order():
    labels = targets()
    gaze = gaze_for(labels)
    _, a = eta2_profile(gaze, labels, 0, 300)
    _, b = eta2_profile(gaze[:, ::-1], labels, 0, 300)
    np.testing.assert_allclose(a, b, equal_nan=True)


def test_eta2_needs_two_classes():
    labels = np.zeros(SECONDS * FPS, dtype=int)
    _, eta = eta2_profile(gaze_for(labels), labels, 0, 300)
    assert np.isnan(eta).all()


def test_masked_correlation_matches_numpy_and_sign():
    rng = np.random.default_rng(3)
    y = rng.normal(size=4000)
    x = np.concatenate((rng.normal(size=90), y + rng.normal(size=4000)))
    x[500:520] = np.nan
    lags, r = masked_corr_profile(x, y, 0, 200)
    assert lags[np.nanargmax(r)] == 90  # x events come 90 frames later: positive lag
    pairs = np.column_stack((x[90:4090], y))
    pairs = pairs[np.isfinite(pairs).all(axis=1)]
    assert r[lags == 90][0] == pytest.approx(np.corrcoef(pairs.T)[0, 1])


def test_peak_is_clear_only_against_far_lags():
    lags = np.arange(-1200, 1201)
    flat = np.full(len(lags), 0.1)
    flat[1200] = 0.16  # 1.6 x the background
    assert peak(lags, flat)["clear"] is True
    flat[1200] = 0.14  # 1.4 x
    assert peak(lags, flat)["clear"] is False
    assert peak(lags, np.full(len(lags), np.nan))["clear"] is False


# ----------------------------------------------------------------------------------------------
# A5a decisions


def a5a(gaze, labels):
    lags = gaze_label_lags(gaze, labels)
    return lags, gaze_label_verdict(lags)


def test_aligned_recording_is_verified():
    labels = targets()
    lags, verdict = a5a(gaze_for(labels), labels)
    assert verdict["status"] == "verified"
    assert lags["first_third"]["lag_s"] == lags["last_third"]["lag_s"] == 0.0


def test_extra_gaze_at_the_end_is_still_verified():
    labels = targets()
    gaze = gaze_for(np.concatenate((labels, targets(15, seed=5))))
    assert a5a(gaze, labels)[1]["status"] == "verified"


def test_extra_gaze_at_the_start_is_excluded():
    # 13.5 s of gaze before label frame 0, as the 03-04-2022 lengths would allow.
    labels = targets()
    gaze = gaze_for(np.concatenate((targets(14, seed=6)[: round(13.5 * FPS)], labels)))
    lags, verdict = a5a(gaze, labels)
    assert lags["whole"]["lag_s"] == pytest.approx(13.5)
    assert verdict["status"] == "exclude"


def test_small_offset_is_a_warning():
    labels = targets()
    gaze = gaze_for(np.concatenate((labels[:12], labels)))  # 0.2 s late
    lags, verdict = a5a(gaze, labels)
    assert lags["first_third"]["lag_s"] == pytest.approx(0.2)
    assert verdict["status"] == "warning"


def test_internal_gap_is_excluded():
    labels = targets()
    gaze = np.delete(gaze_for(labels), np.s_[150 * FPS : 151 * FPS], axis=0)  # 1 s lost
    lags, verdict = a5a(gaze, labels)
    assert lags["last_third"]["lag_s"] - lags["first_third"]["lag_s"] == pytest.approx(-1.0)
    assert verdict["status"] == "exclude"


def test_clock_drift_is_detected():
    # Gaze clock 0.5% fast: about 1.8 s lost over 6 minutes.
    labels = targets()
    true = gaze_for(labels)
    t = np.arange(0, len(labels), 1.005)
    gaze = np.column_stack([np.interp(t, np.arange(len(labels)), true[:, j]) for j in (0, 1)])
    assert a5a(gaze, labels)[1]["status"] == "exclude"


def test_unrelated_labels_are_unverified_not_excluded():
    labels = targets()
    assert a5a(gaze_for(targets(seed=7)), labels)[1]["status"] == "unverified"


# ----------------------------------------------------------------------------------------------
# A5b and the combination


def lag_peak(at_s, height=0.3, base=0.05, seed=0):
    lags = np.arange(-round(a5.SEARCH_S * FPS), round(a5.SEARCH_S * FPS) + 1)
    rng = np.random.default_rng(seed)
    return base * rng.uniform(-1, 1, len(lags)) + height * np.exp(
        -(((lags / FPS - at_s) / 0.5) ** 2)
    )


def test_behaviour_reference_and_session_verdicts():
    profiles = {f"s{i}": lag_peak(0.3, seed=i) for i in range(4)}
    profiles["offset"] = lag_peak(3.3, seed=9)
    ref = behaviour_reference(profiles)
    assert ref["informative"] and ref["sign"] == 1.0
    assert ref["loso_reference_lag_s"]["offset"] == pytest.approx(0.3, abs=0.05)
    good = behaviour_verdict(profiles["s0"], ref["sign"], ref["loso_reference_lag_s"]["s0"])
    bad = behaviour_verdict(profiles["offset"], ref["sign"], ref["loso_reference_lag_s"]["offset"])
    assert good["status"] == "consistent"
    assert bad["status"] == "contradicts" and bad["deviation_s"] == pytest.approx(3.0, abs=0.05)
    assert behaviour_verdict(None, 1.0, 0.3)["status"] == "uninformative"


def test_negative_coupling_sets_the_sign():
    ref = behaviour_reference({f"s{i}": -lag_peak(0.2, seed=i) for i in range(3)})
    assert ref["informative"] and ref["sign"] == -1.0


def test_behaviour_is_uninformative_without_a_clear_peak_near_zero():
    far = {f"s{i}": lag_peak(5.0, seed=i) for i in range(3)}
    assert behaviour_reference(far)["informative"] is False
    flat = {f"s{i}": lag_peak(0.0, height=0.0, seed=i) for i in range(3)}
    assert behaviour_reference(flat)["informative"] is False


@pytest.mark.parametrize(
    ("a4", "a5a_status", "a5b_status", "expected"),
    [
        ("slot_offset", "verified", "consistent", "not_eligible"),
        ("verified", "verified", "consistent", "verified"),
        ("verified", "verified", "uninformative", "verified"),
        ("verified", "verified", "contradicts", "exclude"),
        ("verified", "warning", "consistent", "warning"),
        ("verified", "unverified", "consistent", "unverified"),
        ("verified", "exclude", "uninformative", "exclude"),
    ],
)
def test_recording_status(a4, a5a_status, a5b_status, expected):
    assert recording_status(a4, a5a_status, a5b_status) == expected


def test_preconditions_report_what_can_be_compared():
    lengths = {"annotation": 47308, "gaze_PC_1": 48116, "mocap_PC_1": 47308}
    a4 = {
        "wav_headers": {"PC_1": {"sample_rate": 48000}, "PC_2": {"sample_rate": 16000}},
        "slot_sync": {"pairs": {"PC_1-PC_2": {"drift_ppm": -69.3}}},
        "trim_boundaries": {"end_frame_exclusive": 47308},
    }
    pre = timeline_preconditions(lengths, a4)
    assert pre["gaze_minus_annotation_frames"] == {"gaze_PC_1": 808}
    assert pre["audio_samples_per_frame"] == {"PC_1": 800.0, "PC_2": pytest.approx(266.667, 1e-3)}
    assert pre["integer_samples_per_frame"] is False
    assert pre["max_slot_drift_ppm"] == 69.3


# ----------------------------------------------------------------------------------------------
# End to end on synthetic files


def write_session(root, date, labels, speaking, gaze_lead_s=0.0, sr=8000, seed=0, gaze_labels=None):
    """Gaze files, WAV files and annotation for one session. Gaze speed rises 0.2 s after speech."""
    rng = np.random.default_rng(seed)
    n = labels.shape[1]
    (root / f"Gaze/{date}").mkdir(parents=True)
    (root / f"Audio/{date}").mkdir(parents=True)
    (root / "AudioGazeGBack").mkdir(exist_ok=True)
    for k in range(3):
        gaze = gaze_for((labels if gaze_labels is None else gaze_labels)[k], seed=seed + k)
        moving = np.roll(speaking[k], 12).astype(bool)  # 0.2 s after own speech
        gaze[moving] += rng.normal(0, 6.0, (moving.sum(), 2))
        lead = gaze_for(targets(30, seed=seed + 10)[k::1][: round(gaze_lead_s * FPS)], seed=99)
        gaze = np.concatenate((lead, gaze))
        np.savetxt(root / f"Gaze/{date}/Session_1_PC_{k + 1}_EyeTracker_data_gapfilled.txt", gaze)
        on = speaking[k][(np.arange(n * sr // FPS) * FPS) // sr]
        audio = on * rng.normal(0, 0.2, len(on)) + rng.normal(0, 0.002, len(on))
        sf.write(root / f"Audio/{date}/Session_1_PC_{k + 1}_audio.wav", audio, sr, "PCM_16")
    columns = {f"P{k + 1} Gaze": labels[k] for k in range(3)}
    columns |= {f"P{k + 1} audio": speaking[k] for k in range(3)}
    pd.DataFrame(columns).to_csv(
        root / f"AudioGazeGBack/{date}_Session_1_audio_gaze_gback.csv", index=False
    )
    lengths = {"annotation": n} | {f"gaze_PC_{k}": n + round(gaze_lead_s * FPS) for k in (1, 2, 3)}
    a4 = {
        "alignment_status": "verified",
        "wav_headers": {f"PC_{k}": {"sample_rate": sr} for k in (1, 2, 3)},
        "slot_sync": {"pairs": {}},
        "trim_boundaries": {"end_frame_exclusive": n},
    }
    return lengths, a4


def speaking_runs(seed):
    rng = np.random.default_rng(seed)
    out = np.zeros((3, SECONDS * FPS), dtype=int)
    for k in range(3):
        t, talking = 0, k == 0
        while t < out.shape[1]:
            length = round(rng.uniform(1, 5) * FPS)
            out[k, t : t + length] = int(talking)
            t, talking = t + length, not talking
    return out


def make_dataset(root, control_gaze_is_wrong=True):
    sessions, a4 = {}, {}
    for i, lead in enumerate((0.0, 0.0, 0.0, 3.0, 0.0)):
        date = f"01-0{i + 1}-2022"
        labels = np.array([targets(seed=10 * i + k) for k in range(3)])
        other = np.array([targets(seed=500 + k) for k in range(3)])  # another conversation
        wrong = i == 4 and control_gaze_is_wrong
        lengths, a4_session = write_session(
            root,
            date,
            labels,
            speaking_runs(i),
            gaze_lead_s=lead,
            seed=i,
            gaze_labels=other if wrong else None,
        )
        sessions[f"{date}_S1"], a4[f"{date}_S1"] = lengths, a4_session
    sessions["01-09-2022_S1"] = sessions["01-01-2022_S1"]
    a4["01-09-2022_S1"] = {**a4["01-01-2022_S1"], "alignment_status": "slot_offset"}
    return sessions, a4


def test_audit_end_to_end(tmp_path):
    sessions, a4 = make_dataset(tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    report = build_report(tmp_path, sessions, a4, controls=("01-05-2022_S1",))

    json.dumps(report, allow_nan=False)
    assert report["criteria_sha256"] == criteria_fingerprint()
    assert report["a5b_reference"]["informative"]
    assert report["negative_control"]["discriminates"] is True
    control = report["sessions"]["01-05-2022_S1"]
    assert control["negative_control"] is True
    assert "verified" not in {r["status"] for r in control["recordings"].values()}
    good = report["sessions"]["01-01-2022_S1"]
    assert good["a5b"]["status"] == "consistent"
    assert {r["status"] for r in good["recordings"].values()} == {"verified"}
    late = report["sessions"]["01-04-2022_S1"]
    assert late["a5b"]["status"] == "contradicts"
    assert {r["status"] for r in late["recordings"].values()} == {"exclude"}
    assert "recordings" not in report["sessions"]["01-09-2022_S1"]  # not eligible after A4
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_a_control_that_verifies_blocks_every_verification(tmp_path):
    sessions, a4 = make_dataset(tmp_path, control_gaze_is_wrong=False)
    report = build_report(tmp_path, sessions, a4, controls=("01-05-2022_S1",))
    assert report["negative_control"]["discriminates"] is False
    statuses = {
        r["status"] for s in report["sessions"].values() for r in s.get("recordings", {}).values()
    }
    assert "verified" not in statuses
