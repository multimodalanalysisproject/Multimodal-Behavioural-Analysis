"""A6 (proposed) on synthetic head motion and labels. No real recording is read."""

import numpy as np
import pytest

from mba_ml.data import gesture_alignment as a6
from mba_ml.data.gesture_alignment import (
    FPS,
    _runs,
    a6a_verdict,
    agreement,
    assess_gesture,
    convention_scan,
    criteria_fingerprint,
    detect,
    detect_reference,
    euler_to_matrix,
    gaze_head_coupling,
    geodesic_deg,
    gesture_wave,
    head_quality,
    matrix_to_euler,
    negative_control_discriminates,
    shift_labels,
    simulate_head,
    vor_gaze,
    with_branch_flip,
    with_fit_failure,
    with_wrap,
)

HEAD, OFFSETS = simulate_head(600.0, seed=1)
NOD_LABELS = detect(HEAD[:, 1], 2.0, 1)  # the authors' detector, as released (shift 1)


def noisy(wave, seed=0, pad=40):
    rng = np.random.default_rng(seed)
    w = np.concatenate([np.zeros(pad), wave, np.zeros(pad)])
    return w + rng.normal(0, 0.05, len(w))


# ----------------------------------------------------------------------------------------------
# Pre-registration


def test_criteria_are_pinned():
    assert criteria_fingerprint() == (
        "b08fb00c31c73ce00f09b6c39f023198e40bb2c340c5a8fb3dde2a08a07025a0"
    )
    assert a6.HEAD_COLS == (30, 31, 32)
    assert a6.GESTURE_COLUMNS == {"nodding": 31, "headshaking": 32}
    assert a6.WARN_S == 0.1  # protocol §5
    assert a6.DETECTOR_THRESHOLDS_DEG == (2.0, 5.0)
    assert a6.PREDICTED_LABEL_SHIFT_FRAMES == 1
    assert a6.REVIEW_STATUS.startswith("proposed")


def test_all_nine_flagged_recordings_are_investigated_and_nothing_is_excluded():
    assert len(set(a6.QUALITY_INVESTIGATION)) == 9
    assert a6.criteria()["excludes"].startswith("nothing")
    statuses = {"verified", "warning", "inconclusive", "untestable"}
    lags = {"whole": {"clear": True, "lag_s": 30.0}, "first_third": {}, "last_third": {}}
    lags["first_third"] = lags["last_third"] = {"clear": False}
    assert a6a_verdict(lags, 50, 600.0, True)["status"] in statuses - {"verified"}


def test_real_data_run_is_refused_without_recorded_review():
    with pytest.raises(SystemExit, match="pending independent review"):
        a6.main([])


def test_loader_reads_head_columns_read_only_and_rejects_other_widths(tmp_path):
    rows = np.arange(5 * 66, dtype=float).reshape(5, 66)
    path = tmp_path / "Session_1_PC_1_mocap_data.txt"
    path.write_bytes(b"\r\n".join(b" ".join(f"{v:g}".encode() for v in r) for r in rows) + b"\r\n")
    before = path.read_bytes()
    angles, offsets = a6.load_head(path)
    assert np.array_equal(angles, rows[:, 30:33]) and np.array_equal(offsets, rows[:, 63:66])
    assert path.read_bytes() == before
    bad = tmp_path / "bad.txt"
    bad.write_text("1 2 3\n4 5 6\n")
    with pytest.raises(ValueError, match="expected 66"):
        a6.load_head(bad)


# ----------------------------------------------------------------------------------------------
# Rotations and head-data quality


def test_euler_round_trip_and_rotation_properties():
    rng = np.random.default_rng(0)
    ang = np.column_stack(
        [rng.uniform(-170, 170, 500), rng.uniform(-85, 85, 500), rng.uniform(-170, 170, 500)]
    )
    r = euler_to_matrix(ang)
    assert np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-12)
    assert np.allclose(np.linalg.det(r), 1.0)
    assert np.allclose(matrix_to_euler(r), ang, atol=1e-9)


def test_branch_flips_and_wraps_are_the_same_rotation():
    r = euler_to_matrix(HEAD)
    assert geodesic_deg(r, euler_to_matrix(with_branch_flip(HEAD, 0, len(HEAD)))).max() < 1e-4
    assert geodesic_deg(r, euler_to_matrix(with_wrap(HEAD, 0, 2, turns=2))).max() < 1e-4


def test_clean_recording():
    q = head_quality(HEAD, OFFSETS)
    assert q["category"] == "clean" and q["masked_share"] == 0
    assert q["wrap_events"] == q["flip_events"] == 0


def test_wraps_are_representation_only():
    q = head_quality(with_wrap(with_wrap(HEAD, 9000, 2), 20000, 0, turns=-1), OFFSETS)
    assert q["wrap_events"] == 2 and q["fail_frames"] == 0
    assert q["category"] == "representation_only"


def test_branch_flips_are_representation_only_and_repaired():
    flipped = with_branch_flip(HEAD, 6000, 9000)
    q = head_quality(flipped, OFFSETS)
    assert q["flip_events"] == 2 and q["fail_frames"] == 0
    assert q["category"] == "representation_only"
    # The repaired (canonical, unwrapped) angles follow the original motion.
    assert np.allclose(q["canonical"], HEAD, atol=1e-6)


def test_skeleton_fit_failure_is_masked_not_repaired():
    angles, offsets = with_fit_failure(HEAD, OFFSETS, 30000, 30600)
    q = head_quality(angles, offsets)
    assert q["category"] == "partial_failure"
    assert q["mask"][30000:30600].all()
    assert q["masked_share"] == pytest.approx(
        (600 + 2 * a6.FAIL_MARGIN_FRAMES) / len(HEAD), abs=2e-4
    )
    assert np.isnan(q["canonical"][30000:30600]).all()


def test_head_offset_jump_alone_is_a_failure():
    offsets = OFFSETS.copy()
    offsets[12000:12300, 2] += 250.0  # head 250 mm away from the thorax
    q = head_quality(HEAD, offsets)
    assert q["mask"][12000:12300].all() and q["category"] == "partial_failure"


def test_missing_data_is_masked():
    angles = HEAD.copy()
    angles[5000:5120] = np.nan
    q = head_quality(angles, OFFSETS)
    assert q["mask"][5000:5120].all() and q["category"] == "partial_failure"


def test_mostly_failed_recording():
    angles, offsets = with_fit_failure(HEAD, OFFSETS, 0, 25000)
    assert head_quality(angles, offsets)["category"] == "mostly_failed"


def test_genuine_fast_head_turn_is_not_flagged():
    angles = HEAD.copy()
    angles[10000:10030, 2] += np.linspace(0, 200, 30)  # 400 deg/s turn
    angles[10030:, 2] += 200
    q = head_quality(angles, OFFSETS)
    assert q["category"] == "clean" and q["flip_events"] == 0


def test_convention_scan_identifies_the_order_up_to_reversal():
    scan = convention_scan(with_branch_flip(HEAD, 6000, 9000))
    assert scan["xyz"] == 0 and scan["zyx"] == 0  # the authors' order and its reverse
    assert all(scan[o] > 0 for o in ("xzy", "yxz", "yzx", "zxy"))


# ----------------------------------------------------------------------------------------------
# A6b: the authors' detector


@pytest.mark.parametrize("threshold", [2.0, 5.0])
@pytest.mark.parametrize("shift", [0, 1])
def test_fast_detector_equals_the_literal_reproduction(threshold, shift):
    for seed in range(8):
        x = np.cumsum(np.random.default_rng(seed).normal(0, 1.5, 700))
        if seed == 7:
            x[300:310] = np.nan
        assert np.array_equal(detect(x, threshold, shift), detect_reference(x, threshold, shift))


def test_author_shift_marks_every_episode_one_frame_late():
    x = HEAD[:, 1]
    late, exact = detect(x, 2.0, 1), detect(x, 2.0, 0)
    assert np.array_equal(late[1:], exact[:-1])
    assert len(_runs(late)) == len(_runs(exact)) == 60


def test_detection_depends_on_turning_point_sharpness_and_threshold():
    # A turning point is 'extreme' only if its 5-frame range, 2 x slope, exceeds the threshold.
    shallow = noisy(gesture_wave(9.0, 12, 2))  # slope 1.5 deg/frame
    steep = noisy(gesture_wave(24.0, 12, 2))  # slope 4 deg/frame
    sine = noisy(gesture_wave(6.0, 12, 2, shape="sine"))  # smooth 6 degree, 2.5 Hz nod
    assert len(_runs(detect(shallow, 2.0))) == 1 and len(_runs(detect(shallow, 5.0))) == 0
    assert len(_runs(detect(steep, 2.0))) == 1 and len(_runs(detect(steep, 5.0))) == 1
    assert len(_runs(detect(sine, 2.0))) == 0  # smooth peaks look 'stable': not detected


def test_agreement_metrics():
    same = agreement(NOD_LABELS, NOD_LABELS)
    assert same["kappa"] == 1.0 and same["episode_f1"] == 1.0
    moved = agreement(NOD_LABELS, shift_labels(NOD_LABELS, 1 / FPS))
    assert moved["kappa"] < 1.0 and moved["episode_f1"] == 1.0


@pytest.mark.parametrize(("threshold", "shift"), [(2.0, 1), (2.0, 0), (5.0, 1), (5.0, 0)])
def test_a6b_identifies_the_threshold_and_shift_that_made_the_labels(threshold, shift):
    labels = detect(HEAD[:, 1], threshold, shift)
    result = assess_gesture(labels, HEAD, OFFSETS, "nodding")["a6b"]
    assert result["best"] in {
        f"raw_thr{threshold:g}_shift{shift}",
        f"repaired_thr{threshold:g}_shift{shift}",
    }
    assert result["configurations"][f"raw_thr{threshold:g}_shift{shift}"]["kappa"] == 1.0


def test_a6b_reveals_episodes_created_by_branch_flips():
    # A flip edge in a quiet stretch can look like two extremes 180 degrees apart: whether it
    # does depends on the noise at the edge, so check ten flip positions.
    rng = np.random.default_rng(0)
    spurious = 0
    for start in rng.integers(1000, 30000, 10):
        flipped = with_branch_flip(HEAD, start, start + 2000)
        repaired = head_quality(flipped, OFFSETS)["canonical"][:, 1]
        assert np.array_equal(detect(repaired, 2.0, 1), NOD_LABELS)
        spurious += len(_runs(detect(flipped[:, 1], 2.0, 1))) - 60
    assert spurious > 0


# ----------------------------------------------------------------------------------------------
# A6a: label vs head-motion lag


def test_aligned_labels_are_verified_and_consistent_with_the_predicted_shift():
    result = assess_gesture(NOD_LABELS, HEAD, OFFSETS, "nodding")["a6a"]
    verdict = result["verdict"]
    assert verdict["status"] == "verified" and result["sensitive_to_1s"] is True
    assert verdict["consistent_with_predicted_shift"]


@pytest.mark.parametrize(("gesture", "column"), [("nodding", 1), ("headshaking", 2)])
def test_the_author_shift_moves_the_measured_lag_by_exactly_one_frame(gesture, column):
    def lag(shift):
        labels = detect(HEAD[:, column], 2.0, shift)
        return assess_gesture(labels, HEAD, OFFSETS, gesture)["a6a"]["verdict"]["lag_frames"]

    assert lag(1) - lag(0) == 1
    assert abs(lag(0)) <= 1  # the shape-dependent bias of the estimator


@pytest.mark.parametrize("offset_s", [0.2, 1.0, 13.5])
def test_offsets_warn_and_never_exclude(offset_s):
    labels = shift_labels(NOD_LABELS, offset_s)
    verdict = assess_gesture(labels, HEAD, OFFSETS, "nodding")["a6a"]["verdict"]
    assert verdict["status"] == "warning"
    assert verdict["lag_s"] == pytest.approx(offset_s, abs=2.5 / FPS)


def test_a_lag_change_between_thirds_warns():
    labels = NOD_LABELS.copy()
    half = len(labels) // 2
    labels[half:] = shift_labels(NOD_LABELS, 0.5)[half:]  # labels 0.5 s late after a cut
    verdict = assess_gesture(labels, HEAD, OFFSETS, "nodding")["a6a"]["verdict"]
    assert verdict["status"] == "warning"
    # The estimator's +-1 frame shape bias differs between thirds, hence the wider tolerance.
    assert abs(verdict["thirds_change_s"]) == pytest.approx(0.5, abs=0.1)


def test_fit_failures_are_masked_out_of_the_lag():
    angles, offsets = with_fit_failure(with_branch_flip(HEAD, 6000, 9000), OFFSETS, 30000, 30600)
    verdict = assess_gesture(NOD_LABELS, angles, offsets, "nodding")["a6a"]["verdict"]
    assert verdict["status"] == "verified"


def test_too_few_episodes_is_untestable():
    labels = NOD_LABELS.copy()
    for start, end in _runs(labels)[5:]:
        labels[start:end] = 0
    assert assess_gesture(labels, HEAD, OFFSETS, "nodding")["a6a"]["verdict"]["status"] == (
        "untestable"
    )


def test_labels_from_another_recording_are_not_verified():
    other, _ = simulate_head(600.0, seed=9)
    labels = detect(other[:, 1], 2.0, 1)
    status = assess_gesture(labels, HEAD, OFFSETS, "nodding")["a6a"]["verdict"]["status"]
    assert status in {"inconclusive", "warning"}


def test_an_insensitive_recording_is_inconclusive():
    lags = {
        "whole": {"clear": True, "lag_s": 0.017},
        "first_third": {"clear": True, "lag_s": 0.017},
        "last_third": {"clear": True, "lag_s": 0.017},
    }
    assert a6a_verdict(lags, 50, 600.0, sensitive=False)["status"] == "inconclusive"
    assert a6a_verdict(lags, 50, 600.0, sensitive=True)["status"] == "verified"


def test_negative_control_rule():
    assert negative_control_discriminates([]) is None
    assert negative_control_discriminates(["inconclusive", "warning"]) is True
    assert negative_control_discriminates(["inconclusive", "verified"]) is False


# ----------------------------------------------------------------------------------------------
# A6c: exploratory gaze vs head coupling


@pytest.mark.parametrize("lag_s", [0.0, 0.5])
def test_gaze_head_coupling_recovers_a_known_lag(lag_s):
    out = gaze_head_coupling(vor_gaze(HEAD, lag_s), HEAD)
    for variant in ("geodesic", "component_norm"):
        assert out[variant]["clear"] and out[variant]["lag_s"] == pytest.approx(lag_s, abs=1 / FPS)


def test_gaze_head_coupling_does_not_depend_on_the_gaze_column_order():
    gaze = vor_gaze(HEAD)
    assert gaze_head_coupling(gaze, HEAD) == gaze_head_coupling(gaze[:, ::-1], HEAD)


def test_gaze_head_coupling_survives_branch_flips():
    out = gaze_head_coupling(vor_gaze(HEAD), with_branch_flip(HEAD, 6000, 9000))
    assert out["geodesic"]["lag_s"] == 0.0 and out["geodesic"]["clear"]


# ----------------------------------------------------------------------------------------------
# E7 negative control: another recording's labels against this recording's head motion


def synthetic_recordings(gesture_col=1, duplicate_head=False):
    """Three sessions, two slots each; every recording has its own head and its own labels."""
    keys = [("S_A", "PC_1"), ("S_A", "PC_2"), ("S_B", "PC_1"), ("S_B", "PC_2"), ("S_C", "PC_1")]
    recordings = {}
    for i, key in enumerate(keys):
        angles, offsets = simulate_head(600.0 - 30 * i, seed=10 + i)  # unequal lengths
        recordings[key] = (detect(angles[:, gesture_col], 2.0, 1), angles, offsets)
    if duplicate_head:
        # Like A5's byte-identical gaze copies: S_B PC_1 holds a copy of S_A PC_1's head file
        # and labels made from it.
        recordings[("S_B", "PC_1")] = recordings[("S_A", "PC_1")]
    return recordings


def test_control_pairs_never_use_the_same_recording_or_session():
    keys = [("S_A", "PC_1"), ("S_A", "PC_2"), ("S_A", "PC_3"), ("S_B", "PC_1")]
    pairs = a6.negative_control_pairs(keys)
    assert [head for head, _ in pairs] == sorted(keys)  # every recording is tested once
    assert all(head[0] != donor[0] for head, donor in pairs)
    assert pairs == a6.negative_control_pairs(list(reversed(keys)))  # deterministic


def test_control_needs_two_sessions():
    with pytest.raises(ValueError, match="two sessions"):
        a6.negative_control_pairs([("S_A", "PC_1"), ("S_A", "PC_2")])


@pytest.mark.parametrize(("gesture", "column"), [("nodding", 1), ("headshaking", 2)])
def test_negative_control_discriminates_while_matched_labels_verify(gesture, column):
    result = a6.negative_control(synthetic_recordings(column), gesture)
    assert set(result["matched"].values()) == {"verified"}  # positive: own labels align
    assert len(result["controls"]) == 5
    assert "verified" not in result["controls"].values()  # negative: donor labels do not
    assert result["discriminates"] is True


def test_negative_control_fails_when_a_donor_shares_the_head_data():
    # The control must be able to fail: a duplicated file makes donor labels truly aligned.
    result = a6.negative_control(synthetic_recordings(duplicate_head=True), "nodding")
    assert "verified" in result["controls"].values()
    assert result["discriminates"] is False


@pytest.mark.parametrize(("gesture", "column"), [("nodding", 1), ("headshaking", 2)])
def test_unrelated_labels_never_give_a_false_verified_alignment(gesture, column):
    for seed in range(12):
        angles, offsets = simulate_head(600.0, seed=100 + seed)
        donor, _ = simulate_head(600.0, seed=200 + seed)
        labels = detect(donor[:, column], 2.0, 1)
        verdict = a6.a6a(labels, angles, offsets, gesture)["a6a"]["verdict"]
        assert verdict["status"] != "verified", seed


def test_a6a_alone_equals_the_a6a_part_of_assess_gesture():
    alone = a6.a6a(NOD_LABELS, HEAD, OFFSETS, "nodding")
    full = assess_gesture(NOD_LABELS, HEAD, OFFSETS, "nodding")
    assert alone["a6a"] == full["a6a"] and alone["quality"] == full["quality"]
