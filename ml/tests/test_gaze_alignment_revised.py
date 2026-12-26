"""A5-R (revised, post-hoc proposal) on synthetic recordings. No real data is read."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from mba_ml.data import gaze_alignment as a5
from mba_ml.data import gaze_alignment_revised as a5r
from mba_ml.data.gaze_alignment_revised import (
    _independent,
    assess,
    corroborated_discordance,
    criteria_fingerprint,
    recording_status,
    scenarios,
    verdict,
)

_spec = importlib.util.spec_from_file_location(
    "a5_test_helpers", Path(__file__).with_name("test_gaze_alignment.py")
)
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
make_dataset = _helpers.make_dataset  # synthetic dataset shared with the A5 tests

# ----------------------------------------------------------------------------------------------
# Pre-registration


def test_revised_criteria_are_pinned_and_a5_is_untouched():
    assert criteria_fingerprint() == (
        "1a902098399c81f775422a0976ddc54733de2cc77657cb4bfe0e74fbe0377041"
    )
    # The original A5 criteria and the protocol limits are unchanged.
    assert a5.criteria_fingerprint() == a5r.A5_CRITERIA_SHA256
    assert (a5r.WARN_S, a5r.EXCLUDE_S) == (0.1, 0.5)
    assert a5r.CLEAR_MIN_RATIO == a5.CLEAR_MIN_RATIO and a5r.SEARCH_S == a5.SEARCH_S
    assert a5r.NEGATIVE_CONTROLS == ("02-11-2022_S2",)
    assert a5r.REVIEW_STATUS.startswith("proposed")


def test_the_three_a5_exclusions_are_retained():
    assert set(a5r.A5_EXCLUSIONS_RETAINED) == {
        ("03-11-2022_S1", "PC_1"),
        ("03-11-2022_S1", "PC_3"),
        ("03-11-2022_S2", "PC_1"),
    }
    for status in ("verified", "warning", "inconclusive", "untestable"):
        assert recording_status("verified", status, "consistent", a5_retained=True) == "exclude"


def test_real_data_run_is_refused_without_recorded_review():
    with pytest.raises(SystemExit, match="pending independent review"):
        a5r.main([])


# ----------------------------------------------------------------------------------------------
# Synthetic scenarios (seed 0): true alignment, offsets, drift, cuts, weak labels, noisy windows

SCENARIOS = scenarios(900.0, seed=0)


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_scenario_outcome(name):
    gaze, labels, expected = SCENARIOS[name]
    assert assess(gaze, labels)["verdict"]["status"] in expected


@pytest.mark.parametrize("name", ["stray_window_balanced", "noisy_windows"])
def test_a_single_bad_window_no_longer_excludes_an_aligned_recording(name):
    # A5 excludes some of these aligned recordings because of one window; A5-R excludes none.
    runs = [scenarios(900.0, seed)[name] for seed in range(3)]
    assert any(a5r.a5_verdict(g, lab) == "exclude" for g, lab, _ in runs)
    assert all(assess(g, lab)["verdict"]["status"] != "exclude" for g, lab, _ in runs)


def test_aligned_recordings_are_sensitive_to_an_injected_offset():
    gaze, labels, _ = SCENARIOS["aligned"]
    assert assess(gaze, labels)["sensitive_to_1s"] is True
    gaze, labels, _ = SCENARIOS["weak_labels"]
    assert assess(gaze, labels)["sensitive_to_1s"] is None


def test_unbalanced_labels_are_untestable_not_unverified_and_never_verified():
    gaze, labels, _ = SCENARIOS["weak_labels"]
    v = assess(gaze, labels)["verdict"]
    assert v["status"] == "untestable"
    assert recording_status("verified", v["status"], "consistent", a5_retained=False) != "verified"


# ----------------------------------------------------------------------------------------------
# Aggregation rules on constructed evidence


def window(start, lag, ratio=2.0, length=240):
    return {
        "start_s": float(start),
        "end_s": float(start + length),
        "lag_s": lag,
        "ratio": ratio,
        "clear": lag is not None,
        "scorable": True,
    }


def evidence(lags, whole=0.0, ratios=None, thirds=(0.0, 0.0)):
    ratios = ratios or [2.0] * len(lags)
    wins = [window(120 * i, lag, r) for i, (lag, r) in enumerate(zip(lags, ratios, strict=True))]
    third = [{"lag_s": t, "clear": t is not None, "scorable": True} for t in thirds]
    return {
        "common_frames": round((120 * len(lags) + 120) * a5r.FPS),
        "window_frames": 240 * a5r.FPS,
        "whole": {"lag_s": whole, "clear": whole is not None, "ratio": 5.0, "scorable": True},
        "first_third": third[0],
        "last_third": third[1],
        "windows": wins,
    }


def test_independent_counts_non_overlapping_windows():
    wins = [window(0, 0), window(120, 0), window(240, 0), window(360, 0)]
    assert _independent(wins) == 2  # 0-240 and 240-480
    assert _independent(wins[:2]) == 1


def test_one_weak_discordant_window_does_not_decide():
    v = verdict(evidence([0.0, 0.0, 41.0, 0.0, 0.0, 0.0], ratios=[2, 2, 1.7, 2, 2, 2]))
    assert v["status"] == "verified" and v["discordant_windows"] == 1


def test_one_strong_discordant_window_blocks_verification_but_does_not_exclude():
    v = verdict(evidence([0.0, 0.0, 41.0, 0.0, 0.0, 0.0], ratios=[2, 2, 4.0, 2, 2, 2]))
    assert v["status"] == "inconclusive"


def test_two_overlapping_discordant_windows_are_not_corroboration():
    assert corroborated_discordance([window(120, 41.0), window(240, 41.0)]) is None
    v = verdict(evidence([0.0, 41.0, 41.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert v["status"] != "exclude"


def test_independent_agreeing_discordant_windows_exclude():
    v = verdict(evidence([0.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0], thirds=(0.0, -1.0)))
    assert v["status"] == "exclude"
    assert v["corroborated_discordance"]["lag_s"] == -1.0


def test_whole_file_offset_needs_window_support():
    assert verdict(evidence([2.0, 2.0, 2.0, 2.0], whole=2.0))["status"] == "exclude"
    v = verdict(evidence([None, None, 0.0, None], whole=2.0))
    assert v["status"] == "inconclusive"


def test_untestable_inconclusive_and_insensitive():
    sparse = evidence([0.0, 0.0])
    sparse["windows"][1]["scorable"] = False
    assert verdict(sparse)["status"] == "untestable"
    assert verdict(evidence([0.0, 0.0, 0.0, 0.0], whole=None))["status"] == "inconclusive"
    assert verdict(evidence([0.0, 0.0, None, None]))["status"] == "inconclusive"  # 2 overlap
    assert verdict(evidence([0.0] * 4), sensitive=False)["status"] == "inconclusive"
    assert verdict(evidence([0.0] * 4), sensitive=True)["status"] == "verified"
    assert verdict(evidence([0.2] * 4, whole=0.2))["status"] == "warning"


@pytest.mark.parametrize(
    ("a5r_status", "a5b", "expected"),
    [
        ("verified", "consistent", "verified"),
        ("verified", "uninformative", "verified"),
        ("verified", "contradicts", "exclude"),
        ("warning", "consistent", "warning"),
        ("inconclusive", "consistent", "inconclusive"),
        ("untestable", "consistent", "untestable"),
        ("exclude", "consistent", "exclude"),
    ],
)
def test_recording_status(a5r_status, a5b, expected):
    assert recording_status("verified", a5r_status, a5b, a5_retained=False) == expected
    assert recording_status("slot_offset", a5r_status, a5b, a5_retained=False) == "not_eligible"


# ----------------------------------------------------------------------------------------------
# End to end on a synthetic dataset (helpers shared with the A5 tests)


def test_audit_end_to_end_with_negative_control(tmp_path):
    _, a4 = make_dataset(tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    report = a5r.audit(tmp_path, a4, controls=("01-05-2022_S1",))
    json.dumps(report, allow_nan=False)
    assert report["negative_control"]["discriminates"] is True
    control = report["sessions"]["01-05-2022_S1"]["recordings"]
    assert "verified" not in {r["status"] for r in control.values()}
    good = report["sessions"]["01-01-2022_S1"]["recordings"]
    assert {r["status"] for r in good.values()} == {"verified"}
    late = report["sessions"]["01-04-2022_S1"]["recordings"]  # 3 s gaze lead
    assert {r["status"] for r in late.values()} == {"exclude"}
    assert "recordings" not in report["sessions"]["01-09-2022_S1"]
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_a_control_that_verifies_blocks_every_verification(tmp_path):
    _, a4 = make_dataset(tmp_path, control_gaze_is_wrong=False)
    report = a5r.audit(tmp_path, a4, controls=("01-05-2022_S1",))
    assert report["negative_control"]["discriminates"] is False
    statuses = {
        r["status"] for s in report["sessions"].values() for r in s.get("recordings", {}).values()
    }
    assert "verified" not in statuses


def test_power_study_runs_on_synthetic_data_only():
    table = a5r.power_study(seeds=range(1), seconds=300.0)
    assert set(table) == set(scenarios(300.0, 0))
    assert all(sum(row["a5r"].values()) == 1 for row in table.values())
    assert np.isclose(sum(sum(r["a5"].values()) for r in table.values()), len(table))
