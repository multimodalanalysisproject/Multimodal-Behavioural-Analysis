"""Gaze quality diagnostics on synthetic recordings with known faults."""

import json
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from mba_ml.data.multitpc import TurnOnsetConfig, turn_onset_windows
from mba_ml.features.eye import gaze_diagnostics as diagnostics
from mba_ml.features.eye import gaze_quality
from mba_ml.features.eye.causal_gaze import CausalGazeConfig, causal_gaze_features
from mba_ml.features.eye.gaze_diagnostics import (
    build_report,
    classify_jumps,
    context_quality,
    diagnose_recording,
    revisit_share,
    smooth_segment_mask,
    velocity_rejected,
)


def steady(n=1200, seed=0):
    return np.random.default_rng(seed).normal(0, 0.2, (n, 2))


def flickering(n=1200, start=600, stop=700):
    """Switches between two fixed positions on every frame, as in 03-11-2022 Session 1."""
    data = steady(n)
    data[start:stop:2] += [40.0, 15.0]
    return data


def kinds(data):
    return classify_jumps(data, velocity_rejected(data))["jumps_by_kind"]


def test_steady_gaze_has_no_jumps():
    data = steady()
    assert not velocity_rejected(data).any()
    assert sum(kinds(data).values()) == 0
    assert revisit_share(data, velocity_rejected(data)) is None


def test_spike_sustained_jump_step_and_flicker_are_told_apart():
    spike = steady()
    spike[300:302] += 40.0
    assert kinds(spike) == {"sustained": 0, "spike": 2, "step": 0, "flicker": 0}

    sustained = steady()
    sustained[300:] += 40.0
    assert kinds(sustained) == {"sustained": 1, "spike": 0, "step": 0, "flicker": 0}

    step = steady()
    step[300:] += 30.0
    step[302:] += 30.0
    assert kinds(step) == {"sustained": 0, "spike": 0, "step": 2, "flicker": 0}

    result = classify_jumps(flickering(), velocity_rejected(flickering()))
    assert result["jumps_by_kind"] == {"sustained": 0, "spike": 0, "step": 0, "flicker": 100}
    assert result["flicker_time_pct"] == pytest.approx(100 * 100 / 1200, abs=0.01)
    assert result["longest_flicker_s"] == pytest.approx(100 / 60, abs=0.01)


def test_jumps_far_apart_are_separate_events():
    data = steady()
    data[300:] += 40.0
    data[400:] -= 40.0
    assert kinds(data)["sustained"] == 2


def test_revisit_share_separates_flicker_from_new_positions():
    data = flickering()
    assert revisit_share(data, velocity_rejected(data)) > 0.95
    moving = steady()
    moving[300:] += 40.0
    assert revisit_share(moving, velocity_rejected(moving)) == 0.0


def test_missing_samples_are_not_counted_as_velocity_rejections():
    data = steady()
    data[300:330] = np.nan
    data[330:] += 40.0  # a jump across a gap has no measurable velocity
    result = diagnose_recording(data, np.zeros(len(data)))
    assert result["missing_rows"] == 30
    assert result["rejected_rows"] == 0


def test_smooth_segments_are_found_only_where_interpolated():
    data = steady()
    t = np.linspace(0, 1, 40)
    data[500:540] = np.column_stack((t**3, 2 * t**2))
    mask = smooth_segment_mask(data)
    assert mask[502:538].all()
    assert mask.sum() <= 44
    assert not smooth_segment_mask(data[:5]).any()


def test_context_quality_uses_only_the_four_seconds_before_each_point():
    # 18 eligible points: t0 = 600, 630, ..., 1110. Flicker covers frames 600-699, so a context
    # holds more than 12 bad frames (5% of 240) from t0 = 630 up to t0 = 900 (bad frames 661-699).
    result = context_quality(flickering(), np.zeros(1200))
    assert result["prediction_points"] == 18
    assert result["degraded_share"] == pytest.approx(10 / 18, abs=1e-4)
    assert result["usable_points"] == 8
    assert context_quality(steady(), np.zeros(1200))["degraded_share"] == 0.0


def test_context_quality_counts_lost_positive_points():
    state = np.zeros(1200)
    state[720:800] = 1
    clean, bad = context_quality(steady(), state), context_quality(flickering(), state)
    assert clean["positive_points"] == bad["positive_points"] == 2
    assert clean["usable_positive_points"] == 2
    assert bad["usable_positive_points"] == 0


def test_context_quality_reports_degraded_share_per_class():
    state = np.zeros(1200)
    state[720:800] = 1
    bad = context_quality(flickering(), state)
    assert bad["degraded_share_positive"] == 1.0
    assert bad["degraded_share_negative"] < 1.0
    clean = context_quality(steady(), state)
    assert clean["degraded_share_positive"] == clean["degraded_share_negative"] == 0.0
    assert context_quality(steady(), np.zeros(1200))["degraded_share_positive"] is None


@pytest.mark.parametrize(("missing", "degraded"), [(12, 0), (13, 8)])
def test_context_rule_allows_exactly_five_percent_and_matches_causal_valid_fraction(
    missing, degraded
):
    # 12 of 240 frames is exactly 5% and still usable. Points t0 = 720, 750, ..., 930 hold the gap.
    data = steady()
    data[700 : 700 + missing] = np.nan
    result = context_quality(data, np.zeros(1200))
    assert result["degraded_points"] == degraded

    # Model-side selection on the causal feature must make exactly the same decision.
    t0, _ = turn_onset_windows(np.zeros(1200), TurnOnsetConfig())
    features = causal_gaze_features(data, CausalGazeConfig(column_order="unresolved"))
    fraction = features[gaze_quality.VALID_FRACTION_COLUMN].to_numpy()[t0]
    usable = gaze_quality.usable_points(fraction)
    assert result["usable_points"] == usable.sum() == len(t0) - degraded
    assert (usable == (fraction >= 0.95)).all()


def test_context_rule_is_independent_of_recording_thresholds(monkeypatch):
    data, state = flickering(), np.zeros(1200)
    before = context_quality(data, state)
    monkeypatch.setattr(gaze_quality, "SUITABLE_MAX_DEGRADED", Fraction(9, 10))
    monkeypatch.setattr(gaze_quality, "QUESTIONABLE_MAX_DEGRADED", Fraction(95, 100))
    assert context_quality(data, state) == before
    assert diagnose_recording(data, state)["gaze_suitability"] == "suitable"


def test_unsuitable_recording_is_flagged_out_of_the_primary_comparison():
    # Flicker over most of the recording degrades more than half of the points.
    result = diagnose_recording(flickering(start=300, stop=1200), np.zeros(1200))
    assert result["gaze_suitability"] == "unsuitable"
    assert result["in_primary_comparison"] is False
    assert diagnose_recording(steady(), np.zeros(1200))["in_primary_comparison"] is True


def test_category_uses_exact_counts_not_the_rounded_share(monkeypatch):
    # 2001 of 20000 is 10.005%: rounded to four places it would read as 10% and pass.
    monkeypatch.setattr(
        diagnostics,
        "context_quality",
        lambda *_: {"prediction_points": 20000, "degraded_points": 2001, "degraded_share": 0.1},
    )
    assert diagnose_recording(steady(), np.zeros(1200))["gaze_suitability"] == "questionable"


def test_report_covers_every_file_and_leaves_the_data_unchanged(tmp_path):
    (tmp_path / "Gaze/01-28-2022").mkdir(parents=True)
    (tmp_path / "AudioGazeGBack").mkdir()
    for pc, data in ((1, steady()), (2, flickering())):
        name = f"Session_1_PC_{pc}_EyeTracker_data_gapfilled.txt"
        np.savetxt(tmp_path / "Gaze/01-28-2022" / name, data)
    pd.DataFrame({f"P{n} audio": np.zeros(1200, dtype=int) for n in (1, 2, 3)}).to_csv(
        tmp_path / "AudioGazeGBack/01-28-2022_Session_1_audio_gaze_gback.csv"
    )
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    report = build_report(tmp_path, {"01-28-2022_S1": 90})

    assert list(report["recordings"]) == ["01-28-2022_S1_PC_2", "01-28-2022_S1_PC_1"]
    assert report["recordings"]["01-28-2022_S1_PC_1"]["session_fails_length_check"] is True
    json.dumps(report, allow_nan=False)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_report_needs_gaze_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_report(tmp_path)
