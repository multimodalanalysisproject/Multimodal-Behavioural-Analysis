"""Causal gaze features, including the future-gaze leakage test of MODEL_EVALUATION_PLAN.md 6.1."""

import numpy as np
import pandas as pd
import pytest

from mba_ml.features.eye import causal_gaze
from mba_ml.features.eye.causal_gaze import (
    CausalGazeConfig,
    backward_velocity,
    causal_gaze_features,
    causal_validity_mask,
    ivt_events,
    trailing_count,
    trailing_stats,
)

ORDERS = ("pitch_yaw", "yaw_pitch", "unresolved")


def recording(n=600, seed=0):
    """Smooth gaze with missing runs and one spike."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)[:, None]
    data = 10 * np.sin(t / 40 + np.array([0.0, 1.0])) + rng.normal(0, 0.2, (n, 2))
    data[:4] = np.nan
    data[100:130] = np.nan
    data[300, 0] = np.nan
    data[400] = [80.0, -80.0]
    return data


def config(order="pitch_yaw", **kwargs):
    return CausalGazeConfig(column_order=order, **{"windows_s": (0.1, 0.5), **kwargs})


# ------------------------------------------------------------------ future leakage

FUTURE_CHANGES = {
    "missing": lambda future, rng: np.full_like(future, np.nan),
    "zeros": lambda future, rng: np.zeros_like(future),
    "noise": lambda future, rng: rng.normal(0, 30, future.shape),
    "scaled": lambda future, rng: future * 1e6,
    "infinite": lambda future, rng: np.full_like(future, np.inf),
    "cut": lambda future, rng: future[:0],
}


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("change", FUTURE_CHANGES)
@pytest.mark.parametrize("t0", [0, 3, 50, 110, 299, 399, 400, 598])
def test_future_samples_do_not_change_past_features(order, change, t0):
    data = recording()
    changed_future = FUTURE_CHANGES[change](data[t0 + 1 :], np.random.default_rng(1))
    changed = np.concatenate((data[: t0 + 1], changed_future))

    before = causal_gaze_features(data, config(order)).iloc[: t0 + 1]
    after = causal_gaze_features(changed, config(order)).iloc[: t0 + 1]

    pd.testing.assert_frame_equal(before, after, check_exact=True)


def test_features_match_sample_by_sample_processing():
    data = recording()[:150]
    full = causal_gaze_features(data, config())
    online = pd.concat(
        [causal_gaze_features(data[: t + 1], config()).iloc[[-1]] for t in range(len(data))],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(full, online.set_axis(full.index), check_exact=True)


def test_future_jump_does_not_invalidate_the_current_sample():
    data = np.zeros((10, 2))
    data[5:] = 90.0
    assert causal_validity_mask(data).tolist() == [True] * 5 + [False] + [True] * 4


def test_control_past_samples_do_change_features():
    data = recording()
    changed = data.copy()
    changed[195] += 1.0
    before = causal_gaze_features(data, config()).iloc[200]
    after = causal_gaze_features(changed, config()).iloc[200]
    for name in ("pitch_mean_0.1s", "yaw_std_0.1s", "speed_mean_0.1s", "dispersion_0.5s"):
        assert before[name] != after[name]


def test_samples_older_than_the_window_have_no_effect():
    data = recording()
    changed = data.copy()
    changed[:150] = 1e9
    before = causal_gaze_features(data, config()).iloc[200:]
    after = causal_gaze_features(changed, config()).iloc[200:]
    pd.testing.assert_frame_equal(before, after, check_exact=True)


# ------------------------------------------------------------------ feature values


def test_backward_velocity_uses_60_hz_and_the_previous_sample():
    np.testing.assert_allclose(backward_velocity(np.array([1.0, 2.0, 4.0])), [np.nan, 60.0, 120.0])


def test_pitch_yaw_velocity_and_speed():
    data = np.array([[0.0, 0.0], [3.0, 4.0], [3.0, 4.0]])
    result = causal_gaze_features(data, config())
    np.testing.assert_array_equal(result["pitch"], [0.0, 3.0, 3.0])
    np.testing.assert_array_equal(result["yaw"], [0.0, 4.0, 4.0])
    np.testing.assert_allclose(result["pitch_velocity"], [np.nan, 180.0, 0.0])
    np.testing.assert_allclose(result["yaw_velocity"], [np.nan, 240.0, 0.0])
    np.testing.assert_allclose(result["speed"], [np.nan, 300.0, 0.0])


@pytest.mark.parametrize("window", [2, 7, 60])
def test_trailing_stats_match_a_direct_calculation(window):
    values = recording()[:, 0]
    mean, std, count = trailing_stats(values, window)
    for t in range(len(values)):
        past = values[max(0, t - window + 1) : t + 1]
        past = past[np.isfinite(past)]
        assert count[t] == len(past)
        if len(past) < 2:
            assert np.isnan(mean[t]) and np.isnan(std[t])
        else:
            assert mean[t] == pytest.approx(np.mean(past))
            assert std[t] == pytest.approx(np.std(past, ddof=1))


def test_trailing_stats_do_not_depend_on_chunk_size(monkeypatch):
    values = recording()[:, 0]
    expected = trailing_stats(values, 30)
    monkeypatch.setattr(causal_gaze, "_CHUNK_ROWS", 7)
    for a, b in zip(trailing_stats(values, 30), expected, strict=True):
        np.testing.assert_array_equal(a, b)


def test_window_sizes_set_the_columns_and_lengths():
    result = causal_gaze_features(np.ones((300, 2)), config(windows_s=(0.25, 2.0)))
    assert result["valid_fraction_0.25s"].iloc[[0, 14]].tolist() == [1 / 15, 1.0]
    assert result["valid_fraction_2s"].iloc[[0, 59, 119]].tolist() == [1 / 120, 0.5, 1.0]
    assert not any(c.endswith("_0.5s") for c in result)


# ------------------------------------------------------------------ missing data


def test_missing_samples_are_never_filled():
    data = recording()
    result = causal_gaze_features(data, config())
    missing = ~np.isfinite(data).all(axis=1)
    assert not result["valid"][missing].any()
    for name in ("pitch", "yaw", "pitch_velocity", "yaw_velocity", "speed"):
        assert result[name][missing].isna().all()
    # No velocity across a gap: the first valid sample after it has no valid predecessor.
    assert result["valid"][130]
    assert np.isnan(result["speed"][130]) and np.isfinite(result["speed"][131])
    # Valid samples keep their exact values.
    valid = result["valid"].to_numpy()
    np.testing.assert_array_equal(result.loc[valid, ["pitch", "yaw"]], data[valid])


def test_statistics_end_when_the_window_has_too_few_samples():
    result = causal_gaze_features(recording(), config())  # rows 100-129 missing, window 6 frames
    assert result["valid_fraction_0.1s"][100:107].tolist() == [
        5 / 6,
        4 / 6,
        3 / 6,
        2 / 6,
        1 / 6,
        0,
        0,
    ]
    assert result["pitch_mean_0.1s"][100:104].notna().all()
    assert result["pitch_mean_0.1s"][104:131].isna().all()


def test_zero_angles_are_valid():
    result = causal_gaze_features(np.zeros((10, 2)), config())
    assert result["valid"].all()
    assert (result["pitch"] == 0).all()


def test_spike_is_rejected():
    result = causal_gaze_features(recording(), config())
    assert result["valid"][398:403].tolist() == [True, True, False, False, True]
    assert result["pitch"].max() < 20


@pytest.mark.parametrize("data", [np.full((20, 2), np.nan), np.empty((0, 2)), np.ones((1, 2))])
def test_recordings_without_usable_data(data):
    result = causal_gaze_features(data, config())
    assert len(result) == len(data)
    assert result.filter(regex="_(mean|std)_|dispersion|speed").isna().all(axis=None)


def test_input_is_not_modified():
    data = recording()
    original = data.copy()
    causal_gaze_features(data, config())
    np.testing.assert_array_equal(data, original)


# ------------------------------------------------------------------ column order and settings


def test_column_order_has_no_default():
    with pytest.raises(TypeError):
        CausalGazeConfig()


def test_column_order_selects_the_axes():
    data = recording()
    a = causal_gaze_features(data, config("pitch_yaw"))
    b = causal_gaze_features(data[:, ::-1], config("yaw_pitch"))
    pd.testing.assert_frame_equal(a, b)


def test_unresolved_order_gives_only_swap_invariant_features():
    data = recording()
    result = causal_gaze_features(data, config("unresolved"))
    assert not any("pitch" in c or "yaw" in c for c in result)
    assert {"valid", "speed", "dispersion_0.5s", "valid_fraction_0.5s"} <= set(result)
    swapped = causal_gaze_features(data[:, ::-1], config("unresolved"))
    pd.testing.assert_frame_equal(result, swapped)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"order": "guess"},
        {"fps": 0},
        {"max_velocity_deg_s": 0.0},
        {"min_valid_samples": 1},
        {"windows_s": ()},
        {"windows_s": (0.0,)},
        {"windows_s": (-1.0,)},
        {"windows_s": (float("nan"),)},
        {"windows_s": (0.5, 0.501)},
    ],
)
def test_invalid_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        config(**kwargs)


def test_wrong_shape_is_rejected():
    with pytest.raises(ValueError, match="shape"):
        causal_gaze_features(np.ones((10, 3)), config())


# ------------------------------------------------------------------ I-VT fixations and shifts
# Expected rows are worked out by hand. Row k's speed spans rows k-1 -> k; row 0 has no speed.
# At 60 Hz, 6 slow intervals = 100 ms, so a fixation is confirmed at the 6th slow interval.

FAST, SLOW = 120.0, 0.0


def from_speeds(speeds, direction=(1.0, 0.0), fps=60):
    """Gaze whose row k is reached from row k-1 at speeds[k-1] deg/s along `direction`."""
    unit = np.asarray(direction, float) / np.hypot(*direction)
    steps = np.asarray(speeds, float)[:, None] / fps * unit
    return np.vstack((np.zeros((1, 2)), np.cumsum(steps, axis=0)))


def rows(result, column):
    return np.flatnonzero(result[column].to_numpy()).tolist()


def test_ivt_defaults_are_30_deg_s_and_100_ms():
    cfg = config()
    assert cfg.ivt_threshold_deg_s == 30.0 and cfg.min_fixation_s == 0.1
    assert cfg.min_fixation_frames == 6
    assert config(fps=30).min_fixation_frames == 3


def test_constant_gaze_is_one_fixation_confirmed_after_100_ms():
    result = causal_gaze_features(np.zeros((20, 2)), config())
    assert rows(result, "in_fixation") == list(range(6, 20))
    assert rows(result, "fixation_onset") == [6]
    assert rows(result, "shift_onset") == []


def test_minimum_fixation_duration_boundary():
    # rows 1-2 fast, 3-7 slow (5 = 83 ms), 8-9 fast, 10-15 slow (6 = 100 ms), 16 fast
    data = from_speeds([FAST] * 2 + [SLOW] * 5 + [FAST] * 2 + [SLOW] * 6 + [FAST])
    result = causal_gaze_features(data, config())
    assert rows(result, "fixation_onset") == [15]
    assert rows(result, "in_fixation") == [15]
    assert rows(result, "shift_onset") == [1, 8, 16]


def test_threshold_boundary_is_a_shift():
    exactly = causal_gaze_features(from_speeds([30.0] * 10), config())  # steps of 0.5 deg: exact
    np.testing.assert_array_equal(exactly["speed"][1:], 30.0)
    assert rows(exactly, "shift_onset") == [1] and rows(exactly, "in_fixation") == []
    below = causal_gaze_features(from_speeds([29.9] * 10), config())
    assert rows(below, "shift_onset") == [] and rows(below, "fixation_onset") == [6]


def test_known_event_counts_in_trailing_windows():
    # slow 1-10, fast 11-13, slow 14-23, fast 24, slow 25-34
    data = from_speeds([SLOW] * 10 + [FAST] * 3 + [SLOW] * 10 + [FAST] + [SLOW] * 10)
    result = causal_gaze_features(data, config())  # windows 0.1 s (6 rows), 0.5 s (30 rows)
    assert rows(result, "fixation_onset") == [6, 19, 30]
    assert rows(result, "shift_onset") == [11, 24]
    assert result["fixation_count_0.5s"][34] == 3 and result["shift_count_0.5s"][34] == 2
    assert result["fixation_count_0.1s"][34] == 1 and result["shift_count_0.1s"][34] == 0
    assert result["fixation_count_0.1s"][24] == 1 and result["shift_count_0.1s"][24] == 1
    assert result["shift_count_0.1s"][29] == 1 and result["shift_count_0.1s"][30] == 0  # 24 leaves
    assert result["fixation_count_0.5s"].tolist()[:7] == [0] * 6 + [1]


def test_a_missing_sample_ends_the_fixation_and_restarts_the_count():
    data = np.zeros((30, 2))
    data[10] = np.nan  # rows 10 and 11 have no speed
    result = causal_gaze_features(data, config())
    assert rows(result, "fixation_onset") == [6, 17]
    assert rows(result, "in_fixation") == list(range(6, 10)) + list(range(17, 30))


def test_a_fast_interval_after_a_gap_starts_a_shift():
    data = from_speeds([SLOW] * 6 + [FAST] * 2)  # rows 7-8 fast
    data[5] = np.nan  # rows 5 and 6 have no speed
    assert rows(causal_gaze_features(data, config()), "shift_onset") == [7]


def test_rejected_jumps_are_never_shifts():
    data = np.zeros((25, 2))
    data[10:] = 90.0  # 5400 deg/s: row 10 is rejected, row 11 has no valid predecessor
    result = causal_gaze_features(data, config())
    assert rows(result, "shift_onset") == []
    assert rows(result, "fixation_onset") == [6, 17]


@pytest.mark.parametrize("order", ORDERS)
def test_events_do_not_depend_on_the_column_order(order):
    data = from_speeds([SLOW] * 10 + [FAST] * 3 + [SLOW] * 10, direction=(0.6, 0.8))
    columns = [
        "in_fixation",
        "fixation_onset",
        "shift_onset",
        "fixation_count_0.5s",
        "shift_count_0.5s",
        "fixation_count_0.1s",
        "shift_count_0.1s",
    ]
    a = causal_gaze_features(data, config(order))[columns]
    b = causal_gaze_features(data[:, ::-1], config(order))[columns]
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert rows(a, "fixation_onset") == [6, 19] and rows(a, "shift_onset") == [11]


def test_events_use_no_future_samples():
    data = from_speeds([SLOW] * 10 + [FAST] * 3 + [SLOW] * 10)
    full = causal_gaze_features(data, config())
    for t in range(len(data)):
        part = causal_gaze_features(data[: t + 1], config()).iloc[-1]
        for name in ("in_fixation", "fixation_onset", "shift_onset", "fixation_count_0.5s"):
            assert part[name] == full[name][t]
    # Rows 1-5 of the first slow run are not relabelled once the fixation is confirmed at row 6.
    assert not full["in_fixation"][:6].any()


def test_ivt_events_on_a_speed_series():
    speed = np.array([np.nan, 0, 0, 40, 40, np.nan, 50, 0, 0, 0])
    events = ivt_events(speed, 30.0, 2)
    assert np.flatnonzero(events["shift_onset"]).tolist() == [3, 6]
    assert np.flatnonzero(events["fixation_onset"]).tolist() == [2, 8]
    assert np.flatnonzero(events["in_fixation"]).tolist() == [2, 8, 9]


@pytest.mark.parametrize("window", [1, 3, 7, 50])
def test_trailing_count_matches_a_direct_count(window):
    flags = np.random.default_rng(0).random(40) < 0.3
    expected = [flags[max(0, t - window + 1) : t + 1].sum() for t in range(len(flags))]
    assert trailing_count(flags, window).tolist() == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ivt_threshold_deg_s": 0.0},
        {"ivt_threshold_deg_s": -30.0},
        {"ivt_threshold_deg_s": 1000.0},  # must stay below the rejection limit
        {"ivt_threshold_deg_s": float("nan")},
        {"min_fixation_s": 0.0},
        {"min_fixation_s": 0.005},  # rounds to 0 frames at 60 Hz
        {"min_fixation_s": float("nan")},
    ],
)
def test_invalid_ivt_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        config(**kwargs)


def test_invalid_ivt_event_arguments_are_rejected():
    with pytest.raises(ValueError):
        ivt_events(np.zeros((3, 2)), 30.0, 6)
    with pytest.raises(ValueError):
        ivt_events(np.zeros(3), 0.0, 6)
    with pytest.raises(ValueError):
        trailing_count(np.zeros(3, bool), 0)
