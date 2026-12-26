
import numpy as np
import pytest

from mba_ml.features.eye.matlab_gaze import (
    apply_consecutive_gap_rules,
    detect_zscore_outliers,
    interpolate_gaze_pchip,
    preprocess_gaze_matlab,
)


def test_zscore_detects_clear_outlier():
    data = np.column_stack(
        (
            np.full(100, 10.0),
            np.full(100, 20.0),
        )
    )
    data[50] = [1000.0, 1000.0]

    outliers = detect_zscore_outliers(
        data,
        window_radius=10,
        z_threshold=10.0,
    )

    assert outliers[50]
    assert outliers.sum() == 1


def test_zscore_handles_constant_data():
    data = np.full((20, 2), 10.0)

    outliers = detect_zscore_outliers(data)

    assert not np.any(outliers)


def test_zscore_rejects_invalid_parameters():
    data = np.ones((10, 2))

    with pytest.raises(ValueError):
        detect_zscore_outliers(data, window_radius=0)

    with pytest.raises(ValueError):
        detect_zscore_outliers(data, z_threshold=0)


def test_consecutive_gap_rules_fill_single_frame_gap():
    data = np.array(
        [
            [1.0, 2.0],
            [np.nan, np.nan],
            [3.0, 4.0],
        ]
    )

    result = apply_consecutive_gap_rules(data)

    assert np.isnan(result[1]).all()


def test_consecutive_gap_rules_mark_two_frame_gap():
    data = np.array(
        [
            [1.0, 2.0],
            [np.nan, np.nan],
            [np.nan, np.nan],
            [4.0, 5.0],
        ]
    )

    result = apply_consecutive_gap_rules(data)

    assert np.isnan(result[1:3]).all()


def test_pchip_interpolates_missing_values():
    data = np.array(
        [
            [0.0, 0.0],
            [1.0, 2.0],
            [np.nan, np.nan],
            [3.0, 6.0],
            [4.0, 8.0],
        ]
    )

    result = interpolate_gaze_pchip(data)

    assert np.isfinite(result).all()
    assert result[2, 0] == pytest.approx(2.0)
    assert result[2, 1] == pytest.approx(4.0)


def test_pchip_does_not_modify_input():
    data = np.array(
        [
            [1.0, 2.0],
            [np.nan, np.nan],
            [3.0, 4.0],
        ]
    )
    original = data.copy()

    interpolate_gaze_pchip(data)

    np.testing.assert_equal(data, original)


def test_preprocessing_preserves_missing_mask():
    data = np.array(
        [
            [1.0, 2.0],
            [np.nan, np.nan],
            [3.0, 4.0],
            [4.0, 5.0],
        ]
    )

    processed, missing_mask = preprocess_gaze_matlab(
        data,
        window_radius=2,
        interpolate=True,
    )

    assert missing_mask[1]
    assert processed.shape == data.shape
    assert np.isfinite(processed).all()


def test_preprocessing_preserves_valid_zero_angles():
    data = np.array(
        [
            [1.0, 2.0],
            [0.0, 0.0],
            [3.0, 4.0],
            [4.0, 5.0],
        ]
    )

    processed, missing_mask = preprocess_gaze_matlab(
        data,
        window_radius=2,
        interpolate=True,
    )

    assert not missing_mask[1]
    np.testing.assert_array_equal(processed[1], [0.0, 0.0])


def test_preprocessing_does_not_modify_input():
    data = np.array(
        [
            [1.0, 2.0],
            [np.nan, np.nan],
            [3.0, 4.0],
            [4.0, 5.0],
        ]
    )
    original = data.copy()

    preprocess_gaze_matlab(data)

    np.testing.assert_equal(data, original)


def test_pchip_handles_all_missing_data():
    data = np.full((5, 2), np.nan)

    result = interpolate_gaze_pchip(data)

    assert np.isnan(result).all()
