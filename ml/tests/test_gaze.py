
import numpy as np
import pytest

from mba_ml.features.eye.gaze import (
    axis_invariant_features,
    clean_gaze,
    gaze_validity_mask,
    load_gaze,
    validate_gaze,
)


def test_load_gaze_reads_two_columns(tmp_path):
    path = tmp_path / "gaze.txt"
    np.savetxt(path, [[1.0, 2.0], [3.0, 4.0]])

    result = load_gaze(path)

    assert result.shape == (2, 2)
    np.testing.assert_array_equal(result, [[1.0, 2.0], [3.0, 4.0]])


def test_load_gaze_rejects_wrong_column_count(tmp_path):
    path = tmp_path / "gaze.txt"
    np.savetxt(path, [[1.0, 2.0, 3.0]])

    with pytest.raises(ValueError):
        load_gaze(path)


def test_validate_gaze_rejects_wrong_shape():
    with pytest.raises(ValueError):
        validate_gaze(np.array([1.0, 2.0, 3.0]))


def test_validity_mask_detects_nan():
    gaze = np.array([[1.0, 2.0], [np.nan, 3.0], [4.0, 5.0]])

    assert gaze_validity_mask(gaze).tolist() == [True, False, True]


def test_clean_gaze_preserves_missing_values():
    gaze = np.array([[1.0, 2.0], [np.nan, 3.0], [2.0, 3.0]])

    cleaned, mask = clean_gaze(gaze)

    assert mask.tolist() == [True, False, True]
    assert np.isnan(cleaned[1]).all()
    np.testing.assert_array_equal(cleaned[2], [2.0, 3.0])


def test_clean_gaze_masks_impossible_velocity():
    gaze = np.array([[0.0, 0.0], [100.0, 0.0], [100.1, 0.0]])

    cleaned, mask = clean_gaze(gaze)

    assert mask.tolist() == [False, False, True]
    assert np.isnan(cleaned[0]).all()
    assert np.isnan(cleaned[1]).all()
    assert np.allclose(cleaned[2], [100.1, 0.0])


def test_clean_gaze_does_not_modify_input():
    gaze = np.array([[1.0, 2.0], [np.nan, 3.0], [4.0, 5.0]])
    original = gaze.copy()

    clean_gaze(gaze)

    np.testing.assert_equal(gaze, original)


def test_axis_invariant_features_ignore_column_order():
    gaze = np.array([[1.0, 2.0], [2.0, 4.0], [4.0, 5.0]])

    first = axis_invariant_features(gaze)
    second = axis_invariant_features(gaze[:, ::-1])

    assert first == pytest.approx(second)


def test_axis_invariant_features_handle_all_missing_data():
    gaze = np.full((5, 2), np.nan)

    features = axis_invariant_features(gaze)

    assert features["valid_fraction"] == 0.0
    assert np.isnan(features["mean_speed_deg_s"])


def test_invalid_processing_parameters():
    gaze = np.array([[1.0, 2.0], [2.0, 3.0]])

    with pytest.raises(ValueError):
        clean_gaze(gaze, fps=0)

    with pytest.raises(ValueError):
        axis_invariant_features(gaze, fps=0)
