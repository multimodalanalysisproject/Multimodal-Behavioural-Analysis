"""Batch gaze preprocessing, tested on small synthetic recordings (no real data needed)."""

import json

import numpy as np
import pytest

from mba_ml.features.eye import batch_gaze
from mba_ml.features.eye.batch_gaze import (
    GAPFILLED_SUFFIX,
    INPUT_SUBDIR,
    OUTPUT_SUBDIR,
    BatchSetupError,
    edge_gap_mask,
    expected_gapfilled_files,
    main,
    process_recording,
    run_batch,
    validate_output,
)
from mba_ml.features.eye.gaze import load_gaze
from mba_ml.features.eye.matlab_gaze import preprocess_gaze_matlab

A = f"01-28-2022/Session_1_PC_1{GAPFILLED_SUFFIX}"
B = f"01-28-2022/Session_1_PC_2{GAPFILLED_SUFFIX}"
C = f"03-04-2022/Session_1_PC_1{GAPFILLED_SUFFIX}"  # same file name as A, other date


def recording(seed=0, n=200):
    """Smooth gaze with a valid zero row, an interior gap and one clear outlier."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)[:, None]
    data = 5 * np.sin(t / 15 + np.array([0.0, 1.0])) + rng.normal(0, 0.1, (n, 2))
    data[20] = [0.0, 0.0]
    data[50:53] = np.nan
    data[120] = [500.0, -500.0]
    return data


def write(root, name, data):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, data, fmt="%.17g", newline="\r\n")  # CRLF, as in the real files
    return path


@pytest.fixture
def dirs(tmp_path):
    source, out = tmp_path / "source", tmp_path / "processed"
    for seed, name in enumerate((A, B, C)):
        write(source, name, recording(seed))
    return source, out


def snapshot(root):
    return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


# ------------------------------------------------------------------ batch processing


def test_official_inventory_has_57_files():
    names = expected_gapfilled_files()
    assert len(names) == 57
    assert not any(n.startswith("12-15-2021") for n in names)


def test_batch_keeps_dates_and_file_names(dirs):
    source, out = dirs
    summary = run_batch(source, out, expected={A, B, C})
    for folder in ("gaze", "missing_mask"):
        written = {
            p.relative_to(out / folder).as_posix() for p in (out / folder).rglob("*") if p.is_file()
        }
        assert written == {A, B, C}
    assert summary["status"] == "ok"
    assert [(f["date"], f["session"], f["participant_slot"]) for f in summary["files"]] == [
        ("01-28-2022", 1, 1),
        ("01-28-2022", 1, 2),
        ("03-04-2022", 1, 1),
    ]


def test_saved_outputs_match_the_existing_function(dirs):
    source, out = dirs
    run_batch(source, out, expected={A, B, C})
    for name in (A, B, C):
        processed, missing = preprocess_gaze_matlab(load_gaze(source / name))
        np.testing.assert_array_equal(load_gaze(out / "gaze" / name), processed)
        np.testing.assert_array_equal(np.loadtxt(out / "missing_mask" / name), missing)


def test_zeros_and_mask_survive_interpolation(dirs):
    source, out = dirs
    run_batch(source, out, expected={A, B, C})
    gaze = load_gaze(out / "gaze" / A)
    mask = np.loadtxt(out / "missing_mask" / A, dtype=int)
    np.testing.assert_array_equal(gaze[20], [0.0, 0.0])
    assert mask[20] == 0
    assert mask[50:53].all() and mask[120] == 1
    assert np.isfinite(gaze).all()  # gaps are filled, while the mask still marks them


def test_summary_counts_and_parameters(dirs):
    source, out = dirs
    returned = run_batch(source, out, expected={A, B, C}, window_radius=50, z_threshold=12.0)
    summary = json.loads((out / "summary.json").read_text())
    assert summary == returned
    assert summary["parameters"]["window_radius_frames"] == 50
    assert summary["parameters"]["z_threshold"] == 12.0
    assert summary["file_counts"]["found"] == summary["file_counts"]["processed"] == 3
    assert summary["files"][0]["rows"] == 200
    totals = summary["totals"]
    assert totals["rows"] == 600
    assert totals["input_missing_rows"] == 9
    assert totals["input_missing_values"] == 18
    assert totals["outlier_rows"] == 3
    assert totals["gap_rule_rows"] == 0
    assert totals["missing_mask_rows"] == totals["interpolated_rows"] == 12
    assert totals["input_zero_values"] == totals["preserved_zero_values"] == 6


def test_raw_files_are_not_modified(dirs):
    source, out = dirs
    before = snapshot(source)
    run_batch(source, out, expected={A, B, C})
    run_batch(source, out, expected={A, B, C}, overwrite=True)
    assert snapshot(source) == before


def test_duplicate_recordings_are_reported(dirs):
    source, out = dirs
    (source / C).write_bytes((source / A).read_bytes())
    assert run_batch(source, out, expected={A, B, C})["duplicate_inputs"] == [[A, C]]


# ------------------------------------------------------------------ output validation


def test_edge_gap_mask_selects_only_outer_runs():
    missing = np.array([1, 1, 0, 1, 0, 1], dtype=bool)
    np.testing.assert_array_equal(edge_gap_mask(missing), [1, 1, 0, 0, 0, 1])


def test_edge_gaps_are_not_extrapolated():
    data = recording()
    data[:30] = np.nan
    data[-5:] = np.nan
    processed, missing, counts = process_recording(data)
    assert np.isnan(processed[:30]).all() and np.isnan(processed[-5:]).all()
    assert np.isfinite(processed[30:-5]).all()
    assert missing[:30].all() and missing[-5:].all()
    assert counts["unfilled_edge_rows"] == 35
    assert counts["output_missing_values"] == 70


def test_gap_rule_rows_are_counted():
    data = recording()
    data[[80, 82]] = np.nan  # row 81 is isolated between two missing rows
    _, missing, counts = process_recording(data)
    assert missing[81]
    assert counts["gap_rule_rows"] == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda p, m: (p[:-1], m), "shape"),
        (lambda p, m: (p, m.astype(int)), "boolean"),
        (lambda p, m: (p, np.zeros_like(m)), "not marked"),
        (lambda p, m: (np.where(np.arange(200)[:, None] == 5, 1.23, p), m), "changed"),
        (lambda p, m: (np.where(m[:, None], np.nan, p), m), "not filled"),
        (lambda p, m: (np.where(m[:, None], 1e5, p), m), "observed range"),
    ],
)
def test_validation_rejects_inconsistent_outputs(change, message):
    raw = recording()
    processed, missing, _ = process_recording(raw)
    outliers = np.arange(200) == 120
    validate_output(raw, outliers, processed, missing)
    with pytest.raises(ValueError, match=message):
        validate_output(raw, outliers, *change(processed, missing))


def test_validation_rejects_extrapolated_edges():
    raw = recording()
    raw[:3] = np.nan
    processed, missing = preprocess_gaze_matlab(raw)
    with pytest.raises(ValueError, match="extrapolated"):
        validate_output(raw, np.zeros(200, dtype=bool), processed, missing)


# ------------------------------------------------------------------ error handling


@pytest.mark.parametrize(
    "content",
    ["", "1 2 3\n4 5 6\n", "1 2\nbad 3\n", "1 2\ninf 3\n4 5\n", "nan nan\nnan nan\n1 2\n"],
    ids=["empty", "three-columns", "text", "infinite", "too-few-valid"],
)
def test_bad_file_is_reported_and_others_continue(dirs, content):
    source, out = dirs
    run_batch(source, out, expected={A, B, C})
    (source / B).write_text(content)
    summary = run_batch(source, out, expected={A, B, C}, overwrite=True)
    assert summary["status"] == "failed"
    assert summary["file_counts"]["processed"] == 2
    assert [e["file"] for e in summary["errors"]] == [B]
    assert (out / "gaze" / C).exists()
    assert not (out / "gaze" / B).exists()  # no stale output from the first run
    assert not (out / "missing_mask" / B).exists()
    assert not list(out.rglob("*.tmp"))


def test_source_changed_during_processing_is_an_error(dirs, monkeypatch):
    source, out = dirs
    checksums = iter(str(i) for i in range(100))
    monkeypatch.setattr(batch_gaze, "_sha256", lambda path: next(checksums))
    summary = run_batch(source, out, expected={A, B, C})
    assert summary["file_counts"]["failed"] == 3
    assert "changed during processing" in summary["errors"][0]["error"]


def test_inventory_mismatch_stops_before_writing(dirs):
    source, out = dirs
    with pytest.raises(BatchSetupError, match="Expected 57 gap-filled files, found 3"):
        run_batch(source, out)
    with pytest.raises(BatchSetupError, match="Unexpected"):
        run_batch(source, out, expected={A, B})
    with pytest.raises(BatchSetupError, match="not found"):
        run_batch(source / "nope", out)
    assert not out.exists()


def test_existing_outputs_need_overwrite(dirs):
    source, out = dirs
    run_batch(source, out, expected={A, B, C})
    before = snapshot(out)
    with pytest.raises(BatchSetupError, match="overwrite"):
        run_batch(source, out, expected={A, B, C})
    assert snapshot(out) == before


def test_unsafe_output_locations_are_refused(dirs, tmp_path):
    source, _ = dirs
    before = snapshot(source)
    for out in (source, source / "out", tmp_path, tmp_path / "raw" / "out"):
        with pytest.raises(BatchSetupError):
            run_batch(source, out, expected={A, B, C}, overwrite=True)
    assert snapshot(source) == before


@pytest.mark.parametrize("kwargs", [{"window_radius": 0}, {"z_threshold": 0.0}])
def test_invalid_parameters_are_refused(dirs, kwargs):
    with pytest.raises(BatchSetupError, match="positive"):
        run_batch(*dirs, expected={A, B, C}, **kwargs)


def test_command_line_uses_data_root_and_exit_codes(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MBA_DATA_DIR", str(tmp_path))
    assert main([]) == 2
    assert "Input directory not found" in capsys.readouterr().err

    for name in expected_gapfilled_files():
        write(tmp_path / INPUT_SUBDIR, name, recording())
    assert main([]) == 0
    assert (tmp_path / OUTPUT_SUBDIR / "summary.json").exists()

    (tmp_path / INPUT_SUBDIR / A).write_text("")
    assert main(["--overwrite"]) == 1
