"""Smoke test: every core ML library imports and performs a small real operation."""

from mba_ml.utils.env_check import run_checks


def test_all_ml_libraries_work():
    results = run_checks()
    failures = {r.name: r.detail for r in results if not r.ok}
    assert not failures, failures


def test_librosa_pitch_is_correct():
    # A 220 Hz test tone must be measured as ~220 Hz: checks real numerics, not just imports.
    result = next(r for r in run_checks() if r.name == "librosa")
    median_f0 = float(result.detail.split("median f0=")[1].split(" Hz")[0])
    assert abs(median_f0 - 220.0) < 5.0
