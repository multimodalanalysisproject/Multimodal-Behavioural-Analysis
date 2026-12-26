"""Batch preprocessing of the gap-filled Multi-TPC gaze recordings.

Runs `preprocess_gaze_matlab` on every `*_EyeTracker_data_gapfilled.txt` file and writes, under
<data root>/processed/eye/multi_tpc_gaze/:

    gaze/<date>/<original file name>           two columns in degrees, original column order
    missing_mask/<date>/<original file name>   0/1 per row, 1 = missing before interpolation
    summary.json                               counts, parameters, input checksums, errors

The date folder is kept because file names repeat across recording dates. Raw files are only read,
and their checksums are compared before and after each file is processed.

Gaps at the very start or end of a recording stay NaN: they have data on one side only, and
extrapolating them produces impossible angles (above 100,000 degrees in one recording).

Outlier detection and interpolation both use future samples, so the output is NOT causal.

Run from the repository root:
    uv run python -m mba_ml.features.eye.batch_gaze [--overwrite]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path

import numpy as np
import scipy

from mba_ml.data.multitpc import expected_files, parse_per_participant
from mba_ml.data.verify import data_dir
from mba_ml.features.eye.gaze import load_gaze
from mba_ml.features.eye.matlab_gaze import (
    DEFAULT_WINDOW_RADIUS,
    DEFAULT_Z_THRESHOLD,
    detect_zscore_outliers,
    preprocess_gaze_matlab,
)

GAPFILLED_SUFFIX = "_EyeTracker_data_gapfilled.txt"
INPUT_SUBDIR = "raw/multi_tpc/extracted/Data/Gaze"
OUTPUT_SUBDIR = "processed/eye/multi_tpc_gaze"


class BatchSetupError(RuntimeError):
    """The batch cannot start: bad paths, wrong file inventory or existing outputs."""


def expected_gapfilled_files() -> set[str]:
    """The 57 gap-filled files of the official archive, as '<date>/<file name>'."""
    prefix = "Data/Gaze/"
    return {
        f.removeprefix(prefix)
        for f in expected_files()
        if f.startswith(prefix) and f.endswith(GAPFILLED_SUFFIX)
    }


def discover_files(input_dir: Path, expected: Iterable[str]) -> list[str]:
    """Sorted '<date>/<file name>' paths; the inventory must match `expected` exactly."""
    if not input_dir.is_dir():
        raise BatchSetupError(f"Input directory not found: {input_dir}")
    found = {p.relative_to(input_dir).as_posix() for p in input_dir.rglob(f"*{GAPFILLED_SUFFIX}")}
    expected = set(expected)
    if found != expected:
        raise BatchSetupError(
            f"Expected {len(expected)} gap-filled files, found {len(found)}. "
            f"Missing: {sorted(expected - found)}. Unexpected: {sorted(found - expected)}."
        )
    if not found:
        raise BatchSetupError("No gap-filled files to process.")
    return sorted(found)


def edge_gap_mask(missing: np.ndarray) -> np.ndarray:
    """Rows in the missing runs that touch the first or last row (no data on one side)."""
    missing = np.asarray(missing, dtype=bool)
    return np.logical_and.accumulate(missing) | np.logical_and.accumulate(missing[::-1])[::-1]


def validate_output(
    raw: np.ndarray, outliers: np.ndarray, processed: np.ndarray, missing: np.ndarray
) -> None:
    """Raise ValueError unless the processed data and mask are consistent with the raw data."""
    if processed.shape != raw.shape or missing.shape != (len(raw),):
        raise ValueError("Output shape does not match the input.")
    if missing.dtype != np.bool_:
        raise ValueError("The missing mask must be boolean.")
    if np.any((np.isnan(raw).any(axis=1) | outliers) & ~missing):
        raise ValueError("A missing or outlier row is not marked in the mask.")
    if not np.array_equal(processed[~missing], raw[~missing]):
        raise ValueError("A valid sample was changed.")
    edge = edge_gap_mask(missing)
    if not np.isnan(processed[edge]).all():
        raise ValueError("An edge gap was extrapolated.")
    if not np.isfinite(processed[~edge]).all():
        raise ValueError("An interior gap was not filled.")
    # PCHIP does not overshoot, so interior values cannot leave the observed range.
    inner = processed[~edge]
    if np.any(inner < np.nanmin(raw, axis=0)) or np.any(inner > np.nanmax(raw, axis=0)):
        raise ValueError("An interpolated value is outside the observed range.")


def process_recording(
    raw: np.ndarray,
    window_radius: int = DEFAULT_WINDOW_RADIUS,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Preprocess and validate one recording. Returns (processed, missing mask, counts)."""
    if np.isinf(raw).any():
        raise ValueError("The file contains infinite values.")

    outliers = detect_zscore_outliers(raw, window_radius, z_threshold)
    processed, missing = preprocess_gaze_matlab(raw, window_radius, z_threshold, interpolate=True)
    if np.count_nonzero(~missing) < 2:
        raise ValueError("Fewer than two valid rows; interpolation is not possible.")

    edge = edge_gap_mask(missing)
    processed[edge] = np.nan
    validate_output(raw, outliers, processed, missing)

    raw_missing = np.isnan(raw)
    input_missing_rows = int(raw_missing.any(axis=1).sum())
    counts = {
        "rows": len(raw),
        "input_missing_values": int(raw_missing.sum()),
        "input_missing_rows": input_missing_rows,
        "outlier_rows": int(outliers.sum()),
        # Outliers are always finite rows, so the three causes never overlap.
        "gap_rule_rows": int(missing.sum()) - input_missing_rows - int(outliers.sum()),
        "missing_mask_rows": int(missing.sum()),
        "interpolated_rows": int((missing & ~edge).sum()),
        "unfilled_edge_rows": int(edge.sum()),
        "output_missing_values": int(np.isnan(processed).sum()),
        "input_zero_values": int((raw == 0).sum()),
        "preserved_zero_values": int((processed[~missing] == 0).sum()),
    }
    return processed, missing, counts


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write_atomic(path: Path, write: Callable[[Path], None]) -> None:
    """Write through a temporary file so an interrupted run never leaves a partial output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _process_file(
    source: Path, gaze_path: Path, mask_path: Path, window_radius: int, z_threshold: float
) -> dict:
    checksum = _sha256(source)
    if source.stat().st_size == 0:
        raise ValueError("The file is empty.")
    processed, missing, counts = process_recording(load_gaze(source), window_radius, z_threshold)

    # 17 significant digits reproduce every float64 value exactly.
    _write_atomic(gaze_path, lambda p: np.savetxt(p, processed, fmt="%.17g"))
    _write_atomic(mask_path, lambda p: np.savetxt(p, missing, fmt="%d"))

    if not np.array_equal(load_gaze(gaze_path), processed, equal_nan=True):
        raise ValueError("The saved gaze file differs from the processed data.")
    if not np.array_equal(np.loadtxt(mask_path, dtype=int, ndmin=1), missing):
        raise ValueError("The saved mask differs from the computed mask.")
    if _sha256(source) != checksum:
        raise ValueError("The source file changed during processing.")
    return {"input_sha256": checksum, **counts}


def run_batch(
    input_dir: Path,
    output_dir: Path,
    *,
    expected: Iterable[str] | None = None,
    window_radius: int = DEFAULT_WINDOW_RADIUS,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    overwrite: bool = False,
) -> dict:
    """Process every recording, write the outputs and return the summary.

    `expected` defaults to the official list of 57 files. A file that fails is recorded under
    "errors", leaves no outputs behind, and does not stop the remaining files.
    """
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    if output_dir.is_relative_to(input_dir) or input_dir.is_relative_to(output_dir):
        raise BatchSetupError("Input and output directories must not contain each other.")
    if "raw" in output_dir.parts:
        raise BatchSetupError("Outputs must not be written inside a raw data directory.")
    if window_radius < 1 or not z_threshold > 0:
        raise BatchSetupError("window_radius and z_threshold must be positive.")

    files = discover_files(input_dir, expected_gapfilled_files() if expected is None else expected)
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise BatchSetupError(f"Outputs already exist in {output_dir}; use --overwrite.")

    summary_path = output_dir / "summary.json"
    summary_path.unlink(missing_ok=True)  # an old summary must not describe new outputs

    records, errors = [], []
    for name in files:
        gaze_path, mask_path = output_dir / "gaze" / name, output_dir / "missing_mask" / name
        try:
            info = parse_per_participant(Path(name).name)
            if info is None:
                raise ValueError("The file name does not follow Session_<n>_PC_<n>.")
            result = _process_file(
                input_dir / name, gaze_path, mask_path, window_radius, z_threshold
            )
        except (OSError, ValueError) as exc:
            gaze_path.unlink(missing_ok=True)
            mask_path.unlink(missing_ok=True)
            errors.append({"file": name, "error": f"{type(exc).__name__}: {exc}"})
            continue
        records.append(
            {
                "file": name,
                "date": Path(name).parent.as_posix(),
                "session": info["session"],
                "participant_slot": info["pc"],
                **result,
            }
        )

    totals: Counter = Counter()
    by_checksum = defaultdict(list)
    for record in records:
        by_checksum[record["input_sha256"]].append(record["file"])
        totals.update(
            {
                k: v
                for k, v in record.items()
                if k.endswith(("rows", "_values")) and isinstance(v, int)
            }
        )

    summary = {
        "dataset": "multi_tpc",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "failed" if errors else "ok",
        "parameters": {
            "function": "mba_ml.features.eye.matlab_gaze.preprocess_gaze_matlab",
            "window_radius_frames": window_radius,
            "z_threshold": z_threshold,
            "interpolation": "pchip",
            "edge_gaps": "left as NaN (not extrapolated)",
            "zero_values": "valid, never treated as missing",
            "causal": False,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
        },
        "file_counts": {
            "found": len(files),
            "processed": len(records),
            "failed": len(errors),
            "gaze_files_written": len(records),
            "mask_files_written": len(records),
        },
        "totals": dict(totals),
        "duplicate_inputs": [names for names in by_checksum.values() if len(names) > 1],
        "errors": errors,
        "files": records,
    }
    text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    _write_atomic(summary_path, lambda p: p.write_text(text, encoding="utf-8"))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preprocess all gap-filled Multi-TPC gaze files.")
    parser.add_argument("--window-radius", type=int, default=DEFAULT_WINDOW_RADIUS)
    parser.add_argument("--z-threshold", type=float, default=DEFAULT_Z_THRESHOLD)
    parser.add_argument("--overwrite", action="store_true", help="replace earlier outputs")
    args = parser.parse_args(argv)

    root = data_dir()
    try:
        summary = run_batch(
            root / INPUT_SUBDIR,
            root / OUTPUT_SUBDIR,
            window_radius=args.window_radius,
            z_threshold=args.z_threshold,
            overwrite=args.overwrite,
        )
    except BatchSetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    shown = ("status", "file_counts", "totals", "duplicate_inputs", "errors")
    print(json.dumps({k: summary[k] for k in shown}, indent=2))
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
