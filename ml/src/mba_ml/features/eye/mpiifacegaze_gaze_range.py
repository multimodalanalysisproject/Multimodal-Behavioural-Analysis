"""Per-participant gaze angle range for MPIIFaceGaze (RESEARCH_TASK_DEFINITION.md Task A1).

Reads the existing labels.csv (never written), applies the recorded exclusions in memory
(`mpiifacegaze_crops.load_labels`) and summarises pitch and yaw per participant. The primary
angles are the normalised ones, which are the model target; camera-frame angles are reported
alongside for reference. Flagged rows that are not excluded (V4, V6b) are kept, as in training.

Run from the repository root:
    uv run python -m mba_ml.features.eye.mpiifacegaze_gaze_range
Output (aggregates only, committable):
    data/metadata/verification/mpiifacegaze_gaze_range.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from mba_ml.data.verify import REPO_ROOT, data_dir
from mba_ml.features.eye.mpiifacegaze_crops import (
    canonical_sha256,
    load_json,
    load_labels,
    validate_exclusions,
)
from mba_ml.features.eye.mpiifacegaze_prep import INTERIM_SUBDIR, PARTICIPANTS

EXCLUSIONS_PATH = REPO_ROOT / "data" / "metadata" / "mpiifacegaze_exclusions.json"
OUTPUT_PATH = REPO_ROOT / "data" / "metadata" / "verification" / "mpiifacegaze_gaze_range.json"
ANGLES = {
    "normalised": ("gaze_pitch_norm_deg", "gaze_yaw_norm_deg"),
    "camera": ("gaze_pitch_cam_deg", "gaze_yaw_cam_deg"),
}


def angle_summary(values: np.ndarray) -> dict:
    """Range statistics in degrees, rounded to 0.01. Raises on empty or non-finite input."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("angle values must be non-empty and finite")
    p1, p99 = np.percentile(values, [1, 99])
    stats = {
        "min": values.min(),
        "max": values.max(),
        "range": np.ptp(values),
        "p1": p1,
        "p99": p99,
        "range_p1_p99": p99 - p1,
        "mean": values.mean(),
        "sd": values.std(ddof=1) if values.size > 1 else float("nan"),
        "median": np.median(values),
    }
    return {k: round(float(v), 2) for k, v in stats.items()}


def gaze_range_report(labels: pd.DataFrame, rows_before: dict[str, int]) -> dict:
    """Per-participant and pooled summaries of already-excluded labels."""
    missing = sorted(set(PARTICIPANTS) - set(labels["participant"]))
    if missing:
        raise ValueError(f"no rows for participants {missing}")
    per_participant = {}
    for pid in PARTICIPANTS:
        part = labels[labels["participant"] == pid]
        per_participant[pid] = {
            "rows_before_exclusions": int(rows_before.get(pid, len(part))),
            "rows_used": len(part),
            **{
                frame: {
                    "pitch": angle_summary(part[cols[0]]),
                    "yaw": angle_summary(part[cols[1]]),
                }
                for frame, cols in ANGLES.items()
            },
        }
    pooled = {
        frame: {"pitch": angle_summary(labels[c[0]]), "yaw": angle_summary(labels[c[1]])}
        for frame, c in ANGLES.items()
    }
    return {"per_participant": per_participant, "pooled": pooled}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", type=Path, default=data_dir() / INTERIM_SUBDIR / "labels.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args(argv)

    labels_bytes = args.labels.read_bytes()
    exclusions_doc = load_json(EXCLUSIONS_PATH)
    exclusions = validate_exclusions(exclusions_doc)
    all_rows = pd.read_csv(args.labels, keep_default_na=False)
    used = load_labels(args.labels, exclusions)
    report = gaze_range_report(used, all_rows["participant"].value_counts().to_dict())
    doc = {
        "dataset": "mpiifacegaze",
        "generated": date.today().isoformat(),
        "purpose": "Per-participant gaze angle range (RESEARCH_TASK_DEFINITION.md Task A1)",
        "generator": "ml/src/mba_ml/features/eye/mpiifacegaze_gaze_range.py",
        "source": {
            "labels_csv": "<data>/interim/eye/mpiifacegaze/labels.csv (read only)",
            "labels_csv_sha256": hashlib.sha256(labels_bytes).hexdigest(),
            "rows": len(all_rows),
            "exclusions": "data/metadata/mpiifacegaze_exclusions.json",
            "exclusions_canonical_sha256": canonical_sha256(exclusions_doc),
            "excluded_ids": len(exclusions),
            "rows_used": len(used),
        },
        "angles": {
            "unit": "degrees",
            "primary": "normalised (model target): gaze_pitch_norm_deg, gaze_yaw_norm_deg",
            "reference": "camera frame: gaze_pitch_cam_deg, gaze_yaw_cam_deg",
            "convention": "pitch = asin(-y/|v|), yaw = atan2(-x, -z) (mpiifacegaze_prep)",
            "flagged_rows": "kept unless excluded (V4, V6b), as in training",
            "note": "normalised labels depend only on head pose and face centre, not on V1",
        },
        **report,
    }
    args.output.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    if hashlib.sha256(args.labels.read_bytes()).hexdigest() != doc["source"]["labels_csv_sha256"]:
        raise RuntimeError("labels.csv changed while being read")
    print(f"wrote {args.output} ({len(used)} of {len(all_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
