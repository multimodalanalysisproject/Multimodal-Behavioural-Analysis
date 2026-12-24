"""Gaze-estimation metrics, MODEL_EVALUATION_PLAN.md §4 (Task A).

All angles are (pitch, yaw) in degrees in the normalised camera frame, with the convention of
`mpiifacegaze_prep.vectors_to_pitch_yaw` (pitch = asin(-y), yaw = atan2(-x, -z)).

- Mean angular error (primary): mean angle between predicted and true 3D gaze vectors, per held-out
  participant, then mean ± SD across participants.
- Median angular error; pitch and yaw MAE; per-participant error.
- Baseline: always predict the training-set mean gaze (the direction of the mean unit vector).
"""

from __future__ import annotations

import numpy as np

from mba_ml.features.eye.mpiifacegaze_prep import pitch_yaw_to_vectors, vectors_to_pitch_yaw


def _pitch_yaw(values) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("expected (N, 2) pitch/yaw in degrees")
    if not np.isfinite(arr).all():
        raise ValueError("pitch/yaw must be finite")
    return arr


def angular_error_deg(predicted, true) -> np.ndarray:
    """Per-sample angle in degrees between two (N, 2) pitch/yaw arrays."""
    p, t = _pitch_yaw(predicted), _pitch_yaw(true)
    if p.shape != t.shape:
        raise ValueError("predicted and true must have the same shape")
    cos = np.einsum("ij,ij->i", pitch_yaw_to_vectors(p), pitch_yaw_to_vectors(t))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def summarise_errors(predicted, true) -> dict:
    """Mean and median angular error, pitch and yaw MAE (degrees) and the sample count."""
    p, t = _pitch_yaw(predicted), _pitch_yaw(true)
    if len(t) == 0:
        raise ValueError("no samples")
    err = angular_error_deg(p, t)
    return {
        "n": int(len(t)),
        "mean_angular_error_deg": float(err.mean()),
        "median_angular_error_deg": float(np.median(err)),
        "pitch_mae_deg": float(np.abs(p[:, 0] - t[:, 0]).mean()),
        "yaw_mae_deg": float(np.abs(p[:, 1] - t[:, 1]).mean()),
    }


def mean_gaze_baseline(train_pitch_yaw) -> np.ndarray:
    """(pitch, yaw) of the normalised mean training gaze vector: the §4 baseline prediction."""
    t = _pitch_yaw(train_pitch_yaw)
    if len(t) == 0:
        raise ValueError("no training samples")
    mean = pitch_yaw_to_vectors(t).mean(axis=0)
    norm = np.linalg.norm(mean)
    if norm < 1e-12:
        raise ValueError("training gaze directions cancel out")
    return vectors_to_pitch_yaw((mean / norm)[None])[0]


def mean_sd(values) -> dict:
    """Mean and sample SD (ddof=1; NaN for a single value) of a list of numbers."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        raise ValueError("no values")
    return {
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if v.size > 1 else float("nan"),
        "n": int(v.size),
    }


def aggregate_lopo(runs: list[dict], key: str = "mean_angular_error_deg") -> dict:
    """Aggregate per-(seed, fold) test results.

    Each run: {"seed": int, "test_participant": str, "test": {key: float, ...}}.
    Returns
      per_participant: mean over seeds for each held-out participant
      across_participants: mean ± SD over participants of the seed-averaged errors (headline, §4)
      per_seed: mean ± SD over participants within each seed
      across_seeds_and_folds: mean ± SD over every (seed, fold) run (§1 general rule)
    """
    if not runs:
        raise ValueError("no runs")
    by_pid: dict[str, list[float]] = {}
    by_seed: dict[int, list[float]] = {}
    for run in runs:
        value = float(run["test"][key])
        by_pid.setdefault(run["test_participant"], []).append(value)
        by_seed.setdefault(int(run["seed"]), []).append(value)
    seeds_per_pid = {len(v) for v in by_pid.values()}
    if len(seeds_per_pid) != 1:
        raise ValueError("every participant needs the same number of seeds")
    per_participant = {p: float(np.mean(v)) for p, v in sorted(by_pid.items())}
    return {
        "metric": key,
        "per_participant": per_participant,
        "across_participants": mean_sd(list(per_participant.values())),
        "per_seed": {str(s): mean_sd(v) for s, v in sorted(by_seed.items())},
        "across_seeds_and_folds": mean_sd([float(r["test"][key]) for r in runs]),
    }
