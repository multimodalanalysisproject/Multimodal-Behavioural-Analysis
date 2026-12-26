"""Read-only quality diagnostics for the Multi-TPC gaze recordings.

Explains WHY samples break the velocity limit of `causal_gaze` and how much this affects the
prediction points of Task C. Nothing is removed or repaired, and the limit is not changed.
Findings and their interpretation: documentation/GAZE_QUALITY_REPORT.md.

These diagnostics look at whole recordings and are NOT causal. They must not be used as model
inputs. The quality of a single 4 s context is `valid_fraction_4s` from `causal_gaze`, which is.
The quality rules themselves live in `gaze_quality`, which model-side selection uses as well.

Run from the repository root (writes data/metadata/verification/multi_tpc_gaze_quality.json):
    uv run python -m mba_ml.features.eye.gaze_diagnostics
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from mba_ml.data.multitpc import (
    FRAME_RATE_HZ,
    TurnOnsetConfig,
    parse_per_participant,
    turn_onset_windows,
)
from mba_ml.data.verify import METADATA_DIR, data_dir
from mba_ml.features.eye.causal_gaze import causal_validity_mask
from mba_ml.features.eye.gaze import MAX_VELOCITY_DEG_S, gaze_validity_mask, load_gaze
from mba_ml.features.eye.gaze_quality import (
    CONTEXT_FRAMES,
    context_degraded,
    in_primary_comparison,
    recording_category,
    rules_summary,
)

DATA_SUBDIR = "raw/multi_tpc/extracted/Data"

# Descriptive settings. They label jumps and do not affect which samples are rejected.
BURST_GAP_FRAMES = 6  # jumps at most 100 ms apart belong to the same event
REVISIT_FRAMES = 12  # 200 ms
REVISIT_DEG = 3.0
SMOOTH_DEG = 0.01  # fourth difference below this: too smooth for measured gaze
HALF_FOV_DEG = 46.0  # half of the assumed 92 degree horizontal field of view

# The quality rules (context rule and recording categories) are defined in `gaze_quality`.
# The values below are descriptive sensitivity checks only; they never select points.
SENSITIVITY_LIMITS_DEG_S = (700.0, 1000.0, 1500.0, 2000.0)
SENSITIVITY_CONTEXT_REJECTED = (0.02, 0.05, 0.10, 0.20)


def velocity_rejected(data: np.ndarray, limit_deg_s: float = MAX_VELOCITY_DEG_S) -> np.ndarray:
    """Samples that are present but reached faster than the limit."""
    return gaze_validity_mask(data) & ~causal_validity_mask(data, max_velocity_deg_s=limit_deg_s)


def classify_jumps(data: np.ndarray, rejected: np.ndarray) -> dict:
    """Group rejected samples into events and count the jumps of each kind.

    sustained: one jump, gaze stays at the new position
    spike:     two jumps, the second returns towards the starting position
    step:      two jumps that do not return
    flicker:   three or more jumps, each at most BURST_GAP_FRAMES after the previous one
    """
    kinds = {"sustained": 0, "spike": 0, "step": 0, "flicker": 0}
    flicker_frames, longest = 0, 0
    jumps = np.flatnonzero(rejected)
    if len(jumps):
        for event in np.split(jumps, np.flatnonzero(np.diff(jumps) > BURST_GAP_FRAMES) + 1):
            if len(event) == 1:
                kind = "sustained"
            elif len(event) == 2:
                start = data[event[0] - 1]
                out = np.linalg.norm(data[event[0]] - start)
                back = np.linalg.norm(data[event[1]] - start)
                kind = "spike" if back < out / 2 else "step"
            else:
                kind = "flicker"
                span = int(event[-1] - event[0]) + 1
                flicker_frames += span
                longest = max(longest, span)
            kinds[kind] += len(event)
    return {
        "jumps_by_kind": kinds,
        "flicker_time_pct": _pct(flicker_frames, len(data)),
        "longest_flicker_s": round(longest / FRAME_RATE_HZ, 2),
    }


def revisit_share(data: np.ndarray, rejected: np.ndarray) -> float | None:
    """Share of jumps that land within REVISIT_DEG of a position held in the previous 200 ms.

    The sample directly before the jump is left out. High values mean that the signal switches
    between a few fixed positions. None if there are no jumps.
    """
    hits = []
    for i in np.flatnonzero(rejected):
        earlier = data[max(0, i - 1 - REVISIT_FRAMES) : i - 1]
        hits.append(bool(np.any(np.linalg.norm(earlier - data[i], axis=1) < REVISIT_DEG)))
    return round(float(np.mean(hits)), 3) if hits else None


def smooth_segment_mask(data: np.ndarray) -> np.ndarray:
    """Rows in segments too smooth to be measured gaze, which suggests interpolation.

    Needs at least six consecutive samples, so short filled gaps are missed. A heuristic, not proof.
    """
    mask = np.zeros(len(data), dtype=bool)
    if len(data) < 6:
        return mask
    flat = (np.abs(np.diff(data, n=4, axis=0)) < SMOOTH_DEG).all(axis=1)
    for i in np.flatnonzero(flat[:-1] & flat[1:]):
        mask[i : i + 6] = True
    return mask


def context_quality(data: np.ndarray, speaking_state: np.ndarray) -> dict:
    """Unusable samples in the 4 s context of every eligible Task C prediction point."""
    cfg = TurnOnsetConfig()
    if round(cfg.context_s * cfg.fps) != CONTEXT_FRAMES:
        raise ValueError("The Task C context and the gaze-quality context must be equal.")
    t0, labels = turn_onset_windows(speaking_state, cfg)
    inside = t0 < len(data)
    t0, labels = t0[inside], labels[inside]
    result = {"prediction_points": len(t0), "positive_points": int(labels.sum())}
    if not len(t0):
        return result | {"degraded_points": 0, "degraded_share": None}

    context = CONTEXT_FRAMES
    cumulative = np.concatenate(([0], np.cumsum(~causal_validity_mask(data))))
    unusable = cumulative[t0 + 1] - cumulative[t0 + 1 - context]
    share = unusable / context
    degraded = context_degraded(unusable, context)
    positive = labels == 1
    return result | {
        "degraded_points": int(degraded.sum()),
        "degraded_share": round(float(degraded.mean()), 4),
        # Unequal shares mean that the context rule changes the class balance.
        "degraded_share_positive": _share(degraded[positive]),
        "degraded_share_negative": _share(degraded[~positive]),
        "usable_points": int((~degraded).sum()),
        "usable_positive_points": int(labels[~degraded].sum()),
        "degraded_share_by_context_limit": {
            f"{limit:g}": round(float((share > limit).mean()), 4)
            for limit in SENSITIVITY_CONTEXT_REJECTED
        },
    }


def _share(flags: np.ndarray) -> float | None:
    return round(float(flags.mean()), 4) if len(flags) else None


def diagnose_recording(data: np.ndarray, speaking_state: np.ndarray) -> dict:
    """All diagnostics for one recording."""
    rejected = velocity_rejected(data)
    before = np.flatnonzero(rejected) - 1
    sizes = np.linalg.norm(data[before + 1] - data[before], axis=1)
    contexts = context_quality(data, speaking_state)
    # From exact counts: the rounded share in the report could cross a boundary.
    category = recording_category(contexts["degraded_points"], contexts["prediction_points"])
    return {
        "rows": len(data),
        "missing_rows": int((~gaze_validity_mask(data)).sum()),
        "rejected_rows": int(rejected.sum()),
        "rejected_pct": _pct(rejected.sum(), len(data)),
        "rejected_pct_by_limit": {
            f"{limit:g}": _pct(velocity_rejected(data, limit).sum(), len(data))
            for limit in SENSITIVITY_LIMITS_DEG_S
        },
        "median_jump_deg": round(float(np.median(sizes)), 1) if len(sizes) else None,
        **classify_jumps(data, rejected),
        "revisit_share": revisit_share(data, rejected),
        "smooth_segment_pct": _pct(smooth_segment_mask(data).sum(), len(data)),
        "outside_camera_view_pct": _pct((np.abs(data) > HALF_FOV_DEG).any(axis=1).sum(), len(data)),
        "contexts": contexts,
        "gaze_suitability": category,
        "in_primary_comparison": in_primary_comparison(category),
    }


def _pct(part: int, whole: int) -> float:
    return round(100 * float(part) / whole, 2) if whole else 0.0


def build_report(data_root: Path, length_spread_frames: dict[str, int] | None = None) -> dict:
    """Diagnose every gaze file below `data_root`/Gaze. Files are only read.

    `length_spread_frames` (session key -> frames, from the verification report) is used to mark
    sessions above the 1 s limit of protocol check A3. That is separate from gaze quality.
    """
    files = sorted((data_root / "Gaze").glob("*/*.txt"))
    if not files:
        raise FileNotFoundError(f"No gaze files found in {data_root / 'Gaze'}")

    recordings = {}
    for path in files:
        info = parse_per_participant(path.name)
        if info is None:
            raise ValueError(f"Unexpected gaze file name: {path.name}")
        date, session, pc = path.parent.name, info["session"], info["pc"]
        annotation = data_root / f"AudioGazeGBack/{date}_Session_{session}_audio_gaze_gback.csv"
        state = pd.read_csv(annotation, usecols=[f"P{pc} audio"]).iloc[:, 0].to_numpy()
        spread = (length_spread_frames or {}).get(f"{date}_S{session}")
        recordings[f"{date}_S{session}_PC_{pc}"] = {
            "session_length_spread_s": None if spread is None else round(spread / FRAME_RATE_HZ, 2),
            "session_fails_length_check": None if spread is None else spread > FRAME_RATE_HZ,
            **diagnose_recording(load_gaze(path), state),
        }

    return {
        "dataset": "multi_tpc",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "settings": {
            "velocity_limit_deg_s": MAX_VELOCITY_DEG_S,
            "burst_gap_frames": BURST_GAP_FRAMES,
            "revisit_frames": REVISIT_FRAMES,
            "revisit_deg": REVISIT_DEG,
            "smooth_deg": SMOOTH_DEG,
            "half_fov_deg": HALF_FOV_DEG,
            "gaze_quality_rules": rules_summary(),
        },
        "recordings": dict(sorted(recordings.items(), key=lambda kv: -kv[1]["rejected_pct"])),
    }


def main() -> None:
    verification = METADATA_DIR / "verification"
    sessions = json.loads((verification / "multi_tpc.json").read_text(encoding="utf-8"))["sessions"]
    spreads = {key: s["length_spread_frames"] for key, s in sessions.items()}
    report = build_report(data_dir() / DATA_SUBDIR, spreads)

    out = verification / "multi_tpc_gaze_quality.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for key, r in report["recordings"].items():
        print(f"{key:24} {r['rejected_pct']:6.2f}%  {r['gaze_suitability']}")


if __name__ == "__main__":
    main()
