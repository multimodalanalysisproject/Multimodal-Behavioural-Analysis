"""A6: mocap head motion vs nod/shake labels. PROPOSED, pending independent review.

Protocol: documentation/MOCAP_GESTURE_ALIGNMENT_PROTOCOL.md. Only synthetic data has been used.
`main` refuses real recordings until a reviewer is recorded.

Mocap layout (author code, confirmed against all 69 files): 66 space-separated columns, no header;
columns 0-56 are 19 joints x (x, y, z) local Euler angles in degrees, columns 57-65 pelvis, thorax
and head positions in mm. Head angles are columns 30, 31, 32. The authors' gesture notebook detects
nods on column 31 and shakes on column 32 (it names them pitch and yaw); A6a and A6b only rely on
that column definition. The physical meaning of x/y/z and the Euler sequence are the AUTHORS'
CONVENTION (C++ tool: R = Rz_gl(x) Rx_gl(y) Ry_gl(z), GL y up, z forward), not verified; it is used
only for the head-data quality checks and A6c, and is tested against the other five orders.

Parts:
  quality  head-data checks: angle wrap, Euler branch flip (same rotation, other representation),
           genuine motion, and skeleton-fit failure (physically impossible rotation or head offset)
  A6a      lag between released labels and head motion (protocol §5: warning above 0.1 s,
           never excludes). Predicted: labels one frame LATE (author code off-by-one).
  A6b      report-only reproduction of the authors' detector at 2 and 5 degrees, with and without
           the one-frame shift, on raw and on quality-repaired angles
  A6c      exploratory, report-only: gaze speed vs head angular speed coupling

Lag signs: A6a label frame = motion frame + lag; A6c gaze frame = mocap frame + lag.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from mba_ml.data import gaze_alignment as a5
from mba_ml.data.audio_alignment import FPS

# ---- Proposed criteria (2026-12-21). Changing any value changes CRITERIA_SHA256. ---------------
REVIEW_STATUS = "proposed; pending independent review"
CRITERIA_DATE = "2026-12-21"
N_COLUMNS = 66
HEAD_COLS = (30, 31, 32)  # head x, y, z (authors: roll, pitch, yaw)
HEAD_POS_COLS = (63, 64, 65)  # head offset from thorax, mm
GESTURE_COLUMNS = {"nodding": 31, "headshaking": 32}  # as in the authors' detector
AUTHOR_ORDER = "xyz"  # R = R(x) R(y) R(z), multiplied in this order
COMPONENT_AXIS = {
    "x": 2,
    "y": 0,
    "z": 1,
}  # rotation axis index in GL frame (x=0 side, y=1 up, z=2 fwd)
# Quality
WRAP_TOL_DEG = 30.0  # a jump within this of a non-zero multiple of 360 is a wrap
JUMP_DEG = 30.0  # component change per frame (after removing wraps) that is a discontinuity
FLIP_MAX_GEODESIC_DEG = 10.0  # a discontinuity with rotation <= this per frame is a branch flip
FAIL_GEODESIC_DEG = 15.0  # rotation per frame above this (900 deg/s) is physically implausible
OFFSET_DEV_MM = 100.0  # head offset this far from the recording's median is a fit failure
FAIL_MARGIN_FRAMES = 6  # masked on each side of a failure frame (0.1 s)
CLEAN_MAX_FAIL_SHARE = 0.001
MOSTLY_FAILED_SHARE = 0.5
# Detector (A6b)
DETECTOR_THRESHOLDS_DEG = (2.0, 5.0)
DETECTOR_NEIGHBOURHOOD = 2  # frames on each side
PREDICTED_LABEL_SHIFT_FRAMES = 1  # author code marks episodes one frame late (+16.7 ms)
# A6a
SEARCH_S = 130.0
WARN_S = 0.1  # protocol §5
CHANGE_WARN_S = 0.1  # first vs last third
MIN_EPISODES = 10
MIN_UNMASKED_S = 60.0
INJECTED_OFFSET_S = 1.0  # positive control, recovered within one frame
# A6c
A6C_SEARCH_S = 130.0
# Recordings the structure scan flagged; investigated like every other, never excluded by A6.
QUALITY_INVESTIGATION = (
    ("03-12-2022_S1", "PC_2"),
    ("01-28-2022_S1", "PC_2"),
    ("01-28-2022_S5", "PC_2"),
    ("03-12-2022_S3", "PC_3"),
    ("03-11-2022_S3", "PC_2"),
    ("03-12-2022_S2", "PC_2"),
    ("03-11-2022_S3", "PC_3"),
    ("03-11-2022_S2", "PC_2"),
    ("03-05-2022_S1", "PC_2"),
)


def criteria() -> dict:
    return {
        "check": "A6",
        "status": REVIEW_STATUS,
        "date": CRITERIA_DATE,
        "fps": FPS,
        "n_columns": N_COLUMNS,
        "head_cols": list(HEAD_COLS),
        "head_pos_cols": list(HEAD_POS_COLS),
        "gesture_columns": GESTURE_COLUMNS,
        "author_order": AUTHOR_ORDER,
        "component_axis": COMPONENT_AXIS,
        "wrap_tol_deg": WRAP_TOL_DEG,
        "jump_deg": JUMP_DEG,
        "flip_max_geodesic_deg": FLIP_MAX_GEODESIC_DEG,
        "fail_geodesic_deg": FAIL_GEODESIC_DEG,
        "offset_dev_mm": OFFSET_DEV_MM,
        "fail_margin_frames": FAIL_MARGIN_FRAMES,
        "clean_max_fail_share": CLEAN_MAX_FAIL_SHARE,
        "mostly_failed_share": MOSTLY_FAILED_SHARE,
        "detector_thresholds_deg": list(DETECTOR_THRESHOLDS_DEG),
        "detector_neighbourhood": DETECTOR_NEIGHBOURHOOD,
        "predicted_label_shift_frames": PREDICTED_LABEL_SHIFT_FRAMES,
        "search_s": SEARCH_S,
        "clear_min_ratio": a5.CLEAR_MIN_RATIO,
        "background_exclusion_s": a5.BACKGROUND_EXCLUSION_S,
        "warn_s": WARN_S,
        "change_warn_s": CHANGE_WARN_S,
        "min_episodes": MIN_EPISODES,
        "min_unmasked_s": MIN_UNMASKED_S,
        "injected_offset_s": INJECTED_OFFSET_S,
        "a6c_search_s": A6C_SEARCH_S,
        "quality_investigation": [list(x) for x in QUALITY_INVESTIGATION],
        "excludes": "nothing (protocol §5: A6 is never used to exclude)",
        "lag_signs": "A6a label = motion + lag; A6c gaze = mocap + lag",
    }


def criteria_fingerprint() -> str:
    return hashlib.sha256(json.dumps(criteria(), sort_keys=True).encode()).hexdigest()


CRITERIA_SHA256 = criteria_fingerprint()


# ----------------------------------------------------------------------------------------------
# Loading (read-only)


def load_head(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Head angles (n, 3) in degrees and head offset (n, 3) in mm from one mocap file."""
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="c", dtype=np.float64)
    if df.shape[1] != N_COLUMNS:
        raise ValueError(f"{path.name}: {df.shape[1]} columns, expected {N_COLUMNS}")
    a = df.to_numpy()
    return a[:, list(HEAD_COLS)], a[:, list(HEAD_POS_COLS)]


# ----------------------------------------------------------------------------------------------
# Rotations under an assumed Euler convention


def _axis_rotation(axis: int, deg: np.ndarray) -> np.ndarray:
    t = np.radians(np.asarray(deg, float))
    c, s = np.cos(t), np.sin(t)
    out = np.zeros(t.shape + (3, 3))
    i, j = [k for k in range(3) if k != axis]
    out[..., axis, axis] = 1.0
    out[..., i, i], out[..., j, j] = c, c
    out[..., i, j], out[..., j, i] = -s, s
    if axis == 1:  # right-handed rotation about y
        out[..., i, j], out[..., j, i] = s, -s
    return out


def euler_to_matrix(angles: np.ndarray, order: str = AUTHOR_ORDER) -> np.ndarray:
    """(n, 3) angles (x, y, z) -> (n, 3, 3), multiplied in `order` (authors: R(x) R(y) R(z))."""
    angles = np.asarray(angles, float)
    index = {"x": 0, "y": 1, "z": 2}
    out = None
    for comp in order:
        r = _axis_rotation(COMPONENT_AXIS[comp], angles[:, index[comp]])
        out = r if out is None else out @ r
    return out


def matrix_to_euler(r: np.ndarray) -> np.ndarray:
    """Inverse of the authors' order with y in [-90, 90] (the canonical branch)."""
    y = np.degrees(np.arcsin(np.clip(r[:, 2, 1], -1, 1)))
    x = np.degrees(np.arctan2(-r[:, 0, 1], r[:, 1, 1]))
    z = np.degrees(np.arctan2(-r[:, 2, 0], r[:, 2, 2]))
    return np.column_stack([x, y, z])


def geodesic_deg(r1: np.ndarray, r2: np.ndarray) -> np.ndarray:
    """Rotation angle between matching rotations, in degrees."""
    trace = np.einsum("nij,nij->n", r1, r2)  # trace(r1^T r2)
    return np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))


# ----------------------------------------------------------------------------------------------
# Head-data quality


def _dilate(flags: np.ndarray, margin: int) -> np.ndarray:
    if margin <= 0 or not flags.any():
        return flags.copy()
    k = np.ones(2 * margin + 1)
    return np.convolve(flags.astype(float), k, mode="same") > 0


def head_quality(
    angles: np.ndarray, offsets: np.ndarray | None = None, order: str = AUTHOR_ORDER
) -> dict:
    """Per-frame classification of head data. Never excludes; returns a mask for A6a/A6b/A6c.

    wrap:  a component jumps by about a multiple of 360 degrees (representation only)
    flip:  components jump by more than JUMP_DEG but the rotation itself changes by at most
           FLIP_MAX_GEODESIC_DEG (another Euler branch of the same orientation)
    fail:  the rotation changes by more than FAIL_GEODESIC_DEG in one frame, the head offset leaves
           its median by more than OFFSET_DEV_MM, or data are missing; dilated by the margin
    """
    angles = np.asarray(angles, float)
    n = len(angles)
    missing = ~np.isfinite(angles).all(axis=1)
    if offsets is not None:
        missing |= ~np.isfinite(np.asarray(offsets, float)).all(axis=1)
    filled = np.where(missing[:, None], 0.0, angles)
    rot = euler_to_matrix(filled, order)
    geo = np.full(n, np.nan)
    geo[1:] = geodesic_deg(rot[:-1], rot[1:])
    step_missing = np.zeros(n, bool)
    step_missing[1:] = missing[1:] | missing[:-1]
    geo[step_missing] = np.nan
    d = np.zeros((n, 3))
    d[1:] = np.diff(filled, axis=0)
    turns = np.round(d / 360.0)
    rest = d - 360.0 * turns
    wrap_comp = (turns != 0) & (np.abs(rest) <= WRAP_TOL_DEG)
    jump = np.abs(rest).max(axis=1) > JUMP_DEG
    wrap = wrap_comp.any(axis=1) & ~jump & ~step_missing
    flip = jump & (geo <= FLIP_MAX_GEODESIC_DEG)
    fail = (geo > FAIL_GEODESIC_DEG) | missing
    if offsets is not None:
        off = np.linalg.norm(np.asarray(offsets, float), axis=1)
        med = np.nanmedian(off[~missing]) if (~missing).any() else np.nan
        fail |= np.abs(off - med) > OFFSET_DEV_MM
    fail_mask = _dilate(fail, FAIL_MARGIN_FRAMES)
    wrap &= ~fail_mask  # representation events are counted only outside failures
    flip &= ~fail_mask
    share = float(fail_mask.mean()) if n else 0.0
    if share > MOSTLY_FAILED_SHARE:
        category = "mostly_failed"
    elif share > CLEAN_MAX_FAIL_SHARE:
        category = "partial_failure"
    elif wrap.any() or flip.any():
        category = "representation_only"
    else:
        category = "clean"
    canonical = matrix_to_euler(rot)
    canonical = np.degrees(np.unwrap(np.radians(canonical), axis=0))
    canonical[fail_mask] = np.nan
    return {
        "frames": n,
        "wrap_events": int(wrap.sum()),
        "flip_events": int(flip.sum()),
        "fail_frames": int(fail.sum()),
        "masked_share": round(share, 5),
        "category": category,
        "mask": fail_mask,
        "geodesic_deg": geo,
        "canonical": canonical,  # authors' convention, canonical branch, unwrapped, masked
    }


def convention_scan(angles: np.ndarray) -> dict:
    """Share of frames with an implausible rotation step under each of the 6 multiplication orders.

    Report only: evidence about the Euler sequence. Under the true sequence, branch flips are
    smooth; under a wrong one they look like jumps. Every Tait-Bryan order shares the branch
    equivalence of its reverse, so the order is identified only up to reversal (e.g. xyz ~ zyx).
    """
    out = {}
    for order in ("".join(p) for p in permutations("xyz")):
        rot = euler_to_matrix(np.nan_to_num(np.asarray(angles, float)), order)
        geo = geodesic_deg(rot[:-1], rot[1:])
        out[order] = round(float(np.mean(geo > FAIL_GEODESIC_DEG)), 6)
    return out


# ----------------------------------------------------------------------------------------------
# A6b: the authors' detector


def detect_reference(x, threshold: float, shift: int = PREDICTED_LABEL_SHIFT_FRAMES) -> np.ndarray:
    """Literal re-implementation of GesturalBackchannel.ipynb (shift=1 keeps its off-by-one).

    shift=0 is the corrected variant (counts and marks frames a..b between stable frames a, b).
    Frames whose neighbourhood holds a NaN get no state (an addition: the released data has none).
    """
    x = [float(v) for v in x]
    n = len(x)
    states = [None] * n
    for i in range(1, n - 1):
        hood = x[max(0, i - 2) : min(n - 1, i + 2) + 1]
        if any(v != v for v in hood):
            continue
        hi, lo = max(hood), min(hood)
        if hi - lo <= threshold:
            states[i] = "stable"
        elif x[i] in (hi, lo):
            states[i] = "extreme"
        else:
            states[i] = "transient"
    out = np.zeros(n, dtype=int)
    stable = [i for i in range(n) if states[i] == "stable"]
    for a, b in zip(stable, stable[1:], strict=False):
        count_range = range(a + shift, min(b + shift, n - 1) + 1)
        count = sum(1 for i in count_range if states[i] == "extreme")
        if count < 2:
            continue
        values = [x[i] for i in range(a, b + 1) if states[i] == "extreme"]
        if all(abs(values[j] - values[j + 1]) > threshold for j in range(len(values) - 1)):
            for i in count_range:
                out[i] = 1
    return out


def detector_states(x: np.ndarray, threshold: float) -> np.ndarray:
    """0 none, 1 stable, 2 extreme, 3 transient (vectorised; equal to the reference)."""
    x = np.asarray(x, float)
    n = len(x)
    states = np.zeros(n, dtype=np.int8)
    if n < 3:
        return states
    pad = np.concatenate([[np.nan, np.nan], x, [np.nan, np.nan]])
    win = sliding_window_view(pad, 5)
    # Out-of-range neighbours are dropped (padding), but a real NaN voids the state.
    real = sliding_window_view(np.concatenate([[0, 0], np.isnan(x).astype(int), [0, 0]]), 5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows
        hi, lo = np.nanmax(win, axis=1), np.nanmin(win, axis=1)
    ok = real.sum(axis=1) == 0
    stable = ok & (hi - lo <= threshold)
    extreme = ok & ~stable & ((x == hi) | (x == lo))
    transient = ok & ~stable & ~extreme
    states[stable], states[extreme], states[transient] = 1, 2, 3
    states[0] = states[-1] = 0
    return states


def detect(
    x: np.ndarray, threshold: float, shift: int = PREDICTED_LABEL_SHIFT_FRAMES
) -> np.ndarray:
    """Fast equivalent of `detect_reference`."""
    x = np.asarray(x, float)
    n = len(x)
    states = detector_states(x, threshold)
    out = np.zeros(n, dtype=int)
    stable = np.flatnonzero(states == 1)
    is_ext = states == 2
    cum = np.concatenate([[0], np.cumsum(is_ext)])
    for a, b in zip(stable[:-1], stable[1:], strict=True):
        if b - a < 2:
            continue
        lo, hi = a + shift, min(b + shift, n - 1)
        if cum[hi + 1] - cum[lo] < 2:
            continue
        idx = np.flatnonzero(is_ext[a : b + 1]) + a
        if np.all(np.abs(np.diff(x[idx])) > threshold):
            out[lo : hi + 1] = 1
    return out


def _runs(binary: np.ndarray) -> list[tuple[int, int]]:
    x = np.asarray(binary).astype(bool).astype(np.int8)
    edges = np.diff(np.concatenate(([0], x, [0])))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True))


def agreement(released: np.ndarray, detected: np.ndarray) -> dict:
    """Frame agreement, Cohen's kappa and episode precision/recall/F1 (overlap >= 1 frame)."""
    r = np.asarray(released).astype(bool)
    d = np.asarray(detected).astype(bool)
    n = min(len(r), len(d))
    r, d = r[:n], d[:n]
    acc = float(np.mean(r == d)) if n else float("nan")
    pr, pd_ = r.mean(), d.mean()
    pe = pr * pd_ + (1 - pr) * (1 - pd_)
    kappa = float((acc - pe) / (1 - pe)) if pe < 1 else 1.0
    er, ed = _runs(r), _runs(d)

    def hit(eps, other):
        return sum(1 for s, e in eps if other[s:e].any())

    recall = hit(er, d) / len(er) if er else None
    precision = hit(ed, r) / len(ed) if ed else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision and recall
        else (0.0 if er or ed else None)
    )
    return {
        "frame_agreement": round(acc, 5),
        "kappa": round(kappa, 5),
        "episodes_released": len(er),
        "episodes_detected": len(ed),
        "episode_precision": None if precision is None else round(precision, 4),
        "episode_recall": None if recall is None else round(recall, 4),
        "episode_f1": None if f1 is None else round(f1, 4),
    }


def reproduction(released: np.ndarray, raw: np.ndarray, repaired: np.ndarray | None = None) -> dict:
    """A6b, report only: agreement for every threshold x shift x input combination."""
    inputs = {"raw": raw} | ({} if repaired is None else {"repaired": repaired})
    out = {}
    for name, series in inputs.items():
        for thr in DETECTOR_THRESHOLDS_DEG:
            for shift in (0, 1):
                key = f"{name}_thr{thr:g}_shift{shift}"
                out[key] = agreement(released, detect(series, thr, shift))
    best = max(out, key=lambda k: (out[k]["kappa"], out[k]["frame_agreement"]))
    return {"configurations": out, "best": best}


# ----------------------------------------------------------------------------------------------
# A6a: label vs head-motion lag


def motion_signal(component: np.ndarray) -> np.ndarray:
    """|central difference| in deg/s; NaN where a neighbour is missing (masked)."""
    c = np.asarray(component, float)
    m = np.full(len(c), np.nan)
    m[1:-1] = np.abs(c[2:] - c[:-2]) * FPS / 2
    return m


def label_motion_lags(labels: np.ndarray, motion: np.ndarray) -> dict:
    """Whole-file and thirds peaks of r(labels[t + L], motion[t])."""
    labels = np.asarray(labels, float)
    search = round(SEARCH_S * FPS)
    whole = a5.peak(*a5.masked_corr_profile(labels, motion, 0, search))
    n = min(len(labels), len(motion))
    third = n // 3

    def seg(lo, hi):
        valid = int(np.isfinite(motion[lo:hi]).sum())
        prof = a5.masked_corr_profile(
            labels, motion[lo:hi], lo, search, round(a5.MIN_OVERLAP * valid)
        )
        return a5.peak(*prof)

    return {"whole": whole, "first_third": seg(0, third), "last_third": seg(n - third, n)}


def shift_labels(labels: np.ndarray, seconds: float) -> np.ndarray:
    """In-memory copy whose labels come `seconds` later (zero padding)."""
    k = round(seconds * FPS)
    lab = np.asarray(labels)
    out = np.zeros_like(lab)
    if k >= 0:
        out[k:] = lab[: len(lab) - k]
    else:
        out[:k] = lab[-k:]
    return out


def a6a_verdict(lags: dict, episodes: int, unmasked_s: float, sensitive: bool | None) -> dict:
    """verified, warning, inconclusive or untestable. A6 never excludes (protocol §5)."""
    whole, first, last = lags["whole"], lags["first_third"], lags["last_third"]
    base = {"episodes": episodes, "unmasked_s": round(unmasked_s, 1)}
    if episodes < MIN_EPISODES or unmasked_s < MIN_UNMASKED_S:
        return base | {"status": "untestable", "reasons": ["too few episodes or too little data"]}
    if not whole["clear"]:
        return base | {"status": "inconclusive", "reasons": ["no clear whole-file match"]}
    lag_frames = round(whole["lag_s"] * FPS)
    base |= {
        "lag_s": whole["lag_s"],
        "lag_frames": lag_frames,
        # Informational: the lag estimate carries a shape-dependent +-1 frame bias (synthetic
        # study), so the one-frame shift itself is tested by the exact reproduction in A6b.
        "consistent_with_predicted_shift": abs(lag_frames - PREDICTED_LABEL_SHIFT_FRAMES) <= 1,
    }
    if sensitive is False:
        return base | {"status": "inconclusive", "reasons": ["injected offset not recovered"]}
    reasons = []
    if abs(whole["lag_s"]) > WARN_S:
        reasons.append(f"lag {whole['lag_s']:+.3f} s above 0.1 s")
    if first["clear"] and last["clear"]:
        change = round(last["lag_s"] - first["lag_s"], 3)
        base["thirds_change_s"] = change
        if abs(change) > CHANGE_WARN_S:
            reasons.append(f"lag changes by {change:+.3f} s between thirds")
    return base | {"status": "warning" if reasons else "verified", "reasons": reasons}


def a6a(labels: np.ndarray, angles: np.ndarray, offsets, gesture: str) -> dict:
    """A6a for one recording and gesture: lags, positive control and verdict.

    Returns the A6a result, the quality summary, and the truncated labels and repaired component
    that A6b needs.
    """
    q = head_quality(angles, offsets)
    col = HEAD_COLS.index(GESTURE_COLUMNS[gesture])
    motion = motion_signal(q["canonical"][:, col])
    labels = np.asarray(labels)
    n = min(len(labels), len(motion))
    labels, motion = labels[:n], motion[:n]
    lags = label_motion_lags(labels, motion)
    sensitive = None
    if lags["whole"]["clear"]:
        moved = a5.peak(
            *a5.masked_corr_profile(
                shift_labels(labels, INJECTED_OFFSET_S).astype(float),
                motion,
                0,
                round(SEARCH_S * FPS),
            )
        )
        target = lags["whole"]["lag_s"] + INJECTED_OFFSET_S
        sensitive = bool(moved["clear"] and abs(moved["lag_s"] - target) <= 1.5 / FPS)
    unmasked = float(np.isfinite(motion).sum()) / FPS
    verdict = a6a_verdict(lags, len(_runs(labels)), unmasked, sensitive)
    return {
        "quality": {k: q[k] for k in ("wrap_events", "flip_events", "masked_share", "category")},
        "a6a": lags | {"sensitive_to_1s": sensitive, "verdict": verdict},
        "_labels": labels,
        "_repaired": q["canonical"][:n, col],
    }


def assess_gesture(labels: np.ndarray, angles: np.ndarray, offsets, gesture: str) -> dict:
    """A6a and A6b for one recording and gesture (labels: released 0/1 column)."""
    out = a6a(labels, angles, offsets, gesture)
    labels, repaired = out.pop("_labels"), out.pop("_repaired")
    raw = np.asarray(angles, float)[: len(labels), HEAD_COLS.index(GESTURE_COLUMNS[gesture])]
    return out | {"a6b": reproduction(labels, raw, repaired)}


def negative_control_pairs(keys) -> list[tuple]:
    """E7 pairing: (head recording, label donor) with the donor from a DIFFERENT session.

    keys are (session, slot) tuples. Partners in one conversation can nod at the same moments, so
    a donor from the same session is not an unrelated control. Each recording gets the next
    recording in sorted order that belongs to another session (deterministic, never itself).
    Lengths are not matched: A6a truncates to the shorter of the two series.
    """
    keys = sorted(keys)
    if len({k[0] for k in keys}) < 2:
        raise ValueError("the negative control needs recordings from at least two sessions")
    pairs = []
    for i, key in enumerate(keys):
        for step in range(1, len(keys)):
            donor = keys[(i + step) % len(keys)]
            if donor[0] != key[0]:
                pairs.append((key, donor))
                break
    return pairs


def negative_control(recordings: dict, gesture: str) -> dict:
    """E7: another recording's labels against this recording's head motion (A6a only).

    recordings: {(session, slot): (labels, angles, offsets)}. Returns matched and control A6a
    statuses and whether the control discriminates (no control may come out verified).
    """
    matched = {
        key: a6a(lab, ang, off, gesture)["a6a"]["verdict"]["status"]
        for key, (lab, ang, off) in recordings.items()
    }
    controls = {}
    for head_key, donor_key in negative_control_pairs(recordings):
        _, angles, offsets = recordings[head_key]
        labels = recordings[donor_key][0]
        verdict = a6a(labels, angles, offsets, gesture)["a6a"]["verdict"]
        controls[f"{head_key[0]} {head_key[1]} <- labels of {donor_key[0]} {donor_key[1]}"] = (
            verdict["status"]
        )
    return {
        "gesture": gesture,
        "matched": {f"{k[0]} {k[1]}": v for k, v in sorted(matched.items())},
        "controls": controls,
        "discriminates": negative_control_discriminates(list(controls.values())),
    }


def negative_control_discriminates(control_statuses: list[str]) -> bool | None:
    """False if any mismatched-label control verifies: then no A6a result counts as verified."""
    if not control_statuses:
        return None
    return "verified" not in control_statuses


# ----------------------------------------------------------------------------------------------
# A6c: exploratory gaze vs head coupling (report only)


def head_speed(angles: np.ndarray, variant: str = "geodesic") -> np.ndarray:
    """log10(1 + head angular speed in deg/s); NaN on masked frames.

    geodesic:       rotation per frame under the authors' convention (convention-dependent)
    component_norm: norm of wrap-corrected component changes (no axis meaning assumed)
    """
    angles = np.asarray(angles, float)
    if variant == "geodesic":
        q = head_quality(angles)
        speed = q["geodesic_deg"] * FPS
        speed[q["mask"]] = np.nan
    elif variant == "component_norm":
        d = np.full((len(angles), 3), np.nan)
        d[1:] = np.diff(angles, axis=0)
        d -= 360.0 * np.round(d / 360.0)
        speed = np.linalg.norm(d, axis=1) * FPS
        speed[np.abs(d).max(axis=1) > JUMP_DEG] = np.nan
    else:
        raise ValueError(variant)
    return np.log10(speed + 1.0)


def gaze_head_coupling(gaze: np.ndarray, angles: np.ndarray) -> dict:
    """Peak of r(gaze speed[t + L], head speed[t]) for both head-speed variants. Report only."""
    g = a5.log_gaze_speed(gaze)
    out = {}
    for variant in ("geodesic", "component_norm"):
        h = head_speed(angles, variant)
        n = min(len(g), len(h))
        lags, prof = a5.masked_corr_profile(g[:n], h[:n], 0, round(A6C_SEARCH_S * FPS))
        out[variant] = a5.peak(lags, prof)
    return out


# ----------------------------------------------------------------------------------------------
# Synthetic recordings (tests and protocol examples)


def gesture_wave(amplitude: float, half_period: int, cycles: int, shape: str = "triangle"):
    """One gesture: `cycles` full oscillations of +-amplitude degrees, starting and ending at rest.

    triangle: straight ramps, sharp turning points. The authors' detector sees a turning point as
    'extreme' only if the 5-frame range around it exceeds the threshold, i.e. 2 * slope per frame
    > threshold, with slope = 2 * amplitude / half_period (amplitude / half_period on the first and
    last ramps).
    sine: smooth turning points; their 5-frame range is amplitude * (1 - cos(2 pi * 2 / period)),
    so slow or small sinusoidal nods have 'stable' peaks and are not detected.
    """
    period = 2 * half_period
    t = np.arange(cycles * period + 1)
    if shape == "sine":
        return amplitude * np.sin(2 * np.pi * t / period)
    phase = (t / period) % 1.0
    tri = np.where(phase < 0.25, 4 * phase, np.where(phase < 0.75, 2 - 4 * phase, 4 * phase - 4))
    return amplitude * tri


def simulate_head(seconds: float = 600.0, n_nods: int = 60, n_shakes: int = 40, seed: int = 0):
    """Head angles (n, 3) with slow drift, nods on y (col 31) and shakes on z (col 32).

    Gestures are triangle waves with slopes of 3-5 degrees per frame (detected at 2 and 5 degrees).
    """
    rng = np.random.default_rng(seed)
    n = round(seconds * FPS)
    t = np.arange(n) / FPS
    ang = np.zeros((n, 3))
    ang[:, 2] = 15 * np.sin(2 * np.pi * t / 47.0) + 5 * np.sin(2 * np.pi * t / 13.0)
    ang[:, 1] = -10 + 3 * np.sin(2 * np.pi * t / 31.0)
    ang[:, 0] = 2 * np.sin(2 * np.pi * t / 23.0)
    starts = np.sort(rng.choice(np.arange(5 * FPS, n - 5 * FPS, 2 * FPS), n_nods + n_shakes, False))
    kinds = rng.permutation([1] * n_nods + [2] * n_shakes)
    for s, k in zip(starts, kinds, strict=True):
        half = int(rng.integers(8, 13))  # 2.3-3.75 Hz
        wave = gesture_wave(half * rng.uniform(1.5, 2.5), half, int(rng.integers(1, 4)))
        ang[s : s + len(wave), k] += wave
    ang += rng.normal(0, 0.05, ang.shape)
    offsets = np.tile([0.0, 0.0, 330.0], (n, 1)) + rng.normal(0, 2.0, (n, 3))
    return ang, offsets


def with_branch_flip(angles: np.ndarray, start: int, end: int) -> np.ndarray:
    """Same rotations, other Euler branch: (x + 180, 180 - y, z + 180) under the authors' order."""
    out = np.asarray(angles, float).copy()
    out[start:end, 0] += 180.0
    out[start:end, 1] = 180.0 - out[start:end, 1]
    out[start:end, 2] += 180.0
    return out


def with_wrap(angles: np.ndarray, start: int, component: int, turns: int = 1) -> np.ndarray:
    out = np.asarray(angles, float).copy()
    out[start:, component] += 360.0 * turns
    return out


def with_fit_failure(angles, offsets, start: int, end: int, seed: int = 5):
    rng = np.random.default_rng(seed)
    a, o = np.asarray(angles, float).copy(), np.asarray(offsets, float).copy()
    a[start:end] = rng.uniform(-400, 400, (end - start, 3))
    o[start:end, 2] += rng.uniform(300, 700, end - start)
    return a, o


def vor_gaze(angles: np.ndarray, lag_s: float = 0.0, seed: int = 7) -> np.ndarray:
    """Head-relative gaze that counter-rotates against head yaw and pitch (VOR), plus noise."""
    rng = np.random.default_rng(seed)
    gaze = np.column_stack([-angles[:, 2], -angles[:, 1]]).astype(float)
    gaze += rng.normal(0, 0.2, gaze.shape) - gaze.mean(axis=0)
    k = round(lag_s * FPS)
    if k > 0:
        gaze = np.vstack([np.repeat(gaze[:1], k, axis=0), gaze[:-k]])
    return gaze


# ----------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reviewed-by", help="independent reviewer (needed for real data)")
    args = parser.parse_args(argv)
    if not args.reviewed_by:
        raise SystemExit(
            "A6 criteria are a proposal pending independent review. "
            "Record the review in MOCAP_GESTURE_ALIGNMENT_PROTOCOL.md, then pass --reviewed-by."
        )
    raise SystemExit("The real-data A6 run is not implemented until the protocol is approved.")


if __name__ == "__main__":
    main()
