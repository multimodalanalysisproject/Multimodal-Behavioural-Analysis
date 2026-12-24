"""Webcam gaze noise: target script, target presenter, measurement and noise model (Phase 4).

Roadmap Phase 4: "Measure webcam gaze noise (for the Phase 6 augmentation)". Phase 6 adds noise
"at the level we measure for our webcam estimator" to Multi-TPC gaze in a degradation experiment
(SYSTEM_ARCHITECTURE.md §5.4). This module defines that level and how it is measured
(WEBCAM_GAZE_NOISE.md).

What is measured, from a live session in which the participant fixates known screen targets while
`webcam_gaze` runs WITH an evaluated gaze model:
- precision (frame-to-frame noise) inside each fixation, in degrees of camera-frame gaze:
  RMS sample-to-sample (RMS-S2S) and the RMS deviation from the fixation's mean direction
  (STD), per axis and combined, plus the lag-1 autocorrelation per axis (noise is not white);
- data loss: the share of grid slots without gaze, and the length of the gaps;
- the effective frame rate;
- accuracy against the targets (optional; needs the screen geometry, which is approximate).

Nothing here touches a camera. The presenter only draws dots on the screen (OpenCV window) and
logs when each dot appeared (`time.monotonic()`), exactly like `blink_validation cue`.

Synthetic data (`simulate_ar1`, `degrade_gaze`) is for tests and for Phase 6 degradation; a
report built from synthetic data is never a webcam measurement. `measure_files` refuses a
session without a registered gaze model.

Commands:
    python -m mba_ml.features.eye.gaze_noise schedule
    python -m mba_ml.features.eye.gaze_noise present --screen-px 1920 1080 --output targets.json
    python -m mba_ml.features.eye.gaze_noise measure --targets targets.json --session <dir> \
        [--screen-mm W H --camera-offset-mm D] --output noise.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from mba_ml.features.eye.mpiifacegaze_prep import pitch_yaw_to_vectors, vectors_to_pitch_yaw

TARGET_SCHEMA = "mba-gaze-targets/1"
NOISE_SCHEMA = "mba-webcam-gaze-noise/1"
SCRIPT_VERSION = "mba-gaze-noise/1"
SCRIPT_SEED = 20261224
GRID_FRACTIONS = (0.1, 0.5, 0.9)  # target positions, fraction of screen width / height
REPEATS = 2
DWELL_S = 3.0
INTRO_S = 5.0

# A session is usable for a noise estimate only if these hold (WEBCAM_GAZE_NOISE.md §5).
MIN_VALID_FIXATIONS = 12  # of 18


@dataclass(frozen=True)
class MeasureConfig:
    settle_s: float = 0.8  # samples right after a target appears are the saccade, not noise
    min_valid_fraction: float = 0.7  # of the frames in the window must carry gaze
    min_samples: int = 30  # at 30 fps: 1 s of gaze
    max_face_motion_mm: float = 20.0  # face-centre movement within the window
    gap_factor: float = 1.5  # consecutive samples further apart than this x 1/fps are not S2S

    def __post_init__(self) -> None:
        if self.settle_s < 0 or not 0 < self.min_valid_fraction <= 1 or self.min_samples < 3:
            raise ValueError("invalid measurement settings")


@dataclass(frozen=True)
class ScreenGeometry:
    """Approximate screen position for accuracy: the screen lies in the camera's x-y plane
    (z = 0), centred horizontally under the camera, its top edge `camera_offset_mm` below the
    lens. Camera frame: x right, y down, z forward. Laptop screens are tilted and webcams are not
    exactly in the screen plane, so accuracy from this geometry is approximate (§6)."""

    width_mm: float
    height_mm: float
    width_px: int
    height_px: int
    camera_offset_mm: float

    def __post_init__(self) -> None:
        if min(self.width_mm, self.height_mm, self.width_px, self.height_px) <= 0:
            raise ValueError("screen size must be positive")
        if self.camera_offset_mm < 0:
            raise ValueError("camera_offset_mm is the distance from the lens down to the screen")

    def target_mm(self, u_frac: float, v_frac: float) -> np.ndarray:
        return np.array([(u_frac - 0.5) * self.width_mm,
                         self.camera_offset_mm + v_frac * self.height_mm, 0.0])  # fmt: skip


# ----------------------------------------------------------------------------------------------
# Target script and presenter (screen only; no camera)


def build_targets(seed: int = SCRIPT_SEED) -> list[dict]:
    """9 positions x 2 repeats in a fixed shuffled order, one every DWELL_S after INTRO_S."""
    grid = [(u, v) for v in GRID_FRACTIONS for u in GRID_FRACTIONS]
    order = np.random.default_rng(seed).permutation(np.tile(np.arange(len(grid)), REPEATS))
    return [
        {"index": i, "position": int(k), "u_frac": grid[k][0], "v_frac": grid[k][1],
         "planned_s": round(INTRO_S + i * DWELL_S, 3), "dwell_s": DWELL_S}
        for i, k in enumerate(order)
    ]  # fmt: skip


def targets_sha256(targets: list[dict]) -> str:
    return hashlib.sha256(json.dumps(targets, sort_keys=True).encode()).hexdigest()


def run_targets(
    targets: list[dict],
    show: Callable[[float | None, float | None], bool],
    clock: Callable[[], float] = time.monotonic,
    screen_px: tuple[int, int] | None = None,
) -> dict:
    """Show each target at its planned time; log when it appeared. `show(u, v)` draws a dot at a
    screen fraction (None, None: blank screen) and returns False if the user aborted. It is
    called repeatedly, so it also keeps the window responsive."""
    log = {"schema": TARGET_SCHEMA, "script": SCRIPT_VERSION,
           "script_sha256": targets_sha256(targets), "clock": "time.monotonic",
           "screen_px": list(screen_px) if screen_px else None, "events": [],
           "completed": False}  # fmt: skip
    start = clock()
    log["started_monotonic_s"] = round(start, 6)
    pending = list(targets)
    end = start + targets[-1]["planned_s"] + targets[-1]["dwell_s"]
    current = (None, None)
    while clock() < end:
        if pending and clock() >= start + pending[0]["planned_s"]:
            e = pending.pop(0)
            current = (e["u_frac"], e["v_frac"])
            if not show(*current):
                return log
            log["events"].append(e | {"monotonic_s": round(clock(), 6)})
            continue
        if not show(*current):
            return log
    log["completed"] = True
    return log


def _opencv_display(screen_px: tuple[int, int], radius: int = 12) -> Callable:  # pragma: no cover
    """Full-screen dot display (interactive; not used by tests). Esc aborts."""
    import cv2

    w, h = screen_px
    name = "gaze targets"
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def show(u, v):
        img = np.zeros((h, w, 3), np.uint8)
        if u is not None:
            c = (round(u * (w - 1)), round(v * (h - 1)))
            cv2.circle(img, c, radius, (255, 255, 255), -1)
            cv2.circle(img, c, 3, (0, 0, 0), -1)
        cv2.imshow(name, img)
        return cv2.waitKey(5) != 27

    return show


# ----------------------------------------------------------------------------------------------
# Measurement


def _angles_to_unit(pitch: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    return pitch_yaw_to_vectors(np.column_stack([pitch, yaw]))


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1.0, 1.0)))


def _lag1(x: np.ndarray, consecutive: np.ndarray) -> float | None:
    """Lag-1 autocorrelation over consecutive pairs only (no pair across a gap)."""
    d = x - x.mean()
    a, b = d[:-1][consecutive], d[1:][consecutive]
    den = float((d**2).mean())
    if len(a) < 3 or den == 0:
        return None
    return float((a * b).mean() / den)


def fixation_metrics(
    window: pd.DataFrame, fps: float, cfg: MeasureConfig, target_mm: np.ndarray | None = None
) -> dict:
    """Precision (and accuracy, given a target point) of one fixation window."""
    valid = window[(window["status"] == "ok") & window["pitch_cam_deg"].notna()
                   & window["yaw_cam_deg"].notna()]  # fmt: skip
    n_rows, n = len(window), len(valid)
    out: dict = {"frames": n_rows, "samples": n, "valid_fraction": round(n / n_rows, 4)
                 if n_rows else 0.0, "rejected": []}  # fmt: skip
    if n_rows == 0 or n / n_rows < cfg.min_valid_fraction:
        out["rejected"].append("too_few_valid_frames")
    if n < cfg.min_samples:
        out["rejected"].append("too_few_samples")
    fc = valid[["face_center_x_mm", "face_center_y_mm", "face_center_z_mm"]].to_numpy(float)
    if n and np.isfinite(fc).all():
        motion = float(np.linalg.norm(fc - np.median(fc, axis=0), axis=1).max())
        out["face_motion_mm"] = round(motion, 2)
        if motion > cfg.max_face_motion_mm:
            out["rejected"].append("head_moved")
    if out["rejected"] and n < 3:
        return out
    p, y = valid["pitch_cam_deg"].to_numpy(float), valid["yaw_cam_deg"].to_numpy(float)
    v = _angles_to_unit(p, y)
    mean_dir = v.mean(0)
    dev = _angle_deg(v, np.broadcast_to(mean_dir, v.shape))
    t = valid["timestamp_s"].to_numpy(float)
    consecutive = np.diff(t) <= cfg.gap_factor / fps
    s2s = _angle_deg(v[1:], v[:-1])[consecutive]
    out |= {
        "std_deg": round(float(np.sqrt((dev**2).mean())), 4),
        "std_pitch_deg": round(float(p.std()), 4),
        "std_yaw_deg": round(float(y.std()), 4),
        "rms_s2s_deg": round(float(np.sqrt((s2s**2).mean())), 4) if len(s2s) else None,
        "rms_s2s_pitch_deg": round(float(np.sqrt((np.diff(p)[consecutive] ** 2).mean())), 4)
        if consecutive.any() else None,
        "rms_s2s_yaw_deg": round(float(np.sqrt((np.diff(y)[consecutive] ** 2).mean())), 4)
        if consecutive.any() else None,
        "lag1_pitch": _lag1(p, consecutive),
        "lag1_yaw": _lag1(y, consecutive),
    }  # fmt: skip
    if target_mm is not None and np.isfinite(fc).all():
        truth = target_mm[None] - fc  # gaze vector: from the face centre to the target
        err = _angle_deg(v, truth)
        true_py = vectors_to_pitch_yaw(truth)
        out |= {
            "accuracy_deg": round(float(err.mean()), 4),
            "offset_pitch_deg": round(float((p - true_py[:, 0]).mean()), 4),
            "offset_yaw_deg": round(float((y - true_py[:, 1]).mean()), 4),
        }
    return out


def gap_stats(frames: pd.DataFrame, fps: float) -> dict:
    """Data loss on a uniform grid at `fps` (frames placed by timestamp, as webcam_gaze.to_grid).
    A slot has gaze if a frame in it has status ok; runs of slots without gaze are gaps."""
    t = frames["timestamp_s"].to_numpy(float)
    if len(t) == 0:
        return {"slots": 0, "missing_ratio": None, "gaps": 0, "gap_s": None}
    slots = np.round((t - t[0]) * fps).astype(int)
    has = np.zeros(slots.max() + 1, bool)
    ok = ((frames["status"] == "ok") & frames["pitch_cam_deg"].notna()).to_numpy()
    has[slots[ok]] = True
    edges = np.diff(np.concatenate([[0], (~has).astype(int), [0]]))
    lengths = (np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)) / fps
    q = (
        (lambda p_: round(float(np.quantile(lengths, p_)), 4))
        if len(lengths)
        else (lambda p_: None)
    )
    return {
        "slots": int(len(has)),
        "missing_ratio": round(float((~has).mean()), 4),
        "gaps": int(len(lengths)),
        "gap_s": {"median": q(0.5), "p90": q(0.9), "max": q(1.0),
                  "mean": round(float(lengths.mean()), 4) if len(lengths) else None},
    }  # fmt: skip


def _median(values: list) -> float | None:
    v = [x for x in values if x is not None]
    return round(float(np.median(v)), 4) if v else None


def measure_session(
    frames: pd.DataFrame,
    target_log: dict,
    origin_monotonic_s: float,
    fps: float,
    geometry: ScreenGeometry | None = None,
    config: MeasureConfig | None = None,
) -> dict:
    """Per-fixation precision (and accuracy), session data loss and the Phase 6 parameters."""
    cfg = config or MeasureConfig()
    if target_log.get("schema") != TARGET_SCHEMA:
        raise ValueError(f"not a target log ({TARGET_SCHEMA})")
    events = target_log["events"]
    t = frames["timestamp_s"].to_numpy(float)
    fixations = []
    for i, e in enumerate(events):
        onset = e["monotonic_s"] - origin_monotonic_s
        end = (events[i + 1]["monotonic_s"] - origin_monotonic_s if i + 1 < len(events)
               else onset + e["dwell_s"])  # fmt: skip
        w = frames[(t >= onset + cfg.settle_s) & (t < end)]
        target = geometry.target_mm(e["u_frac"], e["v_frac"]) if geometry else None
        m = fixation_metrics(w, fps, cfg, target)
        fixations.append(
            {
                "index": e["index"],
                "position": e["position"],
                "window_s": [round(onset + cfg.settle_s, 3), round(end, 3)],
                **m,
            }
        )
    valid = [f for f in fixations if not f["rejected"]]
    span = frames[(t >= events[0]["monotonic_s"] - origin_monotonic_s)] if events else frames
    times = span["timestamp_s"].to_numpy(float)
    duration = float(times[-1] - times[0]) if len(times) > 1 else 0.0
    loss = gap_stats(span, fps)
    precision = {k: _median([f.get(k) for f in valid]) for k in (
        "std_deg", "std_pitch_deg", "std_yaw_deg", "rms_s2s_deg", "rms_s2s_pitch_deg",
        "rms_s2s_yaw_deg", "lag1_pitch", "lag1_yaw")}  # fmt: skip
    accuracy = None
    if geometry is not None:
        accuracy = {k: _median([f.get(k) for f in valid])
                    for k in ("accuracy_deg", "offset_pitch_deg", "offset_yaw_deg")}  # fmt: skip
        accuracy["geometry"] = asdict(geometry)
        accuracy["note"] = "approximate: assumes the screen in the camera's x-y plane (§6)"
    usable = len(valid) >= MIN_VALID_FIXATIONS
    return {
        "fixations": {
            "planned": len(events),
            "valid": len(valid),
            "rejected": {
                r: sum(r in f["rejected"] for f in fixations)
                for r in ("too_few_valid_frames", "too_few_samples", "head_moved")
            },
            "per_fixation": fixations,
        },  # fmt: skip
        "precision": precision,
        "accuracy": accuracy,
        "data_loss": loss,
        "effective_fps": round((len(times) - 1) / duration, 3) if duration > 0 else None,
        "usable": usable,
        "usable_rule": f">= {MIN_VALID_FIXATIONS} of {len(events)} fixations valid",
        "augmentation_parameters": augmentation_parameters(precision, loss, duration, times)
        if usable
        else None,
        "settings": asdict(cfg),
    }


def augmentation_parameters(precision: dict, loss: dict, duration: float, times) -> dict:
    """The Phase 6 noise model: AR(1) per axis with the measured SD and lag-1 coefficient,
    sampling at the effective rate and gaps with the measured missing ratio and mean length."""
    eff = round((len(times) - 1) / duration, 3) if duration > 0 else None
    return {
        "model": "per-axis AR(1) noise + two-state gaps (gaze_noise.degrade_gaze)",
        "sd_deg": {"pitch": precision["std_pitch_deg"], "yaw": precision["std_yaw_deg"]},
        "ar1_phi": {"pitch": precision["lag1_pitch"], "yaw": precision["lag1_yaw"]},
        "effective_fps": eff,
        "missing_ratio": loss["missing_ratio"],
        "mean_gap_s": loss["gap_s"]["mean"] if loss["gap_s"] else None,
        "axis_note": "Multi-TPC column order is unresolved (I-4): apply the larger SD to both "
        "axes unless the order is resolved",
    }


def measure_files(
    targets_path: Path,
    session_dir: Path,
    geometry: ScreenGeometry | None = None,
    offset_s: float | None = None,
    allow_unregistered: bool = False,
) -> dict:
    """Measure a real session. Refuses a session run without a gaze model, and (unless
    allow_unregistered, for development only) one whose model is not from the registry."""
    quality = json.loads((Path(session_dir) / "quality.json").read_text())
    if quality.get("gaze_model_used") is False:
        raise ValueError("the session was run with --no-gaze: there is no gaze to measure")
    estimator = str(quality.get("estimator", ""))
    registered = estimator.startswith("registry:")
    if not registered and not allow_unregistered:
        raise ValueError(f"the gaze model is not a registered one ({estimator!r})")
    origin = offset_s if offset_s is not None else (quality.get("clock") or {}).get(
        "origin_monotonic_s")  # fmt: skip
    if origin is None:
        raise ValueError("the session has no live-camera clock origin; give --offset-s explicitly")
    log = json.loads(Path(targets_path).read_text())
    frames = pd.read_csv(Path(session_dir) / "frames.csv")
    fps = float((quality.get("grid") or {}).get("fps") or 30)
    result = measure_session(frames, log, float(origin), fps, geometry)
    return {
        "schema": NOISE_SCHEMA,
        "source": "live webcam session" if registered else "UNREGISTERED MODEL - development only",
        "valid_for_phase6": bool(registered and result["usable"] and log.get("completed")),
        "session": {"dir": str(session_dir), "estimator": estimator,
                    "camera": quality.get("camera"), "calibration": quality.get("calibration"),
                    "face_detected_ratio": quality.get("face_detected_ratio")},
        "target_log": {"path": str(targets_path), "completed": log.get("completed"),
                       "script": log.get("script"), "script_sha256": log.get("script_sha256")},
        "alignment": {"origin_monotonic_s": origin,
                      "source": "explicit --offset-s" if offset_s is not None
                      else "quality.json clock.origin_monotonic_s"},
        **result,
    }  # fmt: skip


# ----------------------------------------------------------------------------------------------
# Noise model (synthetic data and Phase 6 degradation; never a measurement)


def simulate_ar1(n: int, sd: float, phi: float, rng: np.random.Generator) -> np.ndarray:
    """Stationary AR(1) noise with marginal SD `sd` and lag-1 autocorrelation `phi`."""
    if not -1 < phi < 1 or sd < 0:
        raise ValueError("need |phi| < 1 and sd >= 0")
    e = rng.normal(0.0, 1.0, n)
    x = np.empty(n)
    x[0] = e[0] * sd
    scale = sd * np.sqrt(1 - phi**2)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + scale * e[i]
    return x


def simulate_gaps(n: int, missing_ratio: float, mean_gap_frames: float, rng) -> np.ndarray:
    """Boolean mask (True = missing) from a two-state Markov chain with the given stationary
    missing ratio and mean gap length (frames)."""
    if not 0 <= missing_ratio < 1 or mean_gap_frames < 1:
        raise ValueError("need 0 <= missing_ratio < 1 and mean_gap_frames >= 1")
    if missing_ratio == 0:
        return np.zeros(n, bool)
    p_end = 1.0 / mean_gap_frames
    p_start = missing_ratio * p_end / (1 - missing_ratio)
    u = rng.random(n)
    mask = np.zeros(n, bool)
    state = rng.random() < missing_ratio
    for i in range(n):
        mask[i] = state
        state = (u[i] >= p_end) if state else (u[i] < p_start)
    return mask


def degrade_gaze(
    gaze_deg: np.ndarray, fps_in: float, params: dict, rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    """Phase 6 degradation of an (N, 2) gaze series: resample to params['effective_fps'] (nearest
    earlier sample, causal), add per-axis AR(1) noise, blank gaps. Returns (series, fps_out).
    A sensitivity tool only: it does not make eye-tracker gaze look like webcam gaze."""
    g = np.asarray(gaze_deg, np.float64)
    fps_out = float(params["effective_fps"])
    if fps_out <= 0 or fps_out > fps_in:
        raise ValueError("effective_fps must be in (0, fps_in]")
    n_out = int(np.floor((len(g) - 1) * fps_out / fps_in)) + 1
    idx = np.floor(np.arange(n_out) * fps_in / fps_out).astype(int)
    out = g[idx].copy()
    for k, axis in enumerate(("pitch", "yaw")):
        out[:, k] += simulate_ar1(n_out, float(params["sd_deg"][axis]),
                                  float(params["ar1_phi"][axis]), rng)  # fmt: skip
    gap_frames = max(1.0, float(params["mean_gap_s"] or 0) * fps_out)
    out[simulate_gaps(n_out, float(params["missing_ratio"]), gap_frames, rng)] = np.nan
    return out, fps_out


# ----------------------------------------------------------------------------------------------
# Command line


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("schedule", help="print the fixed target script")
    pr = sub.add_parser("present", help="show the targets full screen and log them (no camera)")
    pr.add_argument("--screen-px", type=int, nargs=2, required=True, metavar=("W", "H"))
    pr.add_argument("--output", type=Path, required=True)
    me = sub.add_parser("measure", help="measure noise from a webcam_gaze session (gaze model)")
    me.add_argument("--targets", type=Path, required=True)
    me.add_argument("--session", type=Path, required=True)
    me.add_argument("--screen-mm", type=float, nargs=2, metavar=("W", "H"))
    me.add_argument("--screen-px", type=int, nargs=2, metavar=("W", "H"))
    me.add_argument("--camera-offset-mm", type=float)
    me.add_argument("--offset-s", type=float)
    me.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    if args.command == "schedule":
        targets = build_targets()
        print(json.dumps({"script": SCRIPT_VERSION, "sha256": targets_sha256(targets),
                          "duration_s": targets[-1]["planned_s"] + DWELL_S,
                          "targets": targets}, indent=1))  # fmt: skip
        return 0
    if args.command == "present":  # pragma: no cover - interactive
        if args.output.exists():
            print(f"error: {args.output} exists", file=sys.stderr)
            return 2
        log = run_targets(build_targets(), _opencv_display(tuple(args.screen_px)),
                          screen_px=tuple(args.screen_px))  # fmt: skip
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(log, indent=1) + "\n")
        return 0 if log["completed"] else 1
    geometry = None
    given = [args.screen_mm, args.screen_px, args.camera_offset_mm]
    if any(v is not None for v in given):
        if not all(v is not None for v in given):
            print("error: accuracy needs --screen-mm, --screen-px and --camera-offset-mm",
                  file=sys.stderr)  # fmt: skip
            return 2
        geometry = ScreenGeometry(*args.screen_mm, *args.screen_px, args.camera_offset_mm)
    try:
        result = measure_files(args.targets, args.session, geometry, args.offset_s)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    text = json.dumps(result, indent=1)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
