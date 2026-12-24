"""Cued-blink logger and scorer for the webcam test session (WEBCAM_TEST_SESSION_PROTOCOL.md).

No camera is used here, and nothing is recorded. The logger only prints prompts in the terminal
and writes the time each prompt was shown. The scorer reads files that `webcam_gaze` already wrote
(frames.csv, features.csv, quality.json).

Why cues: the pipeline saves no footage, so blinks cannot be annotated afterwards. Instead the
participant blinks, holds the eyes open or closes them when prompted, and the prompt times are the
reference. This gives:
- recall of cued blinks: a cued blink counts when the detector confirms a blink inside the response
  window after the cue (default 0.1-2.0 s; a blink is confirmed when the eye reopens);
- long closures: a 2 s closure should be reported as `long_closure` and not as a blink;
- hold-open windows: blinks detected while the participant was asked to keep the eyes open are an
  upper bound on false detections (the participant may still have blinked);
- blinks outside every window are reported but not scored: spontaneous blinks are real blinks, and
  without footage there is no reference for them. Precision is therefore NOT measured.
- the face-detected ratio per script segment (frames with a face / frames analysed, the same
  definition as the quality report).

Clock: the logger records `time.monotonic()`. For a live camera, webcam_gaze's quality.json holds
`clock.origin_monotonic_s`, the capture start on the same clock, so cue times convert to the frame
time axis as `t = cue_monotonic - origin`. Both programs must run on the same computer during the
same boot. For anything else, an explicit `--offset-s` is required.

Commands:
    python -m mba_ml.features.eye.blink_validation schedule
    python -m mba_ml.features.eye.blink_validation cue --output <cues.json>
    python -m mba_ml.features.eye.blink_validation score --cues <cues.json> --session <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np
import pandas as pd

from mba_ml.features.eye.blink import event_onsets

CUE_SCHEMA = "mba-blink-cues/1"
SCORE_SCHEMA = "mba-blink-score/1"
SCRIPT_VERSION = "mba-webcam-test/1"
SCRIPT_SEED = 20261224

# Frames that count as analysed, as in webcam_gaze.quality_report.
NOT_ANALYSED = ("frame_unavailable", "timestamp_not_increasing", "frame_size_mismatch",
                "detector_error")  # fmt: skip

# Fixed before any session (WEBCAM_TEST_SESSION_PROTOCOL.md section 6). Changing them after a
# session has been scored is not allowed.
ACCEPTANCE = {
    "face_detected_ratio_neutral_min": 0.95,
    "cued_blink_recall_min": 0.80,
    "long_closures_detected_min": 2,  # of 3
    "long_closures_reported_as_blink_max": 0,
    "blinks_in_hold_open_max": 2,  # over 3 x 5 s
}


@dataclass(frozen=True)
class ScoringConfig:
    blink_window_s: tuple[float, float] = (0.1, 2.0)  # after a blink cue
    hold_settle_s: float = 0.5  # hold-open windows start this long after the prompt
    closure_tail_s: float = 1.0  # after "open": long_closure must have started by then

    def __post_init__(self) -> None:
        lo, hi = self.blink_window_s
        if not 0 <= lo < hi or self.hold_settle_s < 0 or self.closure_tail_s < 0:
            raise ValueError("invalid scoring windows")


# ----------------------------------------------------------------------------------------------
# The fixed script


def build_schedule(seed: int = SCRIPT_SEED) -> list[dict]:
    """The test-session script as timed prompts: (segment, kind, prompt, planned_s)."""
    rng = np.random.default_rng(seed)
    events: list[dict] = []
    t = 0.0

    def add(segment: str, kind: str, prompt: str, at: float) -> None:
        events.append({"segment": segment, "kind": kind, "prompt": prompt,
                       "planned_s": round(at, 3)})  # fmt: skip

    add("neutral_1", "segment_start", "Look at the screen normally. Blink freely.", t)
    t += 30.0
    add("head_turns", "segment_start", "Head turns: follow each prompt slowly.", t)
    for direction in ("LEFT", "CENTRE", "RIGHT", "CENTRE", "UP", "CENTRE", "DOWN", "CENTRE"):
        add("head_turns", "head_turn", f"Turn your head {direction}", t)
        t += 4.0
    add("cued_blinks", "segment_start", "Blink ONCE each time BLINK appears.", t)
    t += 4.0
    for _ in range(10):
        add("cued_blinks", "blink_cue", "BLINK", t)
        t += float(rng.uniform(4.0, 7.0))
    add("hold_open", "segment_start", "Keep your eyes OPEN when asked.", t)
    t += 3.0
    for _ in range(3):
        add("hold_open", "hold_open_start", "Keep eyes OPEN (5 s)", t)
        t += 5.0
        add("hold_open", "hold_open_end", "Relax, blink freely", t)
        t += 5.0
    add("long_closures", "segment_start", "Close your eyes when asked, open when asked.", t)
    t += 3.0
    for _ in range(3):
        add("long_closures", "close_start", "CLOSE your eyes", t)
        t += 2.0
        add("long_closures", "close_end", "OPEN your eyes", t)
        t += 5.0
    add("neutral_2", "segment_start", "Look at the screen normally. Blink freely.", t)
    t += 30.0
    add("end", "session_end", "Done. Thank you.", t)
    return events


def schedule_sha256(events: list[dict]) -> str:
    return hashlib.sha256(json.dumps(events, sort_keys=True).encode()).hexdigest()


# ----------------------------------------------------------------------------------------------
# Logger (terminal prompts only; no camera)


def run_cues(
    events: list[dict],
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    out: TextIO = sys.stdout,
    bell: bool = True,
) -> dict:
    """Show each prompt at its planned time and log when it was actually shown.
    Ctrl-C stops cleanly; the log then says `completed: false`."""
    log = {
        "schema": CUE_SCHEMA,
        "script": SCRIPT_VERSION,
        "script_sha256": schedule_sha256(events),
        "clock": "time.monotonic",
        "started_monotonic_s": None,
        "events": [],
        "completed": False,
    }
    start = clock()
    log["started_monotonic_s"] = round(start, 6)
    try:
        for e in events:
            wait = start + e["planned_s"] - clock()
            if wait > 0:
                sleep(wait)
            shown = clock()
            out.write(("\a" if bell and e["kind"] != "segment_start" else "")
                      + f"[{shown - start:7.2f} s] {e['prompt']}\n")  # fmt: skip
            out.flush()
            log["events"].append(e | {"monotonic_s": round(shown, 6)})
        log["completed"] = True
    except KeyboardInterrupt:
        out.write("\nstopped: the cue log is incomplete\n")
    return log


# ----------------------------------------------------------------------------------------------
# Scorer


def _onsets(flags: pd.Series) -> np.ndarray:
    """Positions where a boolean series turns True (a long closure is True on every frame past
    the maximum blink length; one closure is one event). The same definition as the quality
    report's `long_closures` count: both use `blink.event_onsets`."""
    return event_onsets(flags)


def cue_times(log: dict, origin_monotonic_s: float) -> list[dict]:
    if log.get("schema") != CUE_SCHEMA:
        raise ValueError(f"not a cue log ({CUE_SCHEMA})")
    return [e | {"t_s": e["monotonic_s"] - origin_monotonic_s} for e in log["events"]]


def segment_face_ratios(frames: pd.DataFrame, cues: list[dict], end_s: float) -> dict:
    starts = [(c["segment"], c["t_s"]) for c in cues if c["kind"] in ("segment_start",
                                                                      "session_end")]  # fmt: skip
    out = {}
    t = frames["timestamp_s"].to_numpy()
    analysed = ~frames["status"].isin(NOT_ANALYSED).to_numpy()
    face = frames["face_detected"].astype(bool).to_numpy()
    for (name, a), (_, b) in zip(starts, [*starts[1:], ("end", end_s)], strict=False):
        if name == "end":
            continue
        m = (t >= a) & (t < b) & analysed
        out[name] = {
            "start_s": round(a, 3),
            "end_s": round(b, 3),
            "frames_analysed": int(m.sum()),
            "face_detected_ratio": round(float(face[m].mean()), 4) if m.any() else None,
        }
    return out


def score_session(
    log: dict,
    frames: pd.DataFrame,
    features: pd.DataFrame,
    origin_monotonic_s: float,
    config: ScoringConfig | None = None,
) -> dict:
    """Score one session; see the module docstring for what is and is not measured."""
    cfg = config or ScoringConfig()
    cues = cue_times(log, origin_monotonic_s)
    t_first, t_last = float(frames["timestamp_s"].min()), float(frames["timestamp_s"].max())
    blinks = features.loc[features["blink"].fillna(False).astype(bool), "time_s"].to_numpy()
    closures = features["time_s"].to_numpy()[_onsets(features["long_closure"])]
    used = np.zeros(len(blinks), bool)
    in_window = np.zeros(len(blinks), bool)

    def covered(a: float, b: float) -> bool:
        return t_first <= a and b <= t_last

    # cued blinks: one detection per cue, the earliest unused one in the window
    blink_cues = [c for c in cues if c["kind"] == "blink_cue"]
    hits, missed, not_covered = 0, [], 0
    lo, hi = cfg.blink_window_s
    for c in blink_cues:
        a, b = c["t_s"] + lo, c["t_s"] + hi
        if not covered(a, b):
            not_covered += 1
            continue
        w = (blinks >= a) & (blinks <= b)
        in_window |= w
        free = np.flatnonzero(w & ~used)
        if len(free):
            used[free[0]] = True
            hits += 1
        else:
            missed.append(round(c["t_s"], 3))
    scored = len(blink_cues) - not_covered

    # long closures: a long_closure must start between close_start and close_end + tail,
    # and no blink may be reported for that closure
    starts = [c for c in cues if c["kind"] == "close_start"]
    ends = [c for c in cues if c["kind"] == "close_end"]
    detected, as_blink, closure_scored = 0, 0, 0
    for s, e in zip(starts, ends, strict=False):
        a, b = s["t_s"], e["t_s"] + cfg.closure_tail_s
        if not covered(a, b):
            continue
        closure_scored += 1
        detected += int(((closures >= a) & (closures <= b)).any())
        w = (blinks >= a) & (blinks <= b)
        in_window |= w
        as_blink += int(w.any())

    # hold-open windows: detected blinks are an upper bound on false detections
    h_starts = [c for c in cues if c["kind"] == "hold_open_start"]
    h_ends = [c for c in cues if c["kind"] == "hold_open_end"]
    hold_blinks, hold_s = 0, 0.0
    for s, e in zip(h_starts, h_ends, strict=False):
        a, b = s["t_s"] + cfg.hold_settle_s, e["t_s"]
        if not covered(a, b) or b <= a:
            continue
        hold_s += b - a
        w = (blinks >= a) & (blinks <= b)
        in_window |= w
        hold_blinks += int(w.sum())

    recall = round(hits / scored, 4) if scored else None
    seg = segment_face_ratios(frames, cues, t_last)
    neutral = [seg[k]["face_detected_ratio"] for k in ("neutral_1", "neutral_2") if k in seg]
    result = {
        "cued_blinks": {
            "cues": len(blink_cues), "scored": scored, "not_covered_by_recording": not_covered,
            "detected": hits, "recall": recall, "missed_cue_times_s": missed,
            "window_s": list(cfg.blink_window_s),
        },
        "long_closures": {"cues": len(starts), "scored": closure_scored, "detected": detected,
                          "reported_as_blink": as_blink},
        "hold_open": {"windows": len(h_starts), "seconds_scored": round(hold_s, 3),
                      "blinks_detected": hold_blinks,
                      "note": "upper bound on false detections: the participant may have blinked"},
        "blinks_outside_windows": {
            "count": int((~in_window).sum()),
            "note": "not scored: spontaneous blinks are real blinks with no reference",
        },
        "segments": seg,
        "precision": "not measured (no reference for spontaneous blinks; no footage is kept)",
    }  # fmt: skip
    result["acceptance"] = acceptance(result, neutral)
    return result


def acceptance(result: dict, neutral_ratios: list[float | None]) -> dict:
    """Each criterion: pass, fail, or not_assessable (missing data). Thresholds: ACCEPTANCE."""
    a = ACCEPTANCE

    def verdict(value, ok):
        return "not_assessable" if value is None else ("pass" if ok(value) else "fail")

    ratios = [r for r in neutral_ratios if r is not None]
    lc, hold = result["long_closures"], result["hold_open"]
    all_closures = lc["scored"] == 3  # judged only when all 3 closures were recorded
    values = {
        "face_detected_ratio_neutral": min(ratios) if len(ratios) == 2 else None,
        "cued_blink_recall": result["cued_blinks"]["recall"],
        "long_closures_detected": lc["detected"] if all_closures else None,
        "long_closures_reported_as_blink": lc["reported_as_blink"] if all_closures else None,
        "blinks_in_hold_open": hold["blinks_detected"] if hold["seconds_scored"] else None,
    }
    tests = {
        "face_detected_ratio_neutral": lambda v: v >= a["face_detected_ratio_neutral_min"],
        "cued_blink_recall": lambda v: v >= a["cued_blink_recall_min"],
        "long_closures_detected": lambda v: v >= a["long_closures_detected_min"],
        "long_closures_reported_as_blink": lambda v: v <= a["long_closures_reported_as_blink_max"],
        "blinks_in_hold_open": lambda v: v <= a["blinks_in_hold_open_max"],
    }
    checks = {k: (v, verdict(v, tests[k])) for k, v in values.items()}
    out = {k: {"value": v, "verdict": s} for k, (v, s) in checks.items()}
    verdicts = [c["verdict"] for c in out.values()]
    out["overall"] = ("fail" if "fail" in verdicts else
                      "not_assessable" if "not_assessable" in verdicts else "pass")  # fmt: skip
    out["thresholds"] = dict(a)
    return out


def score_files(cues_path: Path, session_dir: Path, offset_s: float | None = None) -> dict:
    log = json.loads(Path(cues_path).read_text())
    quality = json.loads((Path(session_dir) / "quality.json").read_text())
    frames = pd.read_csv(Path(session_dir) / "frames.csv")
    features = pd.read_csv(Path(session_dir) / "features.csv")
    origin = (quality.get("clock") or {}).get("origin_monotonic_s")
    if offset_s is not None:
        origin, source = float(offset_s), "explicit --offset-s"
    elif origin is not None:
        source = "quality.json clock.origin_monotonic_s"
    else:
        raise ValueError("the session has no live-camera clock origin; give --offset-s explicitly")
    result = score_session(log, frames, features, float(origin))
    return {
        "schema": SCORE_SCHEMA,
        "cue_log": {"path": str(cues_path), "completed": log.get("completed"),
                    "script": log.get("script"), "script_sha256": log.get("script_sha256")},
        "session": {"dir": str(session_dir), "gaze_model_used": quality.get("gaze_model_used",
                                                                            True),
                    "face_detected_ratio_overall": quality.get("face_detected_ratio")},
        "alignment": {"origin_monotonic_s": origin, "source": source},
        **result,
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("schedule", help="print the fixed script (no timing)")
    cue = sub.add_parser("cue", help="show the prompts live and log their times (no camera)")
    cue.add_argument("--output", type=Path, required=True)
    cue.add_argument("--no-bell", action="store_true")
    sc = sub.add_parser("score", help="score a session against a cue log")
    sc.add_argument("--cues", type=Path, required=True)
    sc.add_argument("--session", type=Path, required=True, help="webcam_gaze output directory")
    sc.add_argument("--offset-s", type=float, help="cue clock time of frame time 0")
    sc.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    if args.command == "schedule":
        events = build_schedule()
        print(
            json.dumps(
                {
                    "script": SCRIPT_VERSION,
                    "sha256": schedule_sha256(events),
                    "duration_s": events[-1]["planned_s"],
                    "events": events,
                },
                indent=1,
            )
        )
        return 0
    if args.command == "cue":
        if args.output.exists():
            print(f"error: {args.output} exists", file=sys.stderr)
            return 2
        log = run_cues(build_schedule(), bell=not args.no_bell)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(log, indent=1) + "\n")
        return 0 if log["completed"] else 1
    try:
        result = score_files(args.cues, args.session, args.offset_s)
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
