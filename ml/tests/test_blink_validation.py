"""Cued-blink logger and scorer: synthetic EAR sequences and fake clocks only.

No camera, footage, MediaPipe model or gaze model is used. Blink detection is the real
`blink.blink_features` running on synthetic EAR series with known closures.
"""

import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mba_ml.features.eye import blink_validation as bv
from mba_ml.features.eye.blink import BlinkConfig, blink_features

FPS = 30
ORIGIN = 5000.0  # monotonic time of frame time 0
PROTOCOL = Path(__file__).resolve().parents[2] / "documentation" / "WEBCAM_TEST_SESSION_PROTOCOL.md"
OPEN, CLOSED = 0.30, 0.05


def cue_log(events=None, latency=0.02, origin=ORIGIN, start_at=0.0):
    """A cue log as `run_cues` writes it: the session starts `start_at` s after frame time 0."""
    events = events or bv.build_schedule()
    return {
        "schema": bv.CUE_SCHEMA, "script": bv.SCRIPT_VERSION,
        "script_sha256": bv.schedule_sha256(events), "clock": "time.monotonic",
        "started_monotonic_s": origin + start_at, "completed": True,
        "events": [e | {"monotonic_s": origin + start_at + e["planned_s"] + latency}
                   for e in events],
    }  # fmt: skip


def synthetic_session(
    respond=True,
    blink_delay=0.35,
    blink_len=0.2,
    closure_len=None,
    hold_blinks=0,
    spontaneous=(5.0, 12.0, 20.0),
    no_face=(),
    start_at=0.0,
    skip_cues=(),
    extra_blink_after_cue=None,
):
    """Frames and features for one scripted session with known closures (EAR at 30 fps)."""
    events = bv.build_schedule()
    end = start_at + events[-1]["planned_s"] + 2.0
    t = np.arange(round(end * FPS)) / FPS
    ear = np.full(len(t), OPEN)

    def close(a, length):
        ear[(t >= a) & (t < a + length)] = CLOSED

    cues = [e | {"t": start_at + e["planned_s"]} for e in events]
    blink_cues = [c for c in cues if c["kind"] == "blink_cue"]
    for i, c in enumerate(blink_cues):
        if respond and i not in skip_cues:
            close(c["t"] + blink_delay, blink_len)
        if extra_blink_after_cue is not None and i == extra_blink_after_cue:
            close(c["t"] + 1.2, blink_len)
    starts = [c for c in cues if c["kind"] == "close_start"]
    ends = [c for c in cues if c["kind"] == "close_end"]
    for s, e in zip(starts, ends, strict=True):
        close(s["t"] + 0.4, closure_len or (e["t"] - s["t"]))
    holds = [c for c in cues if c["kind"] == "hold_open_start"]
    for h in holds[:hold_blinks]:
        close(h["t"] + 2.0, blink_len)
    for s in spontaneous:
        close(start_at + s, blink_len)
    face = np.ones(len(t), bool)
    for a, b in no_face:
        face[(t >= start_at + a) & (t < start_at + b)] = False
    ear[~face] = np.nan
    status = np.where(~face, "no_face", np.where(ear < 0.2, "eyes_closed", "landmarks_ok"))
    frames = pd.DataFrame({"timestamp_s": t, "status": status, "face_detected": face})
    feats = blink_features(ear, BlinkConfig(FPS))
    feats.insert(0, "time_s", t)
    return frames, feats


def score(frames, feats, **kw):
    return bv.score_session(cue_log(**kw), frames, feats, ORIGIN)


# ----------------------------------------------------------------------------------------------
# Script


def test_schedule_is_fixed_and_well_formed():
    a, b = bv.build_schedule(), bv.build_schedule()
    assert a == b and bv.schedule_sha256(a) == bv.schedule_sha256(b)
    kinds = [e["kind"] for e in a]
    assert kinds.count("blink_cue") == 10 and kinds.count("hold_open_start") == 3
    assert kinds.count("close_start") == kinds.count("close_end") == 3
    assert kinds.count("head_turn") == 8 and kinds[-1] == "session_end"
    times = [e["planned_s"] for e in a]
    assert times == sorted(times) and 180 < times[-1] < 240
    cues = [e["planned_s"] for e in a if e["kind"] == "blink_cue"]
    gaps = np.diff(cues)
    assert gaps.min() >= 4.0 and gaps.max() <= 7.0  # windows (<= 2 s) never overlap
    closes = [e["planned_s"] for e in a if e["kind"] in ("close_start", "close_end")]
    assert np.allclose(np.diff(closes)[::2], 2.0)
    assert [e["segment"] for e in a if e["kind"] == "segment_start"] == [
        "neutral_1",
        "head_turns",
        "cued_blinks",
        "hold_open",
        "long_closures",
        "neutral_2",
    ]


# ----------------------------------------------------------------------------------------------
# Logger (fake clock; nothing is shown on a screen and no camera is involved)


class FakeClock:
    def __init__(self, t=100.0, lag=0.0):
        self.t, self.lag, self.sleeps = t, lag, []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s + self.lag


def test_logger_shows_prompts_on_time_and_logs_when():
    events = bv.build_schedule()[:6]
    clock, out = FakeClock(lag=0.01), io.StringIO()
    log = bv.run_cues(events, clock, clock.sleep, out)
    assert log["schema"] == bv.CUE_SCHEMA and log["completed"] is True
    assert log["started_monotonic_s"] == 100.0 and log["clock"] == "time.monotonic"
    assert log["script_sha256"] == bv.schedule_sha256(events)
    shown = [e["monotonic_s"] - 100.0 for e in log["events"]]
    planned = [e["planned_s"] for e in events]
    assert np.allclose(shown, planned, atol=0.011)  # never early, at most the sleep lag late
    assert all(s >= p - 1e-9 for s, p in zip(shown, planned, strict=True))
    lines = out.getvalue().splitlines()
    assert len(lines) == 6 and "Turn your head LEFT" in out.getvalue()
    assert not lines[0].startswith("\a") and lines[2].startswith("\a")  # bell on action prompts


def test_logger_stops_cleanly_and_marks_the_log_incomplete():
    clock, calls = FakeClock(), []

    def sleep(s):
        calls.append(s)
        if len(calls) == 3:
            raise KeyboardInterrupt
        clock.sleep(s)

    log = bv.run_cues(bv.build_schedule(), clock, sleep, io.StringIO(), bell=False)
    assert log["completed"] is False and 0 < len(log["events"]) < len(bv.build_schedule())


# ----------------------------------------------------------------------------------------------
# Scorer on synthetic EAR


def test_a_perfect_session_passes_every_criterion():
    frames, feats = synthetic_session()
    r = score(frames, feats)
    assert r["cued_blinks"]["detected"] == 10 and r["cued_blinks"]["recall"] == 1.0
    assert r["long_closures"] == {"cues": 3, "scored": 3, "detected": 3, "reported_as_blink": 0}
    assert r["hold_open"]["blinks_detected"] == 0
    assert r["hold_open"]["seconds_scored"] == pytest.approx(3 * 4.5, abs=0.05)
    assert r["blinks_outside_windows"]["count"] == 3  # the spontaneous ones: reported, not scored
    assert r["acceptance"]["overall"] == "pass"
    assert set(r["segments"]) == {"neutral_1", "head_turns", "cued_blinks", "hold_open",
                                  "long_closures", "neutral_2"}  # fmt: skip
    assert r["segments"]["neutral_1"]["face_detected_ratio"] == 1.0
    assert "not measured" in r["precision"]


def test_missed_cues_lower_recall_and_are_listed():
    frames, feats = synthetic_session(skip_cues=(1, 4, 7))
    r = score(frames, feats)
    assert r["cued_blinks"]["detected"] == 7 and r["cued_blinks"]["recall"] == 0.7
    cue_t = [e["planned_s"] + 0.02 for e in bv.build_schedule() if e["kind"] == "blink_cue"]
    assert r["cued_blinks"]["missed_cue_times_s"] == [round(cue_t[i], 3) for i in (1, 4, 7)]
    assert r["acceptance"]["cued_blink_recall"]["verdict"] == "fail"
    assert r["acceptance"]["overall"] == "fail"


def test_a_blink_after_the_window_does_not_count():
    frames, feats = synthetic_session(blink_delay=2.3)  # confirmed about 2.5 s after the cue
    r = score(frames, feats)
    assert r["cued_blinks"]["detected"] == 0
    assert r["blinks_outside_windows"]["count"] == 13


def test_two_blinks_in_one_window_count_once():
    frames, feats = synthetic_session(extra_blink_after_cue=3)
    r = score(frames, feats)
    assert r["cued_blinks"]["detected"] == 10  # not 11: one detection per cue
    assert r["blinks_outside_windows"]["count"] == 3  # the extra one is inside a window


def test_closures_too_short_for_long_closure_are_reported_as_blinks():
    frames, feats = synthetic_session(closure_len=0.3)  # 0.3 s: a blink, not a long closure
    r = score(frames, feats)
    assert r["long_closures"]["detected"] == 0 and r["long_closures"]["reported_as_blink"] == 3
    assert r["acceptance"]["long_closures_detected"]["verdict"] == "fail"
    assert r["acceptance"]["long_closures_reported_as_blink"]["verdict"] == "fail"


def test_one_long_closure_is_one_event():
    frames, feats = synthetic_session()
    assert feats["long_closure"].sum() > 3  # true on every frame past the maximum blink length
    assert len(bv._onsets(feats["long_closure"])) == 3


def test_blinks_in_hold_open_windows_are_counted():
    frames, feats = synthetic_session(hold_blinks=3)
    r = score(frames, feats)
    assert r["hold_open"]["blinks_detected"] == 3
    assert r["acceptance"]["blinks_in_hold_open"]["verdict"] == "fail"  # threshold 2
    frames, feats = synthetic_session(hold_blinks=2)
    assert score(frames, feats)["acceptance"]["blinks_in_hold_open"]["verdict"] == "pass"


def test_face_ratio_per_segment_uses_the_quality_report_definition():
    frames, feats = synthetic_session(no_face=[(2.0, 4.0)])  # 2 s of 30 s in neutral_1
    frames.loc[frames.index[:15], "status"] = "frame_unavailable"  # not analysed
    r = score(frames, feats, latency=0.0)  # neutral_1 is then exactly [0 s, 30 s)
    seg = r["segments"]["neutral_1"]
    analysed = int(30 * FPS) - 15
    assert seg["frames_analysed"] == analysed
    assert seg["face_detected_ratio"] == round((analysed - 2 * FPS) / analysed, 4)
    assert r["acceptance"]["face_detected_ratio_neutral"]["verdict"] == "fail"  # 0.933 < 0.95


def test_cues_outside_the_recording_are_not_scored():
    events = bv.build_schedule()
    frames, feats = synthetic_session()
    cut = 80.0  # the recording missed the start, including the first blink cues (from ~66 s)
    late = frames[frames["timestamp_s"] >= cut]
    late_feats = feats[feats["time_s"] >= cut]
    r = bv.score_session(cue_log(events), late, late_feats, ORIGIN)
    first_cues = sum(e["kind"] == "blink_cue" and e["planned_s"] + 0.12 < cut for e in events)
    assert first_cues > 0 and r["cued_blinks"]["not_covered_by_recording"] == first_cues
    assert r["cued_blinks"]["scored"] == 10 - first_cues
    assert r["acceptance"]["face_detected_ratio_neutral"]["verdict"] == "not_assessable"
    assert r["acceptance"]["overall"] == "not_assessable"


def test_alignment_follows_the_clock_origin():
    """A session that starts 7 s after capture start scores the same once aligned."""
    frames, feats = synthetic_session(start_at=7.0)
    aligned = bv.score_session(cue_log(start_at=7.0), frames, feats, ORIGIN)
    assert aligned["cued_blinks"]["recall"] == 1.0
    wrong = bv.score_session(cue_log(start_at=7.0), frames, feats, ORIGIN + 7.0)
    # misaligned by 7 s: cues no longer meet their own blinks (a few may meet other blinks)
    assert wrong["cued_blinks"]["recall"] < 1.0


def test_scoring_config_is_validated():
    with pytest.raises(ValueError):
        bv.ScoringConfig(blink_window_s=(2.0, 1.0))
    with pytest.raises(ValueError):
        bv.ScoringConfig(hold_settle_s=-1)
    with pytest.raises(ValueError, match="cue log"):
        bv.cue_times({"schema": "other", "events": []}, 0.0)


# ----------------------------------------------------------------------------------------------
# Files and command line


def write_session(tmp_path, frames, feats, origin=ORIGIN, gaze_model_used=False):
    d = tmp_path / "session"
    d.mkdir()
    frames.to_csv(d / "frames.csv", index=False)
    feats.to_csv(d / "features.csv", index=False)
    clock = {"source": "live_camera", "origin_monotonic_s": origin} if origin else {
        "source": "video_file", "origin_monotonic_s": None}  # fmt: skip
    (d / "quality.json").write_text(
        json.dumps({"clock": clock, "face_detected_ratio": 1.0, "gaze_model_used": gaze_model_used})
    )
    return d


def test_score_files_uses_the_recorded_origin_or_an_explicit_offset(tmp_path):
    frames, feats = synthetic_session()
    cues = tmp_path / "cues.json"
    cues.write_text(json.dumps(cue_log()))
    r = bv.score_files(cues, write_session(tmp_path, frames, feats))
    assert r["schema"] == bv.SCORE_SCHEMA and r["cued_blinks"]["recall"] == 1.0
    assert r["alignment"]["source"] == "quality.json clock.origin_monotonic_s"
    assert r["session"]["gaze_model_used"] is False

    video = tmp_path / "v"
    video.mkdir()
    d = write_session(video, frames, feats, origin=None)
    with pytest.raises(ValueError, match="offset"):
        bv.score_files(cues, d)
    r = bv.score_files(cues, d, offset_s=ORIGIN)
    assert r["alignment"]["source"] == "explicit --offset-s" and r["cued_blinks"]["recall"] == 1.0


def test_cli(tmp_path, capsys, monkeypatch):
    assert bv.main(["schedule"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["script"] == bv.SCRIPT_VERSION and len(out["events"]) == len(bv.build_schedule())

    existing = tmp_path / "cues.json"
    existing.write_text("{}")
    assert bv.main(["cue", "--output", str(existing)]) == 2  # never overwrites a log

    calls = {}

    def fake_run(events, bell=True):
        calls["bell"] = bell
        return cue_log(events)

    monkeypatch.setattr(bv, "run_cues", fake_run)
    new = tmp_path / "new" / "cues.json"
    assert bv.main(["cue", "--output", str(new), "--no-bell"]) == 0 and calls["bell"] is False
    frames, feats = synthetic_session()
    d = write_session(tmp_path, frames, feats)
    capsys.readouterr()
    result = tmp_path / "score.json"
    assert bv.main(["score", "--cues", str(new), "--session", str(d), "--output",
                    str(result)]) == 0  # fmt: skip
    assert json.loads(result.read_text())["acceptance"]["overall"] == "pass"
    d2 = tmp_path / "x"
    d2.mkdir()
    assert bv.main(["score", "--cues", str(new), "--session",
                    str(write_session(d2, frames, feats, origin=None))]) == 2  # fmt: skip


def test_acceptance_thresholds_match_the_protocol():
    """The thresholds in code are the ones fixed in WEBCAM_TEST_SESSION_PROTOCOL.md section 6."""
    text = PROTOCOL.read_text()
    section = text.split("## 6.")[1].split("\n## ")[0]
    for key, value in bv.ACCEPTANCE.items():
        assert re.search(rf"`{key}`[^\n]*\b{re.escape(str(value))}\b", section), key
    assert bv.SCRIPT_VERSION in text and bv.schedule_sha256(bv.build_schedule()) in text


def test_scorer_and_quality_report_share_one_closure_definition():
    from mba_ml.features.eye.blink import count_long_closures, event_onsets

    feats = blink_features(np.array([0.3] + [0.1] * 60 + [0.3] * 5 + [0.1] * 40 + [0.3]),
                           BlinkConfig(30))  # fmt: skip
    assert list(bv._onsets(feats["long_closure"])) == list(event_onsets(feats["long_closure"]))
    assert count_long_closures(feats) == len(bv._onsets(feats["long_closure"])) == 2
