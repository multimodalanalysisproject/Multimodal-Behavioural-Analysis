"""Webcam gaze-noise tooling: synthetic sessions with known noise, bias and gaps only.

No camera, footage, display window or gaze model is used. Nothing here is a webcam measurement.
"""

import json

import numpy as np
import pandas as pd
import pytest

from mba_ml.features.eye import gaze_noise as gn
from mba_ml.features.eye.mpiifacegaze_prep import vectors_to_pitch_yaw

FPS = 30
ORIGIN = 1000.0
FC = np.array([15.0, -30.0, 600.0])
GEOM = gn.ScreenGeometry(width_mm=345.0, height_mm=215.0, width_px=1920, height_px=1080,
                         camera_offset_mm=8.0)  # fmt: skip


def target_log(latency=0.01, completed=True, events=None):
    events = events if events is not None else gn.build_targets()
    return {
        "schema": gn.TARGET_SCHEMA,
        "script": gn.SCRIPT_VERSION,
        "script_sha256": gn.targets_sha256(events),
        "completed": completed,
        "events": [e | {"monotonic_s": ORIGIN + e["planned_s"] + latency} for e in events],
    }


def synthetic_session(sd=(0.8, 1.0), phi=(0.6, 0.6), bias=(0.0, 0.0), missing=0.0,
                      mean_gap=4.0, motion_in=(), lost_in=(), seed=0, geom=GEOM):  # fmt: skip
    """Frames at 30 fps: gaze toward each target from FC, plus AR(1) noise, a constant bias and
    two-state gaps. motion_in: fixation indices where the head drifts 80 mm; lost_in: fixation
    indices where the face is lost for most of the window."""
    rng = np.random.default_rng(seed)
    targets = gn.build_targets()
    end = targets[-1]["planned_s"] + targets[-1]["dwell_s"] + 1.0
    t = np.arange(round(end * FPS)) / FPS
    fc = np.tile(FC, (len(t), 1))
    truth = np.zeros((len(t), 2))
    which = np.full(len(t), -1)
    for e in targets:
        m = t >= e["planned_s"] + 0.01
        which[m] = e["index"]
    for e in targets:
        m = which == e["index"]
        if e["index"] in motion_in:
            fc[m, 0] += np.linspace(0, 80, m.sum())  # about 29 mm from the median after settling
        truth[m] = vectors_to_pitch_yaw(geom.target_mm(e["u_frac"], e["v_frac"])[None] - fc[m])
    noise = np.column_stack([gn.simulate_ar1(len(t), sd[k], phi[k], rng) for k in (0, 1)])
    gaze = truth + noise + np.asarray(bias)
    status = np.full(len(t), "ok", dtype=object)
    status[gn.simulate_gaps(len(t), missing, mean_gap, rng)] = "no_face"
    for i in lost_in:
        status[(which == i) & (rng.random(len(t)) < 0.8)] = "no_face"
    gaze[status != "ok"] = np.nan
    fc[status != "ok"] = np.nan
    return pd.DataFrame({
        "timestamp_s": t, "status": status, "pitch_cam_deg": gaze[:, 0], "yaw_cam_deg": gaze[:, 1],
        "face_center_x_mm": fc[:, 0], "face_center_y_mm": fc[:, 1], "face_center_z_mm": fc[:, 2],
    })  # fmt: skip


def measure(frames, geometry=GEOM, **kw):
    return gn.measure_session(frames, target_log(**kw), ORIGIN, FPS, geometry)


# ----------------------------------------------------------------------------------------------
# Script and presenter


def test_target_script_is_fixed():
    a, b = gn.build_targets(), gn.build_targets()
    assert a == b and len(a) == 18 and gn.targets_sha256(a) == gn.targets_sha256(b)
    assert sorted(e["position"] for e in a) == sorted(list(range(9)) * 2)
    assert [e["planned_s"] for e in a] == [5.0 + 3.0 * i for i in range(18)]
    assert {(e["u_frac"], e["v_frac"]) for e in a} == {(u, v) for u in (0.1, 0.5, 0.9)
                                                       for v in (0.1, 0.5, 0.9)}  # fmt: skip


def test_presenter_shows_targets_on_time_without_a_camera():
    clock, shown = [50.0], []

    def show(u, v):
        shown.append((clock[0], u, v))
        clock[0] += 1 / 60  # one display refresh per call
        return True

    targets = gn.build_targets()[:4]
    log = gn.run_targets(targets, show, lambda: clock[0], screen_px=(1920, 1080))
    assert log["completed"] and log["screen_px"] == [1920, 1080]
    onsets = [e["monotonic_s"] - 50.0 for e in log["events"]]
    assert np.allclose(onsets, [e["planned_s"] for e in targets], atol=2 / 60)
    assert shown[0][1] is None  # blank screen before the first target


def test_presenter_abort_leaves_an_incomplete_log():
    clock, calls = [0.0], [0]

    def show(u, v):
        calls[0] += 1
        clock[0] += 0.1
        return calls[0] < 70  # Esc after 7 s

    log = gn.run_targets(gn.build_targets(), show, lambda: clock[0])
    assert log["completed"] is False and 0 < len(log["events"]) < 18


# ----------------------------------------------------------------------------------------------
# Noise model


def test_ar1_noise_has_the_requested_sd_and_autocorrelation():
    x = gn.simulate_ar1(200_000, 0.9, 0.7, np.random.default_rng(1))
    assert x.std() == pytest.approx(0.9, rel=0.02)
    assert np.corrcoef(x[:-1], x[1:])[0, 1] == pytest.approx(0.7, abs=0.01)
    with pytest.raises(ValueError):
        gn.simulate_ar1(10, 1.0, 1.0, np.random.default_rng(0))


def test_gaps_have_the_requested_ratio_and_mean_length():
    m = gn.simulate_gaps(400_000, 0.1, 5.0, np.random.default_rng(2))
    assert m.mean() == pytest.approx(0.1, abs=0.005)
    edges = np.diff(np.concatenate([[0], m.astype(int), [0]]))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    assert lengths.mean() == pytest.approx(5.0, rel=0.05)
    assert not gn.simulate_gaps(100, 0.0, 3.0, np.random.default_rng(0)).any()


# ----------------------------------------------------------------------------------------------
# Measurement on synthetic sessions


def test_geometry_and_sign_conventions_give_zero_error_without_noise():
    frames = synthetic_session(sd=(0.0, 0.0))
    r = measure(frames)
    assert r["accuracy"]["accuracy_deg"] == pytest.approx(0.0, abs=1e-6)
    assert r["precision"]["std_deg"] == pytest.approx(0.0, abs=1e-6)
    assert r["fixations"]["valid"] == 18 and r["usable"] is True


def test_known_noise_and_bias_are_recovered():
    frames = synthetic_session(sd=(0.8, 1.0), phi=(0.6, 0.6), bias=(2.0, -1.0))
    r = measure(frames)
    p = r["precision"]
    assert p["std_pitch_deg"] == pytest.approx(0.8, rel=0.15)
    assert p["std_yaw_deg"] == pytest.approx(1.0, rel=0.15)
    expected_s2s = 0.8 * np.sqrt(2 * (1 - 0.6))  # RMS-S2S of AR(1) noise
    assert p["rms_s2s_pitch_deg"] == pytest.approx(expected_s2s, rel=0.15)
    assert p["lag1_pitch"] == pytest.approx(0.6, abs=0.12)
    assert r["accuracy"]["offset_pitch_deg"] == pytest.approx(2.0, abs=0.3)
    assert r["accuracy"]["offset_yaw_deg"] == pytest.approx(-1.0, abs=0.3)
    params = r["augmentation_parameters"]
    assert params["sd_deg"]["pitch"] == p["std_pitch_deg"] and params["effective_fps"] > 29


def test_data_loss_is_measured_on_the_grid():
    frames = synthetic_session(missing=0.1, mean_gap=4.0, seed=3)
    r = measure(frames)
    assert r["data_loss"]["missing_ratio"] == pytest.approx(0.1, abs=0.03)
    assert r["data_loss"]["gap_s"]["mean"] == pytest.approx(4 / FPS, rel=0.3)
    assert r["augmentation_parameters"]["missing_ratio"] == r["data_loss"]["missing_ratio"]


def test_head_motion_and_face_loss_reject_fixations():
    frames = synthetic_session(motion_in=(2, 5), lost_in=(7,))
    r = measure(frames)
    assert r["fixations"]["rejected"]["head_moved"] == 2
    assert r["fixations"]["rejected"]["too_few_valid_frames"] == 1
    assert r["fixations"]["valid"] == 15 and r["usable"] is True
    rejected = {f["index"] for f in r["fixations"]["per_fixation"] if f["rejected"]}
    assert rejected == {2, 5, 7}


def test_too_few_valid_fixations_make_the_session_unusable():
    frames = synthetic_session(lost_in=tuple(range(7)))
    r = measure(frames)
    assert r["fixations"]["valid"] == 11 and r["usable"] is False
    assert r["augmentation_parameters"] is None


def test_settle_period_excludes_the_saccade():
    frames = synthetic_session(sd=(0.0, 0.0))
    r = measure(frames)
    w = r["fixations"]["per_fixation"][3]["window_s"]
    onset = gn.build_targets()[3]["planned_s"] + 0.01
    assert w[0] == pytest.approx(onset + 0.8, abs=1e-6)


def test_precision_without_geometry_has_no_accuracy():
    r = measure(synthetic_session(), geometry=None)
    assert r["accuracy"] is None and r["precision"]["std_deg"] is not None


def test_settings_are_validated():
    with pytest.raises(ValueError):
        gn.MeasureConfig(min_valid_fraction=0)
    with pytest.raises(ValueError):
        gn.ScreenGeometry(0, 1, 1, 1, 0)
    with pytest.raises(ValueError, match="target log"):
        gn.measure_session(synthetic_session(), {"schema": "x", "events": []}, ORIGIN, FPS)


# ----------------------------------------------------------------------------------------------
# Phase 6 degradation


def test_degrade_gaze_resamples_adds_noise_and_gaps():
    rng = np.random.default_rng(5)
    clean = np.zeros((60 * 600, 2))  # 10 min of 60 Hz gaze at 0 deg
    params = {"sd_deg": {"pitch": 1.2, "yaw": 0.9}, "ar1_phi": {"pitch": 0.5, "yaw": 0.5},
              "effective_fps": 30.0, "missing_ratio": 0.08, "mean_gap_s": 0.2}  # fmt: skip
    out, fps = gn.degrade_gaze(clean, 60.0, params, rng)
    assert fps == 30.0 and len(out) == 18000
    assert np.isnan(out[:, 0]).mean() == pytest.approx(0.08, abs=0.02)
    assert np.nanstd(out[:, 0]) == pytest.approx(1.2, rel=0.05)
    assert np.nanstd(out[:, 1]) == pytest.approx(0.9, rel=0.05)
    ramp = np.column_stack([np.arange(600.0), np.zeros(600)])
    zero = params | {"sd_deg": {"pitch": 0.0, "yaw": 0.0}, "missing_ratio": 0.0}
    down, _ = gn.degrade_gaze(ramp, 60.0, zero, rng)
    assert np.array_equal(down[:, 0], np.arange(0.0, 600.0, 2.0))  # causal: earlier samples
    with pytest.raises(ValueError):
        gn.degrade_gaze(clean, 60.0, params | {"effective_fps": 90.0}, rng)


# ----------------------------------------------------------------------------------------------
# Files and command line


def write_session(tmp_path, frames, estimator="registry:gaze_estimator/v1", gaze_model_used=True,
                  origin=ORIGIN):  # fmt: skip
    d = tmp_path / "session"
    d.mkdir()
    frames.to_csv(d / "frames.csv", index=False)
    q = {
        "estimator": estimator,
        "grid": {"fps": FPS},
        "face_detected_ratio": 0.99,
        "clock": {"source": "live_camera", "origin_monotonic_s": origin},
        "camera": {},
    }
    if not gaze_model_used:
        q["gaze_model_used"] = False
    (d / "quality.json").write_text(json.dumps(q))
    return d


def test_measure_files_labels_and_refusals(tmp_path):
    targets = tmp_path / "targets.json"
    targets.write_text(json.dumps(target_log()))
    frames = synthetic_session()
    r = gn.measure_files(targets, write_session(tmp_path, frames), GEOM)
    assert r["schema"] == gn.NOISE_SCHEMA and r["valid_for_phase6"] is True
    assert r["source"] == "live webcam session"  # label logic only: these frames are synthetic

    for sub, kw, match in (("a", {"gaze_model_used": False}, "no-gaze"),
                           ("b", {"estimator": "stub"}, "not a registered")):  # fmt: skip
        (tmp_path / sub).mkdir()
        with pytest.raises(ValueError, match=match):
            gn.measure_files(targets, write_session(tmp_path / sub, frames, **kw))
    (tmp_path / "c").mkdir()
    dev = gn.measure_files(targets, write_session(tmp_path / "c", frames, estimator="stub"),
                           allow_unregistered=True)  # fmt: skip
    assert dev["valid_for_phase6"] is False and "development only" in dev["source"]
    (tmp_path / "d").mkdir()
    with pytest.raises(ValueError, match="offset"):
        gn.measure_files(targets, write_session(tmp_path / "d", frames, origin=None))


def test_cli(tmp_path, capsys):
    assert gn.main(["schedule"]) == 0
    assert len(json.loads(capsys.readouterr().out)["targets"]) == 18
    targets = tmp_path / "targets.json"
    targets.write_text(json.dumps(target_log()))
    d = write_session(tmp_path, synthetic_session())
    assert gn.main(["measure", "--targets", str(targets), "--session", str(d),
                    "--screen-mm", "345", "215"]) == 2  # incomplete geometry  # fmt: skip
    out = tmp_path / "noise.json"
    assert gn.main(["measure", "--targets", str(targets), "--session", str(d), "--screen-mm",
                    "345", "215", "--screen-px", "1920", "1080", "--camera-offset-mm", "8",
                    "--output", str(out)]) == 0  # fmt: skip
    assert json.loads(out.read_text())["accuracy"]["accuracy_deg"] is not None
