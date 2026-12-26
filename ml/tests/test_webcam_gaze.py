"""Webcam pipeline and gaze-CNN interface: mocked landmarker, random or stub model weights only.

No MediaPipe model, camera, footage or trained model is used. The real registry is only read.
"""

import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from mba_ml.features.eye import blink_validation as bv
from mba_ml.features.eye import face_landmarks as fl
from mba_ml.features.eye.blink import BlinkConfig
from mba_ml.features.eye.mpiifacegaze_prep import (
    CANDIDATE_PARAMS,
    normalization_rotation,
    normalize_gaze,
    pitch_yaw_to_vectors,
    vectors_to_pitch_yaw,
)
from mba_ml.inference import webcam_gaze as wg
from mba_ml.inference.gaze_estimator import GazeEstimator, recorded_params
from mba_ml.inference.registry import REGISTRY_DIR, ModelRegistry, RegistryError
from mba_ml.models.gaze_net import build_gaze_model
from mba_ml.training.gaze_data import GazeCropDataset

_spec = importlib.util.spec_from_file_location(
    "webcam_feature_helpers", Path(__file__).with_name("test_webcam_features.py")
)
_h = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_h)
CAMERA, POSE, face_landmarks, true_face_center = (
    _h.CAMERA,
    _h.POSE,
    _h.face_landmarks,
    _h.true_face_center,
)
W, H = CAMERA.image_size
FRAME = np.random.default_rng(0).integers(0, 256, (H, W, 3), dtype=np.uint8)


def random_estimator(seed=0):
    torch.manual_seed(seed)
    return GazeEstimator(build_gaze_model(pretrained=False), CANDIDATE_PARAMS, source="random")


class StubEstimator:
    """Returns a preset normalised gaze; records the crops it was given."""

    params = CANDIDATE_PARAMS
    source = "stub"

    def __init__(self):
        self.next = np.zeros(2)
        self.crops = []

    def predict(self, crop):
        self.crops.append(crop)
        return np.asarray(self.next, float)[None]


class ScriptedDetector:
    """Landmarks by timestamp (ms): a callable, None (no face) or an exception to raise."""

    def __init__(self, script=None, default=None):
        self.script = script or {}
        self.default = face_landmarks() if default is None else default
        self.timestamps = []

    def detect(self, frame_rgb, timestamp_ms):
        assert frame_rgb.shape == (H, W, 3)
        self.timestamps.append(timestamp_ms)
        item = self.script.get(timestamp_ms, self.default)
        if isinstance(item, Exception):
            raise item
        return item


def pipeline(detector=None, estimator=None, **cfg):
    return wg.WebcamGazePipeline(
        detector or ScriptedDetector(), estimator or StubEstimator(), CAMERA, wg.WebcamConfig(**cfg)
    )


# ----------------------------------------------------------------------------------------------
# Gaze CNN interface


def _npy(a):
    buf = io.BytesIO()
    np.save(buf, a)
    return buf.getvalue()


def test_preprocessing_is_identical_to_the_training_loader(tmp_path):
    crops = np.random.default_rng(1).integers(0, 256, (3, 224, 224, 3), dtype=np.uint8)
    arrays = {
        "crops": crops,
        "gaze_pitch_yaw_deg": np.zeros((3, 2), np.float32),
        "head_rvec_norm": np.zeros((3, 3), np.float32),
        "coverage": np.ones(3, np.float32),
        "image_path": np.array([f"day01/{i:04d}.jpg" for i in range(3)]),
        "integrity_flags": np.array([""] * 3),
    }
    with zipfile.ZipFile(tmp_path / "p00.npz", "w", zipfile.ZIP_STORED) as z:
        for k, a in arrays.items():
            z.writestr(f"{k}.npy", _npy(a))
    ds = GazeCropDataset(tmp_path, ["p00"], set())
    est = random_estimator()
    x = est.preprocess(crops)
    for i in range(3):
        assert torch.equal(x[i], ds[i][0])


def test_random_weights_predict_two_finite_angles():
    est = random_estimator()
    out = est.predict(FRAME[:224, :224])
    assert out.shape == (1, 2) and np.isfinite(out).all()
    assert est.predict(np.stack([FRAME[:224, :224]] * 4)).shape == (4, 2)
    with pytest.raises(ValueError, match="uint8 crops"):
        est.predict(FRAME[:100, :100])
    with pytest.raises(ValueError, match="uint8 crops"):
        est.predict(FRAME[:224, :224].astype(np.float32))


def test_default_params_are_v1_from_the_decisions_file():
    assert recorded_params() == CANDIDATE_PARAMS


def registry_digest(root):
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(root).rglob("*"))
        if p.is_file()
    }


SKELETON_DIR = Path(__file__).with_name("fixtures") / "registry_skeleton"


def test_registry_refuses_without_activation_and_refuses_an_unevaluated_skeleton(
    registry_in_state,
):
    before = registry_digest(REGISTRY_DIR)
    with pytest.raises(RegistryError, match="no active"):
        GazeEstimator.from_registry(registry_in_state("empty"))  # v1 registered, nothing active
    with pytest.raises(RegistryError, match="not loadable"):
        GazeEstimator.from_registry(ModelRegistry(SKELETON_DIR), version="v1")
    assert registry_digest(REGISTRY_DIR) == before


def test_registry_without_a_version_loads_the_activated_version(registry_in_state):
    before = registry_digest(REGISTRY_DIR)
    reg = registry_in_state("activated")
    est = GazeEstimator.from_registry(reg)
    assert est.source == "registry:gaze_estimator/v1"
    assert (est.params.focal_px, est.params.distance_mm, est.params.size_px) == (960.0, 600.0, 224)
    assert registry_digest(REGISTRY_DIR) == before


_REAL_FROM_REGISTRY = GazeEstimator.from_registry  # captured at import, before any monkeypatch


def _loader_for(reg):
    """The real `GazeEstimator.from_registry`, bound to an isolated registry, as the CLI calls
    it (`from_registry(version=...)`)."""

    def load(registry=None, version=None, device="cpu"):
        return _REAL_FROM_REGISTRY(registry or reg, version=version, device=device)

    return load


def test_registry_interface_with_a_temporary_evaluated_entry(tmp_path):
    """Interface test only: a temporary registry with random weights marked evaluated."""
    d = tmp_path / "gaze_estimator" / "v9"
    d.mkdir(parents=True)
    torch.manual_seed(3)
    model = build_gaze_model(pretrained=False)
    torch.save({"state_dict": model.state_dict()}, d / "model.pt")
    (d / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "arch": "resnet18",
                "normalisation": {"focal_px": 960, "distance_mm": 600, "size_px": 224},
            }
        )
    )
    (d / "metrics.json").write_text(
        json.dumps(
            {"name": "gaze_estimator", "version": "v9", "status": "evaluated", "metrics": {"x": 1}}
        )
    )
    est = GazeEstimator.from_registry(ModelRegistry(tmp_path), "v9")
    assert est.source == "registry:gaze_estimator/v9" and est.params == CANDIDATE_PARAMS
    crop = FRAME[:224, :224]
    with torch.no_grad():
        expected = model.eval()(est.preprocess(crop)).numpy()
    assert np.allclose(est.predict(crop), expected, atol=1e-5)


# ----------------------------------------------------------------------------------------------
# Per-frame statuses


def test_status_of_every_failure_mode_and_the_run_continues():
    bad = face_landmarks()
    bad[263] = np.nan
    mirrored = face_landmarks()
    mirrored[:, 0] = W - mirrored[:, 0]
    script = {
        100: None,
        133: RuntimeError("mediapipe hiccup"),
        167: bad,
        200: mirrored,
        233: face_landmarks(openness=0.05),
        267: face_landmarks(tvec=(0, -40, 170)),  # too close (< 200 mm), still in the image
        300: face_landmarks()[:400],
    }
    p = pipeline(ScriptedDetector(script))
    frames = [
        (0.0, FRAME),
        (0.033, None),
        (0.033, FRAME),
        (0.033, FRAME),  # repeated timestamp
        (0.05, FRAME[:240]),
        (0.1, FRAME),
        (0.133, FRAME),
        (0.167, FRAME),
        (0.2, FRAME),
        (0.233, FRAME),
        (0.267, FRAME),
        (0.3, FRAME),
        (0.333, FRAME),
    ]
    table = p.run(frames)
    assert list(table["status"]) == [
        "ok",
        "frame_unavailable",
        "ok",
        "timestamp_not_increasing",
        "frame_size_mismatch",
        "no_face",
        "detector_error",
        "invalid_landmarks",
        "invalid_landmarks",
        "eyes_closed",
        "implausible_distance",
        "invalid_landmarks",
        "ok",
    ]
    assert set(table["status"]) <= set(wg.STATUSES)
    assert table.loc[8, "flags"] == "mirrored_input" and table.loc[7, "flags"] == "non_finite"
    assert table.loc[11, "flags"] == "landmark_shape"
    assert len(p.detector_errors) == 1 and "mediapipe hiccup" in p.detector_errors[0]
    gaze = table[["pitch_cam_deg", "yaw_cam_deg"]].notna().all(axis=1)
    assert list(gaze) == list(table["status"] == "ok")  # gaze only where status is ok
    assert table.loc[9, "ear"] < 0.2  # eyes closed is measured, gaze not estimated
    assert not table.loc[[1, 3, 4, 5, 6], "face_detected"].any()
    assert table.loc[[0, 7, 9, 10], "face_detected"].all()


def test_detector_gets_strictly_increasing_millisecond_timestamps():
    det = ScriptedDetector()
    pipeline(det).run([(0.0, FRAME), (0.0334, FRAME), (0.0334, FRAME), (0.0667, FRAME)])
    assert det.timestamps == [0, 33, 67]


def test_high_reprojection_error_is_rejected():
    lm = face_landmarks()
    lm[61, 1] += 25  # one mouth corner far off: no rigid pose fits
    table = pipeline(ScriptedDetector(default=lm)).run([(0.0, FRAME)])
    assert table.loc[0, "status"] == "pose_failed" and "high_reprojection" in table.loc[0, "flags"]


def test_denormalised_gaze_matches_the_truth_with_a_perfect_cnn():
    """Noise-free landmarks + a CNN that returns the true normalised gaze -> true camera gaze."""
    stub = StubEstimator()
    rng = np.random.default_rng(4)
    for _ in range(10):
        rvec = rng.normal(0, 0.12, 3)
        tvec = np.array([rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(450, 700)])
        g_cam = pitch_yaw_to_vectors(np.array([[rng.uniform(-30, 0), rng.uniform(-25, 25)]]))
        fc = true_face_center(rvec, tvec)
        r_norm = normalization_rotation(rvec[None], fc[None])
        stub.next = vectors_to_pitch_yaw(normalize_gaze(g_cam, r_norm))[0]
        p = pipeline(ScriptedDetector(default=face_landmarks(rvec, tvec)), stub)
        row = p.process_frame(FRAME, 0.0)
        assert row["status"] == "ok"
        got = pitch_yaw_to_vectors(np.array([[row["pitch_cam_deg"], row["yaw_cam_deg"]]]))[0]
        assert np.degrees(np.arccos(np.clip(got @ g_cam[0], -1, 1))) < 0.05
    crop = stub.crops[-1]
    assert crop.shape == (224, 224, 3) and crop.dtype == np.uint8


def test_random_weight_model_runs_end_to_end():
    table = pipeline(estimator=random_estimator()).run([(i / 30, FRAME) for i in range(3)])
    assert (table["status"] == "ok").all()
    assert np.isfinite(table[["pitch_norm_deg", "yaw_norm_deg", "crop_coverage"]]).all().all()


def test_interrupted_run_returns_what_was_processed():
    def frames():
        yield 0.0, FRAME
        yield 0.033, FRAME
        raise KeyboardInterrupt

    p = pipeline()
    table = p.run(frames())
    assert len(table) == 2 and p.interrupted is True


# ----------------------------------------------------------------------------------------------
# Grid, features, quality


def test_grid_places_frames_by_timestamp_and_keeps_gaps():
    table = pd.DataFrame(
        {
            "timestamp_s": [10.0, 10.034, 10.066, 10.134, 10.140, 10.2],
            "status": ["ok", "ok", "no_face", "ok", "ok", "ok"],
            "face_detected": [True, True, False, True, True, True],
            "ear": [0.3] * 6,
            "pitch_cam_deg": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0],
            "yaw_cam_deg": [0.0] * 6,
            "pitch_norm_deg": [0.0] * 6,
            "yaw_norm_deg": [0.0] * 6,
        }
    )
    grid = wg.to_grid(table, fps=30)
    assert list(grid["slot"]) == [0, 1, 2, 3, 4, 5, 6]
    assert list(grid["frames_in_slot"]) == [1, 1, 1, 0, 2, 0, 1]
    assert list(grid["status"]) == ["ok", "ok", "no_face", "missing_frame", "ok", "missing_frame",
                                    "ok"]  # fmt: skip
    assert grid.loc[4, "pitch_cam_deg"] == 4.0  # first frame of a shared slot is kept
    assert np.isnan(grid.loc[3, "pitch_cam_deg"])
    # causal: the grid of a prefix is a prefix of the grid. frames_in_slot is a diagnostic that a
    # later frame in the same slot can still raise; no feature uses it.
    part = wg.to_grid(table.iloc[:4], 30).drop(columns="frames_in_slot")
    assert part.equals(grid.iloc[: len(part)].drop(columns="frames_in_slot"))
    # a frame without an image is a missing sample, not a slot holder
    dropped = table.assign(status=["ok", "frame_unavailable", *table["status"][2:]])
    assert wg.to_grid(dropped, 30).loc[1, "status"] == "missing_frame"


def scripted_session(n=150, fps=30):
    """5 s: a blink (frames 40-43), a dropped frame (70), no face (100-104), a gaze shift at 60."""
    stub = StubEstimator()
    script = {round(i / fps * 1000): face_landmarks(openness=0.05) for i in range(40, 44)}
    script |= {round(i / fps * 1000): None for i in range(100, 105)}
    p = pipeline(ScriptedDetector(script), stub, fps=fps)
    rows = []
    for i in range(n):
        stub.next = np.array([-10.0, 0.0 if i < 60 else 15.0])
        rows.append(p.process_frame(None if i == 70 else FRAME, i / fps))
    return p, pd.DataFrame(rows, columns=list(wg.COLUMNS))


def test_features_and_quality_report():
    p, table = scripted_session()
    grid = wg.to_grid(table, 30)
    feats = wg.gaze_features(grid, p.config)
    assert len(feats) == len(grid) == 150
    for col in ("gaze_valid", "gaze_speed", "gaze_pitch", "gaze_yaw", "gaze_in_fixation",
                "gaze_shift_onset", "gaze_dispersion_1s", "blink", "blink_count_60s"):  # fmt: skip
        assert col in feats.columns
    assert feats["blink"].sum() == 1 and feats.loc[44, "blink"]  # confirmed at reopening
    assert not feats.loc[40:43, "gaze_valid"].any()  # no gaze while the eyes are closed
    assert feats.loc[60, "gaze_shift_onset"]
    assert feats.loc[30, "gaze_in_fixation"]

    report = wg.quality_report(table, grid, feats, p)
    assert report["frames_received"] == 150 and report["frames_delivered"] == 149
    assert report["status_counts"]["no_face"] == 5 and report["status_counts"]["eyes_closed"] == 4
    assert report["face_detected_ratio"] == round(144 / 149, 4)
    assert report["gaze_valid_ratio"] == round(140 / 149, 4)
    assert report["gaps"]["count"] == 1 and report["gaps"]["longest_s"] == pytest.approx(
        2 / 30, abs=1e-3
    )
    assert report["grid"]["missing_slots"] == 1
    assert report["blinks"] == 1 and report["interrupted"] is False
    assert report["camera"]["source"] == "assumed_fov" and report["estimator"] == "stub"
    assert report["normalisation"] == {"focal_px": 960.0, "distance_mm": 600.0, "size_px": 224}


def test_features_are_causal():
    p, table = scripted_session()
    full = wg.gaze_features(wg.to_grid(table, 30), p.config)
    for k in (45, 90, 120):
        part = wg.gaze_features(wg.to_grid(table.iloc[:k], 30), p.config)
        pd.testing.assert_frame_equal(part, full.iloc[: len(part)].reset_index(drop=True))


# ----------------------------------------------------------------------------------------------
# Command line


def test_cli_refuses_without_an_evaluated_model(tmp_path, monkeypatch, registry_in_state):
    monkeypatch.setattr(wg.GazeEstimator, "from_registry", _loader_for(registry_in_state("empty")))
    out = tmp_path / "out"
    code = wg.main(
        ["--video", str(tmp_path / "none.mp4"), "--landmarker", str(tmp_path / "x.task"),
         "--output-dir", str(out)]
    )  # fmt: skip
    assert code == 3 and not out.exists()


def test_capture_reports_an_unopenable_source(tmp_path):
    with pytest.raises(OSError, match="cannot open"):
        next(wg.iter_capture(str(tmp_path / "missing.mp4")))


def test_mapping_matches_the_face_model_order():
    """The synthetic face uses the documented mapping; a frontal face keeps image order."""
    pts = fl.six_points(face_landmarks(rvec=(0, 0, 0), tvec=(0, 0, 600)))
    assert (np.diff(pts[:4, 0]) > 0).all() and pts[4, 0] < pts[5, 0]


def test_tracking_guard_flags_reach_the_frame_table_and_quality_report():
    """A stale track (tracker frozen, face moved) is corrected at the guard's check; the flag
    is on that frame's row, and the guard's counts are in the quality report."""
    true_face = face_landmarks()
    moved = true_face.copy()
    moved[:, 0] += 60.0  # well over 0.15 eye spans
    tracker_out = [true_face]

    class Tracker:
        running_mode = "video"

        def detect(self, frame_rgb, timestamp_ms):
            return tracker_out[0]

    class Verifier:
        running_mode = "image"

        def detect(self, frame_rgb, timestamp_ms):
            return true_face if timestamp_ms < 100 else moved

    guard = fl.GuardedFaceLandmarker(Tracker, Verifier(), fl.TrackingGuardConfig(verify_every=4))
    p = pipeline(detector=guard)
    table = p.run((k / 30, FRAME) for k in range(9))
    flags = table["flags"].fillna("").tolist()
    assert "tracking_verified" in flags[0]
    assert flags[1:4] == ["", "", ""]  # stale frames between checks are not flagged
    assert "stale_tracking_corrected" in flags[4]
    assert (table["status"] == "ok").all()
    report = wg.quality_report(table, wg.to_grid(table, 30), None, p)
    assert report["tracking_guard"]["stale_tracking_corrected"] >= 1
    assert report["tracking_guard"]["frames"] == 9
    assert report["flags"]["stale_tracking_corrected"] >= 1
    # measured disagreement on the checked frames only (frame 0 agreed, frame 4 corrected)
    d = table["guard_disagreement_rel"].to_numpy(float)
    assert d[0] == pytest.approx(0.0) and d[4] > 0.15
    assert np.isnan(d[1:4]).all()
    summary = report["guard_disagreement_rel"]
    assert summary["unit"] == "outer-eye-corner spans"
    assert summary["n_compared"] == int(np.isfinite(d).sum()) and summary["max"] == round(d[4], 4)


def test_plain_detector_has_no_tracking_guard_section():
    p, table = scripted_session()
    assert wg.quality_report(table, wg.to_grid(table, 30), None, p)["tracking_guard"] is None
    assert table["guard_disagreement_rel"].isna().all()  # no guard: no values, never zeros
    report = wg.quality_report(table, wg.to_grid(table, 30), None, p)
    assert report["guard_disagreement_rel"] is None


def test_guard_value_is_kept_when_the_pipeline_rejects_the_landmarks():
    """The guard can agree on landmarks that the pipeline's own check then rejects (here a
    mirrored face); the measured disagreement is still recorded on that invalid_landmarks row."""
    mirrored = face_landmarks()
    mirrored[:, 0] = W - mirrored[:, 0]

    class Same:
        def __init__(self, mode):
            self.running_mode = mode

        def detect(self, frame_rgb, timestamp_ms):
            return mirrored

    guard = fl.GuardedFaceLandmarker(lambda: Same("video"), Same("image"))
    table = pipeline(detector=guard).run([(0.0, FRAME), (1 / 30, FRAME)])
    assert table.loc[0, "status"] == "invalid_landmarks"
    assert table.loc[0, "guard_disagreement_rel"] == pytest.approx(0.0)
    assert np.isnan(table.loc[1, "guard_disagreement_rel"])  # not checked on frame 1


def test_older_frame_tables_without_the_column_still_report(tmp_path):
    """Sessions recorded before 2026-12-24 have no guard_disagreement_rel column."""
    p, table = scripted_session()
    old = table.drop(columns="guard_disagreement_rel")
    old.to_csv(tmp_path / "frames.csv", index=False)
    reread = pd.read_csv(tmp_path / "frames.csv")
    report = wg.quality_report(reread, wg.to_grid(reread, 30), None, p)
    assert report["guard_disagreement_rel"] is None and report["frames_received"] == len(old)


# ----------------------------------------------------------------------------------------------
# Calibration integration (CLI with stub estimator, fake landmarker and in-memory frames)


def _cli_env(monkeypatch, frame_size=(W, H)):
    from mba_ml.features.eye import face_landmarks as fl_mod

    class FakeMediaPipe:
        def __init__(self, path, running_mode="video"):
            self.running_mode = running_mode

        def detect(self, frame_rgb, timestamp_ms):
            return face_landmarks()

        def close(self):
            pass

    requested = {}

    def frames(source, max_frames, frame_size=None):
        requested["frame_size"] = frame_size
        img = np.zeros((frame_size_[1], frame_size_[0], 3), np.uint8)
        return iter([(k / 30, img) for k in range(4)])

    frame_size_ = frame_size
    monkeypatch.setattr(fl_mod, "MediaPipeFaceLandmarker", FakeMediaPipe)
    monkeypatch.setattr(wg, "iter_capture", frames)
    monkeypatch.setattr(
        wg.GazeEstimator, "from_registry", classmethod(lambda cls, version=None: StubEstimator())
    )
    return requested


def _calibration_file(tmp_path, size=(W, H), verdict="pass"):
    from mba_ml.features.eye.camera_calibration import SCHEMA

    doc = {
        "schema": SCHEMA, "image_size": list(size), "camera_matrix": CAMERA.camera_matrix.tolist(),
        "dist_coeffs": [0.0] * 5, "rms_px": 0.2, "camera_label": "test", "views_used": 20,
        "quality": {"verdict": verdict, "problems": []},
    }  # fmt: skip
    path = tmp_path / "camera.json"
    path.write_text(json.dumps(doc))
    return path


def _cli(tmp_path, *extra):
    return wg.main(["--camera", "0", "--landmarker", str(tmp_path / "x.task"),
                    "--output-dir", str(tmp_path / "out"), *extra])  # fmt: skip


def test_cli_uses_a_validated_calibration(tmp_path, monkeypatch):
    requested = _cli_env(monkeypatch)
    cal = _calibration_file(tmp_path)
    assert _cli(tmp_path, "--calibration", str(cal), "--width", str(W), "--height", str(H)) == 0
    assert requested["frame_size"] == (W, H)
    report = json.loads((tmp_path / "out" / "quality.json").read_text())
    assert report["camera"]["source"] == "calibrated"
    assert report["calibration"]["verdict"] == "pass"
    assert report["calibration"]["sha256"] == hashlib.sha256(cal.read_bytes()).hexdigest()


def test_cli_without_calibration_records_the_assumed_fov(tmp_path, monkeypatch):
    _cli_env(monkeypatch)
    assert _cli(tmp_path) == 0
    report = json.loads((tmp_path / "out" / "quality.json").read_text())
    assert report["camera"]["source"] == "assumed_fov" and report["calibration"] is None


@pytest.mark.parametrize(("size", "verdict"), [((1280, 720), "pass"), ((W, H), "fail")])
def test_cli_refuses_a_mismatched_or_failed_calibration(tmp_path, monkeypatch, size, verdict):
    _cli_env(monkeypatch)
    cal = _calibration_file(tmp_path, size, verdict)
    assert _cli(tmp_path, "--calibration", str(cal)) == 2
    assert not (tmp_path / "out").exists()


def test_cli_needs_both_width_and_height(tmp_path, monkeypatch):
    _cli_env(monkeypatch)
    assert _cli(tmp_path, "--width", "1280") == 2


# ----------------------------------------------------------------------------------------------
# --no-gaze mode (no gaze model; synthetic landmarks and in-memory frames only)


def no_gaze_pipeline(detector=None, **cfg):
    detector = detector or ScriptedDetector()
    return wg.WebcamGazePipeline(detector, None, CAMERA, wg.WebcamConfig(**cfg))


def test_no_gaze_frames_end_at_landmarks_ok_with_empty_gaze():
    script = {100: None, 133: face_landmarks(openness=0.05)}
    p = no_gaze_pipeline(ScriptedDetector(script))
    table = p.run([(0.0, FRAME), (0.1, FRAME), (0.133, FRAME), (0.167, FRAME)])
    assert list(table["status"]) == ["landmarks_ok", "no_face", "eyes_closed", "landmarks_ok"]
    gaze = ["pitch_norm_deg", "yaw_norm_deg", "pitch_cam_deg", "yaw_cam_deg"]
    assert table[gaze].isna().all().all()  # gaze fields stay empty on every row
    ok = table["status"] == "landmarks_ok"
    assert table.loc[ok, ["crop_coverage", "face_distance_mm", "ear"]].notna().all().all()
    assert table.loc[2, "ear"] < 0.2 and p.gaze_model_used is False
    assert p.normalisation == CANDIDATE_PARAMS  # approved V1, from the decisions file


def test_no_gaze_keeps_every_failure_status():
    bad = face_landmarks()
    bad[263] = np.nan
    script = {33: RuntimeError("hiccup"), 67: bad, 100: face_landmarks(tvec=(0, -40, 170))}
    table = no_gaze_pipeline(ScriptedDetector(script)).run(
        [(0.0, FRAME), (0.033, FRAME), (0.067, FRAME), (0.1, FRAME), (0.1, FRAME), (0.133, None)]
    )
    assert list(table["status"]) == ["landmarks_ok", "detector_error", "invalid_landmarks",
                                     "implausible_distance", "timestamp_not_increasing",
                                     "frame_unavailable"]  # fmt: skip


def test_no_gaze_matches_the_gaze_pipeline_except_gaze():
    """Same frames with and without a model: identical rows apart from status ok/landmarks_ok
    and the gaze columns."""
    script = {round(i / 30 * 1000): face_landmarks(openness=0.05) for i in range(10, 14)}
    frames = [(i / 30, FRAME) for i in range(30)]
    a = pipeline(ScriptedDetector(script)).run(frames)
    b = no_gaze_pipeline(ScriptedDetector(script)).run(frames)
    assert list(b["status"]) == [s.replace("ok", "landmarks_ok") for s in a["status"]]
    same = [c for c in wg.COLUMNS if c not in ("status", "pitch_norm_deg", "yaw_norm_deg",
                                                 "pitch_cam_deg", "yaw_cam_deg")]  # fmt: skip
    pd.testing.assert_frame_equal(a[same], b[same])


def test_no_gaze_features_have_blinks_and_no_gaze_columns():
    script = {round(i / 30 * 1000): face_landmarks(openness=0.05) for i in range(40, 44)}
    frames = [(i / 30, FRAME) for i in range(90)]
    p = no_gaze_pipeline(ScriptedDetector(script))
    grid = wg.to_grid(p.run(frames), 30)
    feats = wg.gaze_features(grid, p.config, include_gaze=False)
    assert not [c for c in feats.columns if c.startswith("gaze_")]
    assert feats["blink"].sum() == 1 and feats.loc[44, "blink"]
    full = wg.gaze_features(grid, p.config)  # the blink part is identical either way
    pd.testing.assert_frame_equal(feats, full[feats.columns])


def test_no_gaze_quality_report_states_that_no_model_was_used():
    script = {round(i / 30 * 1000): None for i in range(5, 8)}
    p = no_gaze_pipeline(ScriptedDetector(script))
    table = p.run([(i / 30, FRAME) for i in range(30)])
    grid = wg.to_grid(table, 30)
    report = wg.quality_report(table, grid, wg.gaze_features(grid, p.config, False), p)
    assert report["mode"] == "no_gaze" and report["gaze_model_used"] is False
    assert report["estimator"] == wg.NO_GAZE_ESTIMATOR and "no gaze model" in report["estimator"]
    assert report["gaze_valid_ratio"] is None
    assert report["face_detected_ratio"] == round(27 / 30, 4)
    assert report["landmarks_ok_ratio"] == round(27 / 30, 4)
    assert report["status_counts"]["landmarks_ok"] == 27 and report["status_counts"]["ok"] == 0
    assert report["reprojection_rms_px"]["median"] is not None
    assert report["normalisation"] == {"focal_px": 960.0, "distance_mm": 600.0, "size_px": 224}


def test_default_report_is_unchanged_by_the_no_gaze_mode():
    p, table = scripted_session()
    report = wg.quality_report(table, wg.to_grid(table, 30), None, p)
    for key in ("mode", "gaze_model_used", "landmarks_ok_ratio", "normalisation_use"):
        assert key not in report
    assert "landmarks_ok" not in report["status_counts"]
    assert list(report["status_counts"]) == list(wg.STATUSES)


def test_normalisation_must_match_the_gaze_model():
    other = type(CANDIDATE_PARAMS)(focal_px=900.0, distance_mm=600.0, size_px=224)
    with pytest.raises(ValueError, match="must match"):
        wg.WebcamGazePipeline(ScriptedDetector(), StubEstimator(), CAMERA, normalisation=other)


def test_cli_no_gaze_reads_no_registry_and_writes_empty_gaze(tmp_path, monkeypatch):
    _cli_env(monkeypatch)

    def refuse(cls, version=None):
        raise AssertionError("--no-gaze must not read the registry")

    monkeypatch.setattr(wg.GazeEstimator, "from_registry", classmethod(refuse))
    before = registry_digest(REGISTRY_DIR)
    assert _cli(tmp_path, "--no-gaze") == 0
    out = tmp_path / "out"
    report = json.loads((out / "quality.json").read_text())
    assert report["gaze_model_used"] is False and report["gaze_valid_ratio"] is None
    assert report["clock"]["source"] == "live_camera"
    assert isinstance(report["clock"]["origin_monotonic_s"], float)
    frames = pd.read_csv(out / "frames.csv")
    assert set(frames["status"]) == {"landmarks_ok"}
    gaze = ["pitch_norm_deg", "yaw_norm_deg", "pitch_cam_deg", "yaw_cam_deg"]
    assert frames[gaze].isna().all().all()
    features = pd.read_csv(out / "features.csv")
    assert "blink" in features and not [c for c in features if c.startswith("gaze_")]
    assert registry_digest(REGISTRY_DIR) == before


def test_cli_no_gaze_with_a_registered_but_unactivated_registry(
    tmp_path, monkeypatch, registry_in_state
):
    """Nothing active: the default refuses (exit 3, no output), --no-gaze runs."""
    _cli_env(monkeypatch)
    monkeypatch.setattr(wg.GazeEstimator, "from_registry", _loader_for(registry_in_state("empty")))
    assert _cli(tmp_path) == 3 and not (tmp_path / "out").exists()
    assert _cli(tmp_path, "--no-gaze") == 0


def test_cli_default_uses_the_activated_registry_version(tmp_path, monkeypatch, registry_in_state):
    """v1 active: the default loads it from the registry with no --model-version (exit 0) and
    the report names it; the capture is the synthetic one from `_cli_env` (no camera)."""
    _cli_env(monkeypatch)
    reg = registry_in_state("activated")
    monkeypatch.setattr(wg.GazeEstimator, "from_registry", _loader_for(reg))
    assert _cli(tmp_path) == 0
    quality = json.loads((tmp_path / "out" / "quality.json").read_text())
    assert quality["estimator"] == "registry:gaze_estimator/v1"
    assert quality["normalisation"] == {"focal_px": 960.0, "distance_mm": 600.0, "size_px": 224}


def test_cli_no_gaze_refuses_a_model_version(tmp_path, monkeypatch):
    _cli_env(monkeypatch)
    assert _cli(tmp_path, "--no-gaze", "--model-version", "v1") == 2
    assert not (tmp_path / "out").exists()


def test_cli_video_file_has_no_clock_origin(tmp_path, monkeypatch):
    _cli_env(monkeypatch)
    code = wg.main(["--video", str(tmp_path / "v.mp4"), "--landmarker", str(tmp_path / "x.task"),
                    "--output-dir", str(tmp_path / "out"), "--no-gaze"])  # fmt: skip
    assert code == 0
    clock = json.loads((tmp_path / "out" / "quality.json").read_text())["clock"]
    assert clock["source"] == "video_file" and clock["origin_monotonic_s"] is None


def test_face_centre_columns_hold_the_pose_face_centre():
    rvec, tvec = np.array([0.05, -0.1, 0.02]), np.array([30.0, -20.0, 620.0])
    for p in (pipeline(ScriptedDetector(default=face_landmarks(rvec, tvec))),
              no_gaze_pipeline(ScriptedDetector(default=face_landmarks(rvec, tvec)))):  # fmt: skip
        row = p.process_frame(FRAME, 0.0)
        got = [row["face_center_x_mm"], row["face_center_y_mm"], row["face_center_z_mm"]]
        assert np.allclose(got, true_face_center(rvec, tvec), atol=0.5)
        assert np.linalg.norm(got) == pytest.approx(row["face_distance_mm"], abs=0.5)
    row = pipeline(ScriptedDetector({0: None})).process_frame(FRAME, 0.0)  # no face
    assert np.isnan([row["face_center_x_mm"], row["face_center_y_mm"]]).all()


def test_quality_report_counts_long_closure_events_not_frames():
    """Regression: `long_closures` used to be the number of grid slots flagged long_closure."""
    fps, closures = 30, [(10, 70), (100, 130), (160, 175)]  # 2 s, 1 s, and 0.5 s (a blink)
    script = {round(i / fps * 1000): face_landmarks(openness=0.05)
              for a, b in closures for i in range(a, b)}  # fmt: skip
    p = no_gaze_pipeline(ScriptedDetector(script), fps=fps)
    table = p.run([(i / fps, FRAME) for i in range(200)])
    grid = wg.to_grid(table, fps)
    feats = wg.gaze_features(grid, p.config, False)
    report = wg.quality_report(table, grid, feats, p)
    max_frames = BlinkConfig(fps).max_frames
    assert report["long_closures"] == 2
    assert report["long_closure_slots"] == (60 - max_frames) + (30 - max_frames)
    assert report["blinks"] == 1  # the 15-frame closure is a blink, not a long closure
    # the same events the session scorer counts
    assert report["long_closures"] == len(bv._onsets(feats["long_closure"]))
