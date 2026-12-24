"""Webcam building blocks: head pose (PnP), MediaPipe mapping and checks, EAR blinks.

Synthetic geometry and fake detectors. The real-data tests (PnP against the MPIIFaceGaze
annotations; MediaPipe IMAGE mode on dataset images) run only with MBA_REAL_DATA_TESTS=1 (the
MediaPipe one also needs the pinned model file) and only read.
"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from mba_ml.data.verify import REPO_ROOT, data_dir
from mba_ml.features.eye import face_landmarks as fl
from mba_ml.features.eye import head_pose as hp
from mba_ml.features.eye.blink import (
    LEFT_EYE_EAR,
    RIGHT_EYE_EAR,
    BlinkConfig,
    CausalBlinkDetector,
    blink_features,
    both_eyes_ear,
    count_long_closures,
    event_onsets,
    eye_aspect_ratio,
    long_closure_frames,
)
from mba_ml.features.eye.mpiifacegaze_prep import RAW_SUBDIR, normalization_rotation

CAMERA = hp.CameraModel.from_fov(640, 480, 60.0)
POSE = (np.array([0.05, -0.12, 0.03]), np.array([25.0, -15.0, 560.0]))


# ----------------------------------------------------------------------------------------------
# Synthetic face: 478 MediaPipe-indexed points in the head frame, projected with a known pose


def head_points(openness: float = 0.3, seed: int = 0) -> np.ndarray:
    """3D points (mm, head frame). The six mapped indices are the face model; the EAR contours are
    built so that EAR = openness for a frontal view; every other index is filler on the face."""
    rng = np.random.default_rng(seed)
    pts = np.column_stack(
        [rng.uniform(-55, 55, 478), rng.uniform(-30, 95, 478), rng.uniform(-5, 15, 478)]
    )
    pts[list(fl.MPII_TO_MEDIAPIPE)] = hp.FACE_MODEL_MM
    for idx, (a, b) in ((RIGHT_EYE_EAR, (0, 1)), (LEFT_EYE_EAR, (2, 3))):
        p1, p2, p3, p4, p5, p6 = idx
        start, end = hp.FACE_MODEL_MM[a], hp.FACE_MODEL_MM[b]
        half = openness * np.linalg.norm(end - start) / 2
        for k, frac, sign in ((p2, 1 / 3, -1), (p3, 2 / 3, -1), (p6, 1 / 3, 1), (p5, 2 / 3, 1)):
            pts[k] = start + frac * (end - start) + [0, sign * half, 0]
    return pts


def face_landmarks(rvec=POSE[0], tvec=POSE[1], openness=0.3, camera=CAMERA) -> np.ndarray:
    """(478, 3) landmarks in pixels, as the MediaPipe wrapper returns them."""
    p, _ = cv2.projectPoints(
        head_points(openness), np.asarray(rvec, float), np.asarray(tvec, float),
        camera.camera_matrix, camera.dist_coeffs,
    )  # fmt: skip
    return np.column_stack([p.reshape(-1, 2), np.zeros(478)])


def true_face_center(rvec=POSE[0], tvec=POSE[1]):
    return cv2.Rodrigues(np.asarray(rvec, float))[0] @ hp.FACE_CENTER_MM + np.asarray(tvec)


# ----------------------------------------------------------------------------------------------
# Head pose


def test_face_model_is_the_recorded_least_squares_model():
    record = json.loads(
        (REPO_ROOT / "data/metadata/verification/mpiifacegaze_v6_headpose.json").read_text()
    )
    assert np.array_equal(hp.FACE_MODEL_MM, np.array(record["model_mm"]))
    assert np.linalg.norm(hp.FACE_CENTER_MM) == pytest.approx(22.86, abs=0.01)


def test_camera_from_fov():
    cam = hp.CameraModel.from_fov(1280, 720, 90.0)
    assert cam.camera_matrix[0, 0] == pytest.approx(640.0)
    assert cam.camera_matrix[0, 2] == 640 and cam.camera_matrix[1, 2] == 360
    assert cam.source == "assumed_fov" and not cam.dist_coeffs.any()
    for bad in ((0, 720, 60), (1280, 720, 5), (1280, 720, 175)):
        with pytest.raises(ValueError):
            hp.CameraModel.from_fov(*bad)


@pytest.mark.parametrize("seed", range(6))
def test_pose_and_face_centre_are_recovered_exactly_without_noise(seed):
    rng = np.random.default_rng(seed)
    rvec = rng.normal(0, 0.15, 3)
    tvec = np.array([rng.uniform(-80, 80), rng.uniform(-60, 60), rng.uniform(400, 800)])
    lm = face_landmarks(rvec, tvec)
    pose = hp.estimate_head_pose(fl.six_points(lm), CAMERA)
    assert pose is not None and pose.reprojection_rms_px < 1e-3
    assert np.allclose(pose.face_center, true_face_center(rvec, tvec), atol=0.05)
    r_true = normalization_rotation(rvec[None], true_face_center(rvec, tvec)[None])[0]
    r_est = normalization_rotation(pose.rvec[None], pose.face_center[None])[0]
    assert hp.rotation_angle_deg(r_est, r_true) < 0.01


@pytest.mark.parametrize(
    ("size", "median_max", "worst_max"),
    # 1 px landmark noise, 60 deg FOV, 450-700 mm. Measured on 200 draws (2026-12-24): median /
    # max 0.49 / 2.71 deg at 640x480, 0.24 / 1.36 at 1280x720. Lower resolution costs accuracy.
    [((640, 480), 0.75, 3.5), ((1280, 720), 0.4, 2.0)],
)
def test_normalisation_is_robust_to_landmark_noise(size, median_max, worst_max):
    """The head yaw/pitch may be ambiguous; the normalisation rotation must not be."""
    camera = hp.CameraModel.from_fov(*size, 60.0)
    rng = np.random.default_rng(1)
    errs = []
    for _ in range(60):
        rvec = rng.normal(0, 0.12, 3)
        tvec = np.array([rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(450, 700)])
        pts = fl.six_points(face_landmarks(rvec, tvec, camera=camera)) + rng.normal(0, 1.0, (6, 2))
        pose = hp.estimate_head_pose(pts, camera)
        assert pose is not None
        fc = true_face_center(rvec, tvec)
        r_true = normalization_rotation(rvec[None], fc[None])[0]
        r_est = normalization_rotation(pose.rvec[None], pose.face_center[None])[0]
        errs.append(hp.rotation_angle_deg(r_est, r_true))
    assert np.median(errs) < median_max and max(errs) < worst_max


def test_unusable_points_give_no_pose():
    pts = fl.six_points(face_landmarks())
    bad = pts.copy()
    bad[2, 0] = np.nan
    assert hp.estimate_head_pose(bad, CAMERA) is None
    assert hp.estimate_head_pose(pts[:5], CAMERA) is None
    mirrored = pts.copy()
    mirrored[:, 0] = CAMERA.image_size[0] - mirrored[:, 0]  # selfie view
    pose = hp.estimate_head_pose(mirrored, CAMERA)
    # a mirrored near-planar face only fits a turned-away pose, which is rejected; a surviving
    # pose must at least face the camera
    assert pose is None or pose.rotation[2, 2] > 0


@pytest.mark.skipif(
    os.environ.get("MBA_REAL_DATA_TESTS") != "1",
    reason="reads the real annotation files; set MBA_REAL_DATA_TESTS=1",
)
def test_pnp_against_the_real_annotations():
    raw = data_dir() / RAW_SUBDIR
    before = {p: p.stat().st_mtime_ns for p in raw.glob("p*/p*.txt")}
    report = hp.pnp_validation_report(raw, step=301)
    assert {p: p.stat().st_mtime_ns for p in raw.glob("p*/p*.txt")} == before
    assert report["fc_from_model_vs_annotated_mm"]["max"] < 0.1
    v = report["pnp_vs_annotated"]
    assert report["sample"]["pnp_failed"] == 0
    assert v["normalisation_rotation_deg"]["median"] < 0.3
    assert v["normalisation_rotation_deg"]["max"] < 3.0
    assert v["gaze_camera_frame_deg_if_cnn_perfect"]["p95"] < 0.5


def test_committed_pnp_record_supports_the_documented_numbers():
    rec = json.loads(hp.VALIDATION_PATH.read_text())
    v = rec["pnp_vs_annotated"]
    assert rec["read_only"] is True and rec["sample"]["pnp_failed"] == 0
    assert v["normalisation_rotation_deg"]["median"] < 0.3
    assert v["head_rotation_deg"]["p95"] > 20  # the documented ambiguity
    assert v["reprojection_rms_px"]["max"] > 0


# ----------------------------------------------------------------------------------------------
# MediaPipe mapping and checks


def test_mapping_constants():
    assert fl.MPII_TO_MEDIAPIPE == (33, 133, 362, 263, 61, 291)
    assert len(fl.MPII_POINT_NAMES) == 6 and len(set(fl.MPII_TO_MEDIAPIPE)) == 6
    # EAR contours share their corners with the mapped eye corners
    assert (RIGHT_EYE_EAR[0], RIGHT_EYE_EAR[3]) == fl.MPII_TO_MEDIAPIPE[:2]
    assert (LEFT_EYE_EAR[0], LEFT_EYE_EAR[3]) == fl.MPII_TO_MEDIAPIPE[2:4]


def test_to_pixels_and_six_points():
    norm = np.zeros((478, 3))
    norm[33] = (0.25, 0.5, -0.01)
    px = fl.to_pixels(norm, 640, 480)
    assert tuple(px[33]) == pytest.approx((160.0, 240.0, -6.4))
    assert fl.six_points(px).shape == (6, 2)
    assert np.array_equal(fl.six_points(px)[0], [160.0, 240.0])
    with pytest.raises(ValueError):
        fl.six_points(np.zeros((10, 3)))


def test_check_six_points():
    pts = fl.six_points(face_landmarks())
    size = CAMERA.image_size
    assert fl.check_six_points(pts, size).ok and fl.check_six_points(pts, size).flags == []
    cases = {
        "non_finite": lambda p: p.__setitem__((1, 1), np.nan),
        "outside_image": lambda p: p.__setitem__((0, 0), -3.0),
        "mirrored_input": lambda p: p.__setitem__(slice(None), p[[3, 2, 1, 0, 5, 4]]),
        "landmark_order_severe": lambda p: p.__setitem__((4, 1), p[:4, 1].min() - 5),
    }
    for reason, mutate in cases.items():
        p = pts.copy()
        mutate(p)
        check = fl.check_six_points(p, size)
        assert not check.ok and check.reason == reason
    small = fl.six_points(face_landmarks(tvec=(0, 0, 4000)))
    assert fl.check_six_points(small, size).reason == "face_too_small"
    swapped_mouth = pts.copy()
    swapped_mouth[[4, 5]] = swapped_mouth[[5, 4]]
    check = fl.check_six_points(swapped_mouth, size)
    assert check.ok and check.flags == ["landmark_order_moderate"]  # usable, flagged (V8 rule)


def test_landmarker_needs_the_model_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="model not found"):
        fl.MediaPipeFaceLandmarker(tmp_path / "missing.task")
    with pytest.raises(FileNotFoundError, match="model not found"):
        fl.MediaPipeFaceLandmarker(tmp_path / "missing.task", running_mode="image")


def test_landmarker_running_mode_must_be_image_or_video(tmp_path):
    with pytest.raises(ValueError, match="running_mode"):
        fl.MediaPipeFaceLandmarker(tmp_path / "missing.task", running_mode="live_stream")


def test_pinned_model_constants():
    assert fl.FACE_LANDMARKER_SIZE == 3_758_596
    assert fl.FACE_LANDMARKER_MD5 == "b0e7274907a1644404fef66b28dd6d85"
    assert fl.FACE_LANDMARKER_SHA256 == (
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
    )
    assert fl.FACE_LANDMARKER_URL.endswith("/float16/1/face_landmarker.task")


def test_file_digests(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc" * 1000)
    d = fl.file_digests(f)
    assert d == {
        "size": 3000,
        "md5": hashlib.md5(b"abc" * 1000).hexdigest(),
        "sha256": hashlib.sha256(b"abc" * 1000).hexdigest(),
    }


class TrackingFake:
    """Mimics VIDEO-mode carry-over: after the first face, keeps returning that first result."""

    running_mode = "video"

    def __init__(self):
        self.first = None

    def detect(self, frame_rgb, timestamp_ms):
        if self.first is None:
            self.first = face_landmarks()
        return self.first


@pytest.mark.parametrize("detector", [TrackingFake(), object()], ids=["video_mode", "undeclared"])
def test_mapping_validation_refuses_a_tracking_or_undeclared_detector(tmp_path, detector):
    with pytest.raises(ValueError, match="independent still-image detector"):
        fl.mapping_validation_report(detector, tmp_path, 1, participants=("p00",))


def test_mapping_validation_report_on_a_synthetic_participant(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "prep_helpers_webcam", Path(__file__).with_name("test_mpiifacegaze_prep.py")
    )
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    from mba_ml.features.eye.mpiifacegaze_prep import columns, read_annotations

    folder = helpers.make_participant(tmp_path / "raw", "p00", n=8)
    df = read_annotations(folder / "p00.txt")
    lm = columns(df, "landmarks").reshape(-1, 6, 2)
    by_image = {}
    for path, points in zip(df["image_path"], lm, strict=True):
        rgb = cv2.cvtColor(cv2.imread(str(folder / path)), cv2.COLOR_BGR2RGB)
        by_image[hashlib.sha256(rgb.tobytes()).hexdigest()] = points
    before = helpers.digest(folder)

    class Fake:
        """Returns the annotated points shifted by 2 px, or no face for one image."""

        running_mode = "image"
        calls = 0

        def detect(self, frame_rgb, timestamp_ms):
            Fake.calls += 1
            if Fake.calls == 3:
                return None
            out = np.full((478, 3), 100.0)
            out[list(fl.MPII_TO_MEDIAPIPE), :2] = by_image[
                hashlib.sha256(frame_rgb.tobytes()).hexdigest()
            ] + [2.0, 0.0]
            return out

    excluded = {("p00", str(df["image_path"].iloc[0]))}
    report = fl.mapping_validation_report(
        Fake(), tmp_path / "raw", 6, participants=("p00",), exclusions=excluded,
        model={"sha256": "x"},
    )  # fmt: skip
    assert helpers.digest(folder) == before  # read-only
    o = report["overall"]
    assert o["sampled"] == 6 and o["face_detected"] == 5 and o["usable"] == 5
    assert o["status"] == {"no_face": 1, "usable": 5} and report["rejections"] == {"no_face": 1}
    assert o["face_detection_rate"] == round(5 / 6, 4) and o["usable_rate"] == round(5 / 6, 4)
    assert report["per_participant"]["p00"] == o
    assert report["sample"]["images"] == 6 and report["sample"]["seed"] == fl.MAPPING_SEED
    assert len(report["sample"]["image_ids_sha256"]) == 64
    assert report["model"] == {"sha256": "x"} and report["methodology"]
    assert report["detector"]["running_mode"] == "IMAGE"
    assert [r["status"] for r in report["not_usable"]] == ["no_face"]
    for name in fl.MPII_POINT_NAMES:
        assert report["offset_px"][name]["median"] == pytest.approx(2.0)
        assert report["offset_px"][name]["n"] == 5
    ca = report["crop_alignment"]
    assert ca["normalisation_rotation_change_deg"]["max"] < 3.0
    assert ca["face_center_shift_mm"]["n"] == 5 and ca["face_distance_relative_change"]["n"] == 5
    assert 0 <= ca["share_rotation_change_over_2deg"] <= 1
    assert o["ordering_flags"] == {}
    assert sum(o["pose_check"].values()) == 5
    assert report["not_excluded_only"]["sampled"] == 6 - report["sample"]["v9_excluded_in_sample"]
    # Same seed, same sample.
    again = fl.mapping_validation_report(Fake(), tmp_path / "raw", 6, participants=("p00",))
    assert again["sample"]["image_ids_sha256"] == report["sample"]["image_ids_sha256"]


def test_mapping_cli_uses_image_mode_and_refuses_an_unpinned_model(tmp_path, monkeypatch):
    from mba_ml.features.eye.mpiifacegaze_prep import RAW_SUBDIR as raw_subdir

    (tmp_path / raw_subdir).mkdir(parents=True)
    monkeypatch.setattr(fl, "data_dir", lambda: tmp_path)
    model = tmp_path / "face_landmarker.task"
    model.write_bytes(b"not the pinned model")
    out = tmp_path / "report.json"
    seen = {}

    class Recorder:
        def __init__(self, path, running_mode="video", **kw):
            seen["running_mode"] = running_mode
            self.running_mode = running_mode

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    def fake_report(detector, raw, per_participant, seed, **kw):
        seen["detector_mode"] = detector.running_mode
        seen["model"] = kw["model"]
        seen["exclusions"] = len(kw["exclusions"])
        return {"sample": {}, "overall": {}, "rejections": {}}

    monkeypatch.setattr(fl, "MediaPipeFaceLandmarker", Recorder)
    monkeypatch.setattr(fl, "mapping_validation_report", fake_report)
    args = ["--model", str(model), "--output", str(out)]
    assert fl.main(args) == 2 and not out.exists()  # SHA-256 is not the pinned one
    assert fl.main([*args, "--allow-unpinned-model"]) == 0
    assert seen["running_mode"] == seen["detector_mode"] == "image"
    assert seen["model"]["matches_pinned_sha256"] is False
    assert seen["model"]["sha256"] == hashlib.sha256(b"not the pinned model").hexdigest()
    assert seen["exclusions"] == 1025


MODEL_FILE = Path(os.environ.get("MBA_FACE_LANDMARKER", "~/mba-data/models/face_landmarker.task"))


@pytest.mark.skipif(
    os.environ.get("MBA_REAL_DATA_TESTS") != "1" or not MODEL_FILE.expanduser().is_file(),
    reason="needs MBA_REAL_DATA_TESTS=1, dataset images and the MediaPipe model file",
)
def test_real_image_mode_carries_no_state_between_unrelated_images():
    """Regression: unrelated still images must not inherit tracking state. In IMAGE mode the
    result for an image is bit-identical whether or not another face came first, a shifted face
    is found where it is, and a blank image after a face gives no face."""
    model = MODEL_FILE.expanduser()
    assert fl.file_digests(model)["sha256"] == fl.FACE_LANDMARKER_SHA256
    raw = data_dir() / RAW_SUBDIR
    a, b = (
        cv2.cvtColor(cv2.imread(str(raw / p)), cv2.COLOR_BGR2RGB)
        for p in ("p00/day01/0005.jpg", "p05/day01/0011.jpg")
    )
    shifted = np.roll(b, 300, axis=1)
    with fl.MediaPipeFaceLandmarker(model, running_mode="image") as fresh:
        b_alone = fresh.detect(b, 0)
    with fl.MediaPipeFaceLandmarker(model, running_mode="image") as det:
        a_pts = det.detect(a, 0)
        b_after_a = det.detect(b, 0)
        shifted_after_b = det.detect(shifted, 0)
        blank_after_shifted = det.detect(np.zeros_like(a), 0)
    assert a_pts is not None and b_alone is not None
    assert np.array_equal(b_alone, b_after_a)
    assert shifted_after_b is not None
    move = fl.six_points(shifted_after_b)[:, 0] - fl.six_points(b_alone)[:, 0]
    assert np.allclose(move, 300, atol=5)
    assert blank_after_shifted is None


def test_committed_mapping_record():
    rec = json.loads(fl.MAPPING_REPORT_PATH.read_text())
    assert rec["read_only"] is True and rec["methodology"]
    assert rec["detector"]["running_mode"] == "IMAGE"
    assert rec["model"]["sha256"] == fl.FACE_LANDMARKER_SHA256
    assert rec["model"]["size"] == fl.FACE_LANDMARKER_SIZE
    assert rec["model"]["md5"] == fl.FACE_LANDMARKER_MD5
    assert rec["mapping"] == dict(zip(fl.MPII_POINT_NAMES, fl.MPII_TO_MEDIAPIPE, strict=True))
    s, o = rec["sample"], rec["overall"]
    assert s["seed"] == fl.MAPPING_SEED and s["per_participant"] == 40 and s["images"] == 600
    assert o["sampled"] == 600 and sum(o["status"].values()) == 600
    assert sum(rec["rejections"].values()) == 600 - o["usable"]
    per = rec["per_participant"]
    assert len(per) == 15 and all(p["sampled"] == 40 for p in per.values())
    for key in ("face_detected", "usable"):
        assert sum(p[key] for p in per.values()) == o[key]
    assert len(rec["not_usable"]) == 600 - o["usable"]
    assert rec["crop_alignment"]["normalisation_rotation_change_deg"]["n"] <= o["usable"]


# ----------------------------------------------------------------------------------------------
# Stale-tracking guard (fakes only)

FACE = face_landmarks()
SPAN = float(np.linalg.norm(fl.six_points(FACE)[3] - fl.six_points(FACE)[0]))


def moved(dx_spans: float) -> np.ndarray:
    out = FACE.copy()
    out[:, 0] += dx_spans * SPAN
    return out


class Script:
    """Detector returning a scripted value per call (the last one repeats)."""

    def __init__(self, values, running_mode="video"):
        self.values = list(values)
        self.running_mode = running_mode
        self.calls = 0
        self.closed = False

    def detect(self, frame_rgb, timestamp_ms):
        v = self.values[min(self.calls, len(self.values) - 1)]
        self.calls += 1
        return v

    def close(self):
        self.closed = True


def guard(tracker_values, verifier_values, **cfg):
    trackers = []

    def factory():
        trackers.append(Script(tracker_values))
        return trackers[-1]

    g = fl.GuardedFaceLandmarker(
        factory, Script(verifier_values, "image"), fl.TrackingGuardConfig(**cfg)
    )
    return g, trackers


def run(g, n):
    out = []
    for k in range(n):
        res = g.detect(FRAME_RGB, k * 33)
        out.append((res, g.last_flags))
    return out


FRAME_RGB = np.zeros((480, 640, 3), np.uint8)


def test_guard_config_validation():
    with pytest.raises(ValueError):
        fl.TrackingGuardConfig(verify_every=0)
    with pytest.raises(ValueError):
        fl.TrackingGuardConfig(max_disagreement_rel=0)
    with pytest.raises(ValueError, match="verifier"):
        fl.GuardedFaceLandmarker(lambda: Script([FACE]), Script([FACE], "video"))


def test_guard_verifies_on_acquisition_and_periodically_when_tracking_agrees():
    g, trackers = guard([FACE], [moved(0.05)], verify_every=5)
    out = run(g, 11)
    flagged = [k for k, (_, f) in enumerate(out) if f]
    assert flagged == [0, 5, 10]
    assert all(f == ("tracking_verified",) for k, (_, f) in enumerate(out) if k in flagged)
    assert all(np.array_equal(r, FACE) for r, _ in out)  # the tracked result is kept
    assert len(trackers) == 1 and g.counts["checks"] == 3


def test_guard_corrects_a_stale_track_and_resets_the_tracker():
    g, trackers = guard([FACE], [moved(0.6)])
    res, flags = run(g, 1)[0]
    assert flags == ("stale_tracking_corrected",)
    assert np.array_equal(res, moved(0.6))
    assert len(trackers) == 2 and trackers[0].closed  # fresh tracker, old one closed
    assert g.counts["tracker_resets"] == 1


def test_guard_checks_immediately_on_a_jump():
    g, _ = guard([FACE, FACE, moved(0.8)], [FACE, moved(0.8)], verify_every=100)
    out = run(g, 3)
    assert [f for _, f in out] == [("tracking_verified",), (), ("tracking_verified",)]


def test_guard_recovers_a_face_the_tracker_lost():
    g, trackers = guard([None], [FACE])
    res, flags = run(g, 1)[0]
    assert flags == ("tracking_lost_recovered",) and np.array_equal(res, FACE)
    assert len(trackers) == 2
    g2, _ = guard([None], [FACE], verify_no_face=False)
    assert run(g2, 1)[0] == (None, ())
    g3, _ = guard([None], [None])
    assert run(g3, 1)[0] == (None, ())


def test_guard_drops_a_track_the_independent_detection_does_not_confirm():
    g, trackers = guard([FACE], [None])
    assert run(g, 1)[0] == (None, ("tracking_unconfirmed",))
    assert len(trackers) == 2


# Limitations: each of these documents a failure the guard does NOT catch.


def test_limitation_stale_frames_between_routine_checks_pass_unflagged():
    # The tracker is frozen on the first face while the face has moved away (verifier truth).
    g, _ = guard([FACE], [FACE, moved(0.6)], verify_every=15)
    out = run(g, 16)
    assert out[0][1] == ("tracking_verified",)
    unflagged_stale = [k for k, (r, f) in enumerate(out[1:], 1) if not f and r is not None]
    assert len(unflagged_stale) == 14  # verify_every - 1 frames
    assert out[15][1] == ("stale_tracking_corrected",)


def test_limitation_drift_below_the_tolerance_is_accepted():
    g, _ = guard([moved(0.12)], [FACE])  # 0.12 spans off, tolerance 0.15
    assert run(g, 1)[0][1] == ("tracking_verified",)


def test_limitation_agreement_on_the_wrong_face_is_not_detected():
    wrong = moved(3.0)  # e.g. another person; both detectors pick it
    g, _ = guard([wrong], [wrong])
    res, flags = run(g, 1)[0]
    assert flags == ("tracking_verified",) and np.array_equal(res, wrong)


def test_limitation_a_verifier_miss_rejects_a_correct_track():
    g, _ = guard([FACE], [None])
    assert run(g, 1)[0] == (None, ("tracking_unconfirmed",))  # the face was really there


# ----------------------------------------------------------------------------------------------
# EAR and blinks


def test_ear_matches_the_construction():
    lm = face_landmarks(rvec=(0, 0, 0), tvec=(0, 0, 600), openness=0.3)
    right, left = both_eyes_ear(lm)
    assert right == pytest.approx(0.3, abs=0.01) and left == pytest.approx(0.3, abs=0.01)
    closed = both_eyes_ear(face_landmarks(rvec=(0, 0, 0), tvec=(0, 0, 600), openness=0.02))
    assert max(closed) < 0.05
    bad = lm.copy()
    bad[160] = np.nan
    assert np.isnan(eye_aspect_ratio(bad, RIGHT_EYE_EAR))
    flat = lm.copy()
    flat[133, :2] = flat[33, :2]
    assert np.isnan(eye_aspect_ratio(flat, RIGHT_EYE_EAR))


def test_blink_config():
    cfg = BlinkConfig(fps=30)
    assert (cfg.min_frames, cfg.max_frames) == (2, 15)
    for bad in ({"fps": 0}, {"fps": 30, "ear_threshold": 1.2}, {"fps": 30, "min_blink_s": 1.0}):
        with pytest.raises(ValueError):
            BlinkConfig(**bad)


def run_blinks(ears, fps=30):
    det = CausalBlinkDetector(BlinkConfig(fps))
    return [det.update(e) for e in ears]


def test_blink_is_confirmed_at_reopening():
    out = run_blinks([0.3] * 5 + [0.1] * 4 + [0.3] * 3)  # 4 frames = 133 ms closed
    assert [o["eyes_closed"] for o in out] == [False] * 5 + [True] * 4 + [False] * 3
    assert [i for i, o in enumerate(out) if o["blink"]] == [9] and out[9]["blink_frames"] == 4


def test_too_short_and_too_long_closures_are_not_blinks():
    short = run_blinks([0.3, 0.1, 0.3])  # 1 frame < 2
    assert not any(o["blink"] for o in short)
    long = run_blinks([0.3] + [0.1] * 20 + [0.3])  # 667 ms > 500 ms
    assert not any(o["blink"] for o in long)
    assert [o["long_closure"] for o in long].index(True) == 16


def test_a_missing_ear_ends_the_run():
    out = run_blinks([0.3, 0.1, 0.1, np.nan, 0.1, 0.3])
    assert not any(o["blink"] for o in out)  # neither part of the split run reaches 2 frames + gap
    assert out[3] == {
        "eyes_closed": False,
        "blink": False,
        "long_closure": False,
        "blink_frames": 0,
    }


def test_blink_features_are_causal():
    rng = np.random.default_rng(0)
    ear = np.where(rng.random(300) < 0.08, 0.1, 0.3)
    ear[rng.random(300) < 0.03] = np.nan
    cfg = BlinkConfig(fps=30)
    full = blink_features(ear, cfg)
    assert {"blink_count_1s", "blink_count_4s", "blink_count_60s"} <= set(full.columns)
    for k in (50, 137, 299):
        prefix = blink_features(ear[:k], cfg)
        assert prefix.equals(full.iloc[:k].reset_index(drop=True))


# ---- long-closure events (regression: quality.json counted flagged frames, not closures) ----

OPEN, SHUT = 0.3, 0.1
MAX = BlinkConfig(30).max_frames  # 15 frames = 500 ms at 30 fps


def closure_features(ears):
    return blink_features(np.asarray(ears, float), BlinkConfig(30))


def test_one_prolonged_closure_is_one_event_however_long():
    for frames in (MAX + 1, 60, 150, 900):  # 0.53 s, 2 s, 5 s, 30 s closed
        feats = closure_features([OPEN] * 3 + [SHUT] * frames + [OPEN] * 3)
        assert count_long_closures(feats) == 1
        assert long_closure_frames(feats) == frames - MAX  # flagged frames grow; events do not
    still_closed = closure_features([OPEN] + [SHUT] * 120)  # recording ends while closed
    assert count_long_closures(still_closed) == 1


def test_multiple_closures_are_counted_separately():
    ears = [OPEN] * 5
    for frames in (20, 45, 90):
        ears += [SHUT] * frames + [OPEN] * 10
    feats = closure_features(ears)
    assert count_long_closures(feats) == 3
    assert long_closure_frames(feats) == (20 - MAX) + (45 - MAX) + (90 - MAX)
    starts = event_onsets(feats["long_closure"])
    assert list(starts) == [5 + MAX, 35 + MAX, 90 + MAX]  # the frame each closure passes 500 ms


def test_consecutive_closed_frames_up_to_the_blink_limit_are_not_long_closures():
    for frames in (1, 2, 8, MAX):
        feats = closure_features([OPEN] * 3 + [SHUT] * frames + [OPEN] * 3)
        assert count_long_closures(feats) == 0 and long_closure_frames(feats) == 0
    # a single open frame separates two closures; back-to-back long runs stay two events
    feats = closure_features([OPEN] + [SHUT] * 30 + [OPEN] + [SHUT] * 30 + [OPEN])
    assert count_long_closures(feats) == 2


def test_a_missing_ear_splits_a_closure_like_the_detector_does():
    nan = float("nan")
    both_long = closure_features([OPEN] + [SHUT] * 30 + [nan] + [SHUT] * 30 + [OPEN])
    assert count_long_closures(both_long) == 2
    neither_long = closure_features([OPEN] + [SHUT] * 10 + [nan] + [SHUT] * 10 + [OPEN])
    assert count_long_closures(neither_long) == 0


def test_event_onsets_edge_cases():
    assert event_onsets([]).size == 0
    assert list(event_onsets([True, True, False, None, True])) == [0, 4]
    assert count_long_closures(None) == 0 and long_closure_frames(None) == 0
    assert count_long_closures(closure_features([OPEN]).drop(columns="long_closure")) == 0


# ---- tracking-guard disagreement logging (values recorded; decisions and thresholds as before)


def run_logged(g, n):
    out = []
    for k in range(n):
        res = g.detect(FRAME_RGB, k * 33)
        out.append((res, g.last_flags, g.last_disagreement_rel))
    return out


def invalid_face():
    bad = FACE.copy()
    bad[fl.MPII_TO_MEDIAPIPE[0], :] = np.nan  # an eye corner missing: no usable six points
    return bad


def test_disagreement_is_measured_on_checked_frames_and_empty_otherwise():
    g, _ = guard([FACE], [moved(0.05)], verify_every=5)
    out = run_logged(g, 6)
    values = [d for _, _, d in out]
    assert values[0] == pytest.approx(0.05) and values[5] == pytest.approx(0.05)
    assert all(np.isnan(v) for v in values[1:5])  # no check was due: nothing to report
    assert [f for _, f, _ in out][0] == ("tracking_verified",)


def test_disagreement_is_logged_when_the_track_is_corrected():
    g, trackers = guard([FACE], [moved(0.6)])
    res, flags, d = run_logged(g, 1)[0]
    assert flags == ("stale_tracking_corrected",) and d == pytest.approx(0.6)
    assert np.array_equal(res, moved(0.6)) and len(trackers) == 2  # behaviour unchanged


def test_no_value_when_either_side_has_no_face():
    lost, _ = guard([None], [FACE])  # tracker missed it, independent detection found it
    _, flags, d = run_logged(lost, 1)[0]
    assert flags == ("tracking_lost_recovered",) and np.isnan(d)
    unconfirmed, _ = guard([FACE], [None])  # independent detection found nothing
    res, flags, d = run_logged(unconfirmed, 1)[0]
    assert res is None and flags == ("tracking_unconfirmed",) and np.isnan(d)
    neither, _ = guard([None], [None])
    assert np.isnan(run_logged(neither, 1)[0][2])


def test_no_value_for_invalid_landmarks_on_either_side():
    g, _ = guard([invalid_face()], [FACE])
    res, flags, d = run_logged(g, 1)[0]
    assert flags == ("tracking_lost_recovered",) and np.isnan(d)
    g2, _ = guard([FACE], [invalid_face()])
    res, flags, d = run_logged(g2, 1)[0]
    assert res is None and flags == ("tracking_unconfirmed",) and np.isnan(d)


def test_values_after_a_tracker_reset_are_per_frame():
    # frame 0: corrected (0.6) and reset; frame 1: the new tracker's FACE jumps 0.6 from the
    # corrected points, so it is checked at once and agrees (0.0); frame 2: no check
    g, trackers = guard([FACE], [moved(0.6), FACE], verify_every=100)
    out = run_logged(g, 3)
    assert [f for _, f, _ in out] == [("stale_tracking_corrected",), ("tracking_verified",), ()]
    assert out[0][2] == pytest.approx(0.6) and out[1][2] == pytest.approx(0.0)
    assert np.isnan(out[2][2]) and g.counts["tracker_resets"] == 1 and len(trackers) == 2


@pytest.mark.parametrize("shift", [0.0, 0.05, 0.1499, 0.1501, 0.3, 0.9])
def test_the_decision_still_uses_the_approved_threshold(shift):
    assert fl.TrackingGuardConfig().max_disagreement_rel == 0.15  # not tuned
    g, _ = guard([FACE], [moved(shift)])
    _, flags, d = run_logged(g, 1)[0]
    assert d == pytest.approx(shift, abs=1e-9)
    assert flags == (("stale_tracking_corrected",) if d > 0.15 else ("tracking_verified",))
