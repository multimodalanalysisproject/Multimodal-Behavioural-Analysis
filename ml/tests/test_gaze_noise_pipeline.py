"""Integration: actual webcam_gaze output files -> gaze_noise.measure (Phase 4 Task 5a).

`test_gaze_noise.py` builds frames.csv by hand. Here the real `webcam_gaze.main` writes
frames.csv, features.csv and quality.json, from a scripted face and a RANDOM-WEIGHT ResNet-18,
and `gaze_noise` reads them back: real column names, CSV dtypes after the round trip, missing
values (no face, eyes closed, dropped frames) and the report's compatibility.

No camera is used: frame capture and MediaPipe are replaced in-process, and cv2.VideoCapture is
made to fail if anything calls it. The gaze values come from random weights, so every number
here is meaningless as a measurement; only formats and the handling of the data are tested.
"""

import contextlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from mba_ml.features.eye import face_landmarks as fl_mod
from mba_ml.features.eye import gaze_noise as gn
from mba_ml.inference import webcam_gaze as wg
from mba_ml.inference.gaze_estimator import GazeEstimator
from mba_ml.models.gaze_net import build_gaze_model

_spec = importlib.util.spec_from_file_location(
    "webcam_feature_helpers_noise", Path(__file__).with_name("test_webcam_features.py")
)
_h = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_h)
W, H = _h.CAMERA.image_size
FPS = 30
DURATION_S = gn.INTRO_S + len(gn.build_targets()) * gn.DWELL_S + 1.0  # 60 s

# Target i is on screen from 5 + 3i s; its measurement window starts 0.8 s later.
NO_FACE_S = [(14.1, 17.1), (21.0, 21.3)]  # target 3 lost entirely; target 5 briefly
EYES_CLOSED_S = [(27.0, 27.2)]  # target 7
DROPPED_S = [(33.0, 33.1)]  # target 9: frames that never arrive (frame_unavailable)
GEOMETRY = gn.ScreenGeometry(300.0, 190.0, 1920, 1080, 8.0)


def _inside(t, spans):
    return any(a <= t < b for a, b in spans)


@contextlib.contextmanager
def scripted_cli():
    """Patch capture, MediaPipe and the registry lookup; yield a function that runs the CLI."""
    open_face, closed_face = _h.face_landmarks(), _h.face_landmarks(openness=0.05)

    class FakeMediaPipe:  # both the tracking and the independent detector
        def __init__(self, path, running_mode="video"):
            self.running_mode = running_mode

        def detect(self, frame_rgb, timestamp_ms):
            t = timestamp_ms / 1000
            if _inside(t, NO_FACE_S):
                return None
            return closed_face if _inside(t, EYES_CLOSED_S) else open_face

        def close(self):
            pass

    def frames(source, max_frames, frame_size=None):
        rng = np.random.default_rng(0)  # a new image every frame, so the random CNN's output
        for k in range(int(DURATION_S * FPS)):  # varies like real noise
            t = k / FPS
            yield t, None if _inside(t, DROPPED_S) else rng.integers(0, 256, (H, W, 3), np.uint8)

    def no_camera(*a, **k):
        raise AssertionError("a camera was opened")

    def random_model(cls, version=None):
        torch.manual_seed(0)
        return GazeEstimator(build_gaze_model(pretrained=False), source="random-weights (test)")

    def run(out: Path, *extra) -> int:
        return wg.main(["--camera", "0", "--landmarker", str(out.parent / "fake.task"),
                        "--output-dir", str(out), *extra])  # fmt: skip

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(wg.cv2, "VideoCapture", no_camera)
        mp.setattr(fl_mod, "MediaPipeFaceLandmarker", FakeMediaPipe)
        mp.setattr(wg, "iter_capture", frames)
        mp.setattr(wg.GazeEstimator, "from_registry", classmethod(random_model))
        yield run


def presenter_log(origin_monotonic_s: float) -> dict:
    """The real presenter loop with a stand-in clock that starts at the capture origin (as
    when the presenter is started right after the pipeline) and a display that draws nothing."""
    ticks = iter(np.arange(0, DURATION_S + 5, 0.005))

    def clock():
        return origin_monotonic_s + float(next(ticks))

    return gn.run_targets(gn.build_targets(), lambda u, v: True, clock, screen_px=(1920, 1080))


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """One 60 s scripted session through the real CLI (about 20 s: a random ResNet-18 per frame)."""
    tmp_path = tmp_path_factory.mktemp("noise_session")
    out = tmp_path / "session"
    with scripted_cli() as run:
        assert run(out) == 0
    quality = json.loads((out / "quality.json").read_text())
    targets = tmp_path / "targets.json"
    targets.write_text(json.dumps(presenter_log(quality["clock"]["origin_monotonic_s"])))
    return out, targets, quality


def test_pipeline_files_have_the_columns_and_dtypes_gaze_noise_reads(session):
    out, _, quality = session
    # the default (gaze) report has no `gaze_model_used` key by design (WEBCAM_GAZE_PIPELINE.md
    # §6.1: the default report is unchanged); only --no-gaze writes it, as False. measure_files
    # refuses exactly `False`, so an absent key means a gaze model ran.
    assert "gaze_model_used" not in quality and "mode" not in quality
    assert quality["estimator"].startswith("random")
    assert quality["clock"]["source"] == "live_camera"
    assert isinstance(quality["clock"]["origin_monotonic_s"], float)
    assert quality["grid"]["fps"] == FPS
    frames = pd.read_csv(out / "frames.csv")
    used = ["timestamp_s", "status", "pitch_cam_deg", "yaw_cam_deg",
            "face_center_x_mm", "face_center_y_mm", "face_center_z_mm"]  # fmt: skip
    assert set(used) <= set(frames.columns) and list(frames.columns) == list(wg.COLUMNS)
    for col in used[2:]:
        assert frames[col].dtype == np.float64, col  # NaN for missing, never strings
    assert pd.api.types.is_string_dtype(frames["status"])  # object or pandas' string dtype
    assert frames["timestamp_s"].dtype == np.float64
    ok = frames["status"] == "ok"
    assert frames.loc[ok, used[2:]].notna().all().all()  # every ok frame has gaze and position
    assert frames.loc[~ok, ["pitch_cam_deg", "yaw_cam_deg"]].isna().all().all()
    no_face = frames["status"] == "no_face"
    assert no_face.sum() == round(3.3 * FPS)
    assert frames.loc[no_face, used[4:]].isna().all().all()
    assert (frames["status"] == "eyes_closed").sum() == round(0.2 * FPS)
    assert (frames["status"] == "frame_unavailable").sum() == round(0.1 * FPS)
    assert frames.loc[ok, "pitch_cam_deg"].std() > 0  # the random CNN output varies


def test_measure_reads_actual_pipeline_output(session):
    out, targets, _ = session
    report = gn.measure_files(targets, out, GEOMETRY, allow_unregistered=True)
    json.dumps(report, allow_nan=False)  # strict JSON: no NaN or infinity leaks into the report
    assert report["schema"] == gn.NOISE_SCHEMA
    assert report["source"] == "UNREGISTERED MODEL - development only"
    assert report["valid_for_phase6"] is False  # never, for an unregistered model
    assert report["alignment"]["source"] == "quality.json clock.origin_monotonic_s"
    assert report["target_log"]["completed"] is True

    fx = report["fixations"]
    assert fx["planned"] == 18 and fx["valid"] == 17
    assert fx["rejected"] == {"too_few_valid_frames": 1, "too_few_samples": 1, "head_moved": 0}
    per = {f["index"]: f for f in fx["per_fixation"]}
    assert per[3]["valid_fraction"] == 0.0 and "too_few_valid_frames" in per[3]["rejected"]
    for i, lost_s in ((5, 0.3), (7, 0.2), (9, 0.1)):  # brief losses: kept, fraction reduced
        assert not per[i]["rejected"], i
        assert per[i]["valid_fraction"] == pytest.approx(1 - lost_s / 2.2, abs=0.03), i
    assert all(not per[i]["rejected"] and per[i]["valid_fraction"] == 1.0
               for i in per if i not in (3, 5, 7, 9))  # fmt: skip

    prec = report["precision"]
    for key in ("std_deg", "rms_s2s_deg", "std_pitch_deg", "std_yaw_deg"):
        assert np.isfinite(prec[key]) and prec[key] > 0, key
    assert -1 < prec["lag1_pitch"] < 1 and -1 < prec["lag1_yaw"] < 1
    assert np.isfinite(report["accuracy"]["accuracy_deg"])
    loss = report["data_loss"]
    assert 0 < loss["missing_ratio"] < 0.1 and loss["gaps"] >= 4
    assert loss["gap_s"]["max"] == pytest.approx(3.0, abs=0.1)  # the lost target
    assert report["effective_fps"] == pytest.approx(FPS, abs=0.6)  # dropped frames lower it
    assert report["usable"] is True
    params = report["augmentation_parameters"]
    assert params["sd_deg"] == {"pitch": prec["std_pitch_deg"], "yaw": prec["std_yaw_deg"]}
    assert params["missing_ratio"] == loss["missing_ratio"]

    # the measured parameters drive the Phase 6 degradation without error
    degraded, fps_out = gn.degrade_gaze(np.zeros((600, 2)), 60.0, params, np.random.default_rng(0))
    assert fps_out == params["effective_fps"] and np.isfinite(degraded).any()


def test_measure_without_geometry_and_through_the_cli(session, capsys):
    out, targets, _ = session
    report = gn.measure_files(targets, out, None, allow_unregistered=True)
    assert report["accuracy"] is None and report["usable"] is True
    # the CLI never accepts an unregistered model: a random-weight session is refused
    assert gn.main(["measure", "--targets", str(targets), "--session", str(out)]) == 2
    assert "not a registered one" in capsys.readouterr().err
    with pytest.raises(ValueError, match="not a registered one"):
        gn.measure_files(targets, out, GEOMETRY)


def test_a_no_gaze_session_is_refused(tmp_path):
    out = tmp_path / "no_gaze"
    with scripted_cli() as run:
        assert run(out, "--no-gaze", "--max-frames", "60") == 0
    quality = json.loads((out / "quality.json").read_text())
    assert quality["gaze_model_used"] is False
    targets = tmp_path / "targets.json"
    targets.write_text(json.dumps(presenter_log(quality["clock"]["origin_monotonic_s"])))
    with pytest.raises(ValueError, match="--no-gaze"):
        gn.measure_files(targets, out, None, allow_unregistered=True)
