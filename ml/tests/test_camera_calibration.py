"""Chessboard calibration: synthetic corners and rendered synthetic board images only.

No camera is opened and no image of a person is used.
"""

import hashlib
import json

import cv2
import numpy as np
import pytest

from mba_ml.features.eye import camera_calibration as cc

BOARD = cc.Board(9, 6, 25.0)
W, H = 640, 480
K_TRUE = np.array([[600.0, 0, 324.0], [0, 600.0, 236.0], [0, 0, 1]])
D_TRUE = np.array([-0.12, 0.08, 0.001, -0.0005, 0.0])


def poses(n=20, seed=0, size=(W, H), k=K_TRUE, max_tilt=35.0, dist=(450, 700), edge=5):
    """Board poses spread over the image (centres on a jittered grid) with varied tilt."""
    rng = np.random.default_rng(seed)
    centre = BOARD.object_points().mean(0).astype(np.float64)
    corners = BOARD.object_points().astype(np.float64)
    out, attempts = [], 0
    while len(out) < n:
        attempts += 1
        if attempts > 20000:
            raise RuntimeError("cannot place the board; widen dist or reduce edge")
        u, v = rng.uniform(0.2, 0.8) * size[0], rng.uniform(0.2, 0.8) * size[1]
        if len(out) < 9:  # first nine views: centres on a 3 x 3 grid, towards the image corners
            u = (0.25 + 0.25 * (len(out) % 3)) * size[0]
            v = (0.25 + 0.25 * (len(out) // 3)) * size[1]
        tilt = np.radians(rng.uniform(-max_tilt, max_tilt, 2))
        rvec = np.array([tilt[0], tilt[1], rng.uniform(-0.2, 0.2)])
        r = cv2.Rodrigues(rvec)[0]
        ray = np.linalg.inv(k) @ [u, v, 1.0]
        t = ray / np.linalg.norm(ray) * rng.uniform(*dist) - r @ centre
        proj, _ = cv2.projectPoints(corners, rvec, t, k, None)
        p = proj.reshape(-1, 2)
        if (p > edge).all() and (p < np.array(size) - edge).all():
            out.append((rvec, t))
    return out


def corner_points(pose_list, k=K_TRUE, d=D_TRUE, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    pts = []
    for rvec, t in pose_list:
        proj, _ = cv2.projectPoints(BOARD.object_points().astype(np.float64), rvec, t, k, d)
        pts.append(proj.reshape(-1, 2) + rng.normal(0, noise, (BOARD.cols * BOARD.rows, 2)))
    return [p.astype(np.float32) for p in pts]


def render(rvec, t, k=K_TRUE, size=(W, H), sq=40, margin=40, ss=4):
    """Grey image of the board under a pinhole camera (no distortion), rendered at ss x the
    resolution and area-averaged down (anti-aliased, like a real lens and sensor)."""
    tex = np.full(((BOARD.rows + 1) * sq + 2 * margin, (BOARD.cols + 1) * sq + 2 * margin), 255,
                  np.uint8)  # fmt: skip
    for j in range(BOARD.rows + 1):
        for i in range(BOARD.cols + 1):
            if (i + j) % 2 == 0:
                tex[
                    margin + j * sq : margin + (j + 1) * sq, margin + i * sq : margin + (i + 1) * sq
                ] = 0
    s, o = BOARD.square_mm / sq, margin + sq - 0.5  # inner corner (0,0) is at texel edge o
    to_mm = np.array([[s, 0, -o * s], [0, s, -o * s], [0, 0, 1]])
    # Low-res pixel centre x maps to high-res coordinate ss * x + (ss - 1) / 2.
    k_hi = np.diag([ss, ss, 1.0]) @ k + np.array(
        [[0, 0, (ss - 1) / 2], [0, 0, (ss - 1) / 2], [0, 0, 0]]
    )
    r = cv2.Rodrigues(np.asarray(rvec, np.float64))[0]
    hom = k_hi @ np.column_stack([r[:, 0], r[:, 1], t]) @ to_mm
    big = cv2.warpPerspective(tex, hom, (size[0] * ss, size[1] * ss), flags=cv2.INTER_LINEAR,
                              borderValue=160)  # fmt: skip
    return cv2.resize(big, size, interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------------------------
# Board and corners


def test_board_validation_and_object_points():
    with pytest.raises(ValueError):
        cc.Board(2, 6, 25)
    with pytest.raises(ValueError):
        cc.Board(9, 6, 0)
    p = BOARD.object_points()
    assert p.shape == (54, 3) and p.dtype == np.float32 and (p[:, 2] == 0).all()
    assert p[1].tolist() == [25, 0, 0] and p[9].tolist() == [0, 25, 0]  # row by row
    assert p[-1].tolist() == [200, 125, 0]


def test_detect_corners_on_a_rendered_board_is_subpixel():
    rvec, t = np.array([0.3, -0.2, 0.05]), np.array([-90.0, -50.0, 500.0])
    found = cc.detect_corners(render(rvec, t), BOARD)
    true = corner_points([(rvec, t)], d=None)[0]
    assert found is not None and found.shape == (54, 2)
    err = min(np.abs(found - true).max(), np.abs(found[::-1] - true).max())
    assert err < 0.1


def test_detect_corners_returns_none_without_a_full_board():
    assert cc.detect_corners(np.full((H, W), 128, np.uint8), BOARD) is None
    img = render(np.array([0.1, 0.1, 0]), np.array([-90.0, -50.0, 500.0]))
    img[:, : W // 2] = 160  # half of the board hidden
    assert cc.detect_corners(img, BOARD) is None


# ----------------------------------------------------------------------------------------------
# Calibration from corners


def test_recovers_known_intrinsics_and_distortion():
    pts = corner_points(poses(20), noise=0.1)
    sol = cc.calibrate_points(pts, BOARD, (W, H))
    k, d = sol["camera_matrix"], sol["dist_coeffs"]
    assert k[0, 0] == pytest.approx(600, rel=0.005) and k[1, 1] == pytest.approx(600, rel=0.005)
    assert abs(k[0, 2] - 324) < 2 and abs(k[1, 2] - 236) < 2
    assert d[0] == pytest.approx(-0.12, abs=0.02) and d[1] == pytest.approx(0.08, abs=0.06)
    assert d[4] == 0.0  # k3 fixed
    assert 0.08 < sol["rms_px"] < 0.2  # about sqrt(2) x 0.1 px noise
    recomputed = cc.reprojection_errors(pts, BOARD, sol)
    np.testing.assert_allclose(recomputed, sol["per_view_rms_px"], atol=1e-3)
    assert len(sol["std_intrinsics"]) >= 4 and (sol["std_intrinsics"][:4] > 0).all()


def test_noise_free_corners_give_near_zero_error():
    sol = cc.calibrate_points(corner_points(poses(15)), BOARD, (W, H))
    assert sol["rms_px"] < 1e-3
    assert sol["camera_matrix"][0, 0] == pytest.approx(600, rel=1e-4)


def test_free_k3():
    sol = cc.calibrate_points(corner_points(poses(20), noise=0.05), BOARD, (W, H), fix_k3=False)
    assert sol["fix_k3"] is False and sol["camera_matrix"][0, 0] == pytest.approx(600, rel=0.01)


def test_too_few_views_cannot_be_solved():
    with pytest.raises(cc.CalibrationError, match="at least 4"):
        cc.calibrate_points(corner_points(poses(3)), BOARD, (W, H))


def test_tilts_coverage_and_distortion_measures():
    pl = poses(20)
    tilts = cc.board_tilts_deg([r for r, _ in pl])
    expected = np.degrees([np.arccos(cv2.Rodrigues(r)[0][2, 2]) for r, _ in pl])
    np.testing.assert_allclose(tilts[:, 0], expected, atol=1e-6)
    assert cc.coverage(corner_points(pl), (W, H)) == 1.0
    centre_only = [np.array([[W / 2, H / 2]], np.float32)]
    assert cc.coverage(centre_only, (W, H)) == pytest.approx(1 / 9)
    assert cc.max_distortion_px(K_TRUE, np.zeros(5), (W, H)) < 1e-6
    assert cc.max_distortion_px(K_TRUE, D_TRUE, (W, H)) > 5


# ----------------------------------------------------------------------------------------------
# Quality checks


def good_measures(**over):
    m = {
        "views": 20, "rms_px": 0.3, "per_view_rms_px": [0.3] * 20, "max_view_rms_px": 0.3,
        "median_view_rms_px": 0.3, "coverage": 1.0, "tilt_deg": [30.0] * 20,
        "max_tilt_deg": 35.0, "horizontal_tilt_range_deg": 50.0, "vertical_tilt_range_deg": 50.0,
        "board_distance_mm": [500.0] * 20, "hfov_deg": 70.0, "vfov_deg": 45.0,
        "aspect_error": 0.001, "principal_offset": [0.01, 0.01], "focal_std_rel": [0.002, 0.002],
        "principal_std_rel": [0.003, 0.003], "max_distortion_px": 10.0,
    }  # fmt: skip
    m.update(over)
    return m


def status(q, name):
    return next(c["status"] for c in q["checks"] if c["name"] == name)


def test_good_calibration_passes():
    q = cc.assess_quality(good_measures())
    assert q["verdict"] == "pass" and q["problems"] == [] and q["outlier_views"] == []


@pytest.mark.parametrize(
    ("over", "check", "expected"),
    [
        ({"views": 12}, "views", "warn"),
        ({"views": 8}, "views", "fail"),
        ({"rms_px": 0.7}, "rms_px", "warn"),
        ({"rms_px": 1.5}, "rms_px", "fail"),
        ({"coverage": 8 / 9}, "coverage", "warn"),
        ({"coverage": 5 / 9}, "coverage", "fail"),
        ({"max_tilt_deg": 15.0}, "max_tilt_deg", "warn"),
        ({"max_tilt_deg": 5.0}, "max_tilt_deg", "fail"),
        ({"vertical_tilt_range_deg": 5.0}, "tilt_variety_deg", "warn"),
        ({"principal_offset": [0.15, 0.0]}, "principal_point_offset", "warn"),
        ({"principal_offset": [0.0, 0.3]}, "principal_point_offset", "fail"),
        ({"aspect_error": 0.05}, "aspect_error", "warn"),
        ({"aspect_error": 0.2}, "aspect_error", "fail"),
        ({"hfov_deg": 140.0}, "hfov_deg", "fail"),
        ({"focal_std_rel": [0.02, 0.0]}, "focal_std_rel", "warn"),
        ({"focal_std_rel": [0.0, 0.05]}, "focal_std_rel", "fail"),
        ({"principal_std_rel": [0.03, 0.0]}, "principal_std_rel", "warn"),
        ({"principal_std_rel": [0.0, 0.08]}, "principal_std_rel", "fail"),
        ({"max_view_rms_px": 1.2}, "worst_view_rms_px", "warn"),
    ],
)
def test_each_quality_check(over, check, expected):
    q = cc.assess_quality(good_measures(**over))
    assert status(q, check) == expected
    assert q["verdict"] == expected
    assert len(q["problems"]) == 1 and q["problems"][0].startswith(check)


def test_outlier_view_is_reported():
    errors = [0.3] * 19 + [0.9]
    q = cc.assess_quality(good_measures(per_view_rms_px=errors, max_view_rms_px=0.9))
    assert q["outlier_views"] == [19] and status(q, "worst_view_rms_px") == "warn"
    small = [0.04] * 19 + [0.13]  # > 2 x median but tiny in absolute terms: not an outlier
    assert cc.assess_quality(good_measures(per_view_rms_px=small, max_view_rms_px=0.13),
                             )["outlier_views"] == []  # fmt: skip
    loose = cc.QualityThresholds(view_error_outlier_factor=4.0)
    assert cc.assess_quality(good_measures(per_view_rms_px=errors, max_view_rms_px=0.9),
                             loose)["outlier_views"] == []  # fmt: skip


def test_fronto_parallel_views_fail_the_tilt_check_on_real_solutions():
    pts = corner_points(poses(15, max_tilt=3.0), noise=0.1)
    sol = cc.calibrate_points(pts, BOARD, (W, H))
    q = cc.assess_quality(cc.calibration_measures(pts, BOARD, (W, H), sol))
    assert status(q, "max_tilt_deg") == "fail" and q["verdict"] == "fail"


# ----------------------------------------------------------------------------------------------
# Images, JSON export, loading and CLI


@pytest.fixture(scope="module")
def image_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("calib")
    for i, (rvec, t) in enumerate(poses(16, seed=3, dist=(350, 550), edge=20)):
        cv2.imwrite(str(folder / f"view_{i:02d}.png"), render(rvec, t))
    cv2.imwrite(str(folder / "blank.png"), np.full((H, W), 128, np.uint8))
    cv2.imwrite(str(folder / "small.png"), np.full((240, 320), 128, np.uint8))
    (folder / "notes.txt").write_text("ignored")
    return folder


def test_calibrate_images_end_to_end(image_folder):
    before = {p.name: p.read_bytes() for p in image_folder.iterdir()}
    doc = cc.calibrate_images(cc.list_images(image_folder), BOARD, label="synthetic")
    assert {p.name: p.read_bytes() for p in image_folder.iterdir()} == before  # read-only
    assert doc["schema"] == cc.SCHEMA and doc["image_size"] == [W, H]
    assert doc["views_used"] == 16
    assert {r["image"]: r["reason"] for r in doc["views_rejected"]} == {
        "blank.png": "board_not_found",
        "small.png": "size 320x240 != 640x480",
    }
    k = np.array(doc["camera_matrix"])
    assert k[0, 0] == pytest.approx(600, rel=0.01) and abs(k[0, 2] - 324) < 4
    assert np.abs(doc["dist_coeffs"]).max() < 0.05  # rendered without distortion
    assert doc["rms_px"] < 0.2 and doc["quality"]["verdict"] == "pass", doc["quality"]["problems"]
    first = doc["per_view"][0]
    assert first["image"] == "view_00.png"
    assert (
        first["sha256"] == hashlib.sha256((image_folder / "view_00.png").read_bytes()).hexdigest()
    )
    assert first["recomputed_rms_px"] == pytest.approx(first["rms_px"], abs=1e-3)
    assert str(image_folder) not in json.dumps(doc)  # file names only, no local paths
    assert doc["derived"]["hfov_deg"] == pytest.approx(np.degrees(2 * np.arctan(320 / 600)), abs=1)


def test_calibrate_images_errors(tmp_path):
    with pytest.raises(cc.CalibrationError, match="no images"):
        cc.calibrate_images([], BOARD)
    blank = tmp_path / "blank.png"
    cv2.imwrite(str(blank), np.full((H, W), 128, np.uint8))
    with pytest.raises(cc.CalibrationError, match="usable views"):
        cc.calibrate_images([blank], BOARD)


def test_cli_calibrate_writes_json_and_loads_back(image_folder, tmp_path, capsys):
    out = tmp_path / "sub" / "camera.json"
    code = cc.main(["calibrate", "--images", str(image_folder), "--cols", "9", "--rows", "6",
                    "--square-mm", "25", "--output", str(out), "--label", "synthetic"])  # fmt: skip
    assert code == 0 and out.is_file()
    assert json.loads(capsys.readouterr().out)["verdict"] == "pass"
    camera, summary = cc.load_calibration(out, (W, H))
    assert camera.source == "calibrated" and camera.image_size == (W, H)
    assert camera.camera_matrix[0, 0] == pytest.approx(600, rel=0.01)
    assert summary["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert summary["verdict"] == "pass" and summary["camera_label"] == "synthetic"


def test_cli_errors(tmp_path):
    args = ["--cols", "9", "--rows", "6", "--square-mm", "25", "--output", str(tmp_path / "c.json")]
    assert cc.main(["calibrate", "--images", str(tmp_path / "missing"), *args]) == 2
    (tmp_path / "empty").mkdir()
    assert cc.main(["calibrate", "--images", str(tmp_path / "empty"), *args]) == 2
    assert not (tmp_path / "c.json").exists()


def test_cli_capture_refuses_without_consent(tmp_path, monkeypatch):
    def no_camera(*a, **k):
        raise AssertionError("the camera must not be opened")

    monkeypatch.setattr(cc.cv2, "VideoCapture", no_camera)
    args = ["--width", "1280", "--height", "720", "--cols", "9", "--rows", "6"]
    code = cc.main(["capture", "--camera", "0", *args, "--output-dir", str(tmp_path / "imgs")])
    assert code == 3 and not (tmp_path / "imgs").exists()


def calibration_doc(size=(W, H), verdict="pass", **over):
    doc = {
        "schema": cc.SCHEMA, "image_size": list(size), "camera_matrix": K_TRUE.tolist(),
        "dist_coeffs": D_TRUE.tolist(), "rms_px": 0.2, "camera_label": "test",
        "quality": {"verdict": verdict, "problems": ["rms_px: fail"] if verdict == "fail" else []},
    }  # fmt: skip
    doc.update(over)
    return doc


def write(tmp_path, doc, name="c.json"):
    p = tmp_path / name
    p.write_text(json.dumps(doc))
    return p


def test_load_calibration_refusals(tmp_path):
    with pytest.raises(cc.CalibrationError, match="cannot read"):
        cc.load_calibration(tmp_path / "missing.json", (W, H))
    with pytest.raises(cc.CalibrationError, match="schema"):
        cc.load_calibration(write(tmp_path, {"camera_matrix": [], "dist_coeffs": []}), (W, H))
    with pytest.raises(cc.CalibrationError, match="calibrate at the resolution"):
        cc.load_calibration(write(tmp_path, calibration_doc()), (1280, 720))
    with pytest.raises(cc.CalibrationError, match="verdict is 'fail'"):
        cc.load_calibration(write(tmp_path, calibration_doc(verdict="fail")), (W, H))
    camera, summary = cc.load_calibration(
        write(tmp_path, calibration_doc(verdict="fail")), (W, H), allow_failed=True
    )
    assert summary["verdict"] == "fail"
    bad_k = K_TRUE.copy()
    bad_k[0, 0] = np.nan
    with pytest.raises(cc.CalibrationError, match="non-finite"):
        cc.load_calibration(write(tmp_path, calibration_doc(camera_matrix=bad_k.tolist())), (W, H))
    with pytest.raises(cc.CalibrationError, match="malformed"):
        cc.load_calibration(write(tmp_path, calibration_doc(dist_coeffs=[0.1, 0.2])), (W, H))
    neg = K_TRUE.copy()
    neg[0, 0] = -600
    with pytest.raises(cc.CalibrationError, match="implausible"):
        cc.load_calibration(write(tmp_path, calibration_doc(camera_matrix=neg.tolist())), (W, H))


# ----------------------------------------------------------------------------------------------
# Printable board and hold-out validation (no camera)


def test_rendered_board_has_the_stated_physical_size_and_is_detectable():
    img, info = cc.render_board(cc.Board(9, 6, 20.0), dpi=300)
    assert info["squares"] == [10, 7] and info["square_px"] == round(20 / 25.4 * 300)
    assert abs(info["square_mm_at_100_percent"] - 20.0) < 25.4 / 300  # within one pixel
    assert info["self_check_corners_found"] is True
    assert info["fits"] == {"A4 landscape": True, "US Letter landscape": True}
    assert img.shape == (info["image_px"][1], info["image_px"][0]) and img.dtype == np.uint8
    big = cc.render_board(cc.Board(9, 6, 25.0), dpi=300)[1]
    assert big["fits"]["A4 landscape"] is False  # 12 x 9 squares of 25 mm = 300 x 225 mm
    with pytest.raises(ValueError):
        cc.render_board(BOARD, dpi=50)


def test_write_board_records_dpi_and_never_overwrites(tmp_path, capsys):
    from PIL import Image

    out = tmp_path / "board.png"
    info = cc.write_board(out, cc.Board(9, 6, 20.0), dpi=300)
    with Image.open(out) as im:
        assert tuple(round(v) for v in im.info["dpi"]) == (300, 300)
    assert info["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    with pytest.raises(cc.CalibrationError, match="exists"):
        cc.write_board(out, cc.Board(9, 6, 20.0))
    assert cc.main(["board", "--cols", "9", "--rows", "6", "--square-mm", "20",
                    "--output", str(out)]) == 2  # fmt: skip
    new = tmp_path / "b2.png"
    assert cc.main(["board", "--cols", "9", "--rows", "6", "--square-mm", "20",
                    "--output", str(new)]) == 0  # fmt: skip
    printed = json.loads(capsys.readouterr().out)
    assert new.exists() and printed["self_check_corners_found"] is True


def test_holdout_validation_passes_on_consistent_views():
    pts = corner_points(poses(20), noise=0.1)
    full = cc.calibrate_points(pts, BOARD, (W, H))
    h = cc.holdout_validation(pts, BOARD, (W, H), full)
    assert h["verdict"] == "pass" and h["held_out_views"] == 4 and h["calibration_views"] == 16
    assert h["held_out_rms_px"]["median"] < 0.3 and h["advisory"] is True
    assert max(h["intrinsics_change"].values()) < 0.02


def test_holdout_validation_flags_a_bad_held_out_view():
    pts = corner_points(poses(20), noise=0.1)
    rng = np.random.default_rng(7)
    for i in (4, 9, 14, 19):  # every held-out view (each 5th) is corrupted
        pts[i] = (pts[i] + rng.normal(0, 3.0, pts[i].shape)).astype(np.float32)
    full = cc.calibrate_points(pts, BOARD, (W, H))
    h = cc.holdout_validation(pts, BOARD, (W, H), full)
    assert h["verdict"] == "warn" and any("held-out median" in p for p in h["problems"])


def test_holdout_validation_needs_enough_views():
    pts = corner_points(poses(8), noise=0.1)
    full = cc.calibrate_points(pts, BOARD, (W, H))
    assert cc.holdout_validation(pts, BOARD, (W, H), full)["verdict"] == "not_assessable"


def test_calibration_report_includes_the_advisory_holdout(image_folder):
    report = cc.calibrate_images(cc.list_images(image_folder), BOARD)
    h = report["holdout_validation"]
    assert h["verdict"] in ("pass", "warn", "not_assessable")
    assert "verdict" in report["quality"]  # the main verdict is computed as before
