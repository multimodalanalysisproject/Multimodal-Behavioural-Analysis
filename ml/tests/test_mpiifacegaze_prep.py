"""MPIIFaceGaze preprocessing (§1.1-1.6) and LOPO split, on synthetic participants only."""

import hashlib
import json

import cv2
import numpy as np
import pytest
import scipy.io as sio
from scipy.spatial.transform import Rotation

from mba_ml.data.mpiifacegaze import gaze_vector, vector_to_pitch_yaw
from mba_ml.features.eye import mpiifacegaze_prep as prep
from mba_ml.features.eye.mpiifacegaze_prep import (
    CANDIDATE_PARAMS,
    AnnotationError,
    NormalizationParams,
    check_splits,
    columns,
    gaze_arrow_2d,
    gaze_vectors,
    imagenet_denormalize,
    imagenet_normalize,
    lopo_splits,
    normalization_rotation,
    normalize_gaze,
    normalize_head,
    participant_labels,
    pitch_yaw_to_vectors,
    read_annotations,
    read_calibration,
    resize_rgb,
    review_sample,
    review_sheets,
    rotation_matrices,
    screen_to_camera,
    validate_participant,
    vectors_to_pitch_yaw,
    warp_face,
    warp_matrix,
)

CAMERA = np.array([[995.0, 0, 625.0], [0, 998.0, 364.0], [0, 0, 1]])
DIST = np.array([[-0.16, 0.67, -0.001, -0.003, -1.02]])
MONITOR_R = np.array([[-0.015], [-3.064], [0.047]])
MONITOR_T = np.array([[115.8], [-3.8], [-30.6]])
SCREEN = {"width_pixel": 1280, "height_pixel": 800, "width_mm": 286.47, "height_mm": 179.04}
FACE_OFFSET = np.array([-0.55, 21.6, -7.5])  # fc - ht in head coordinates (|.| ~ 22.87 mm)
# 6-point face model in head coordinates (mm): 4 eye corners, 2 mouth corners
FACE_MODEL = np.array(
    [[-45, -5, 0], [-20, -5, 0], [20, -5, 0], [45, -5, 0], [-25, 60, 0], [25, 60, 0]], float
)


def make_participant(root, pid="p00", n=12, seed=0, image_size=(1280, 720)):
    """A participant folder whose annotations are geometrically consistent with its calibration."""
    rng = np.random.default_rng(seed)
    folder = root / pid
    cal = folder / "Calibration"
    cal.mkdir(parents=True)
    sio.savemat(
        cal / "Camera.mat",
        {
            "cameraMatrix": CAMERA,
            "distCoeffs": DIST,
            "retval": np.array([[0.48]]),
            "rvecs": np.zeros((3, 3)),
            "tvecs": np.zeros((3, 3)),
        },
    )
    sio.savemat(cal / "monitorPose.mat", {"rvects": MONITOR_R, "tvecs": MONITOR_T})
    sio.savemat(cal / "screenSize.mat", {k: np.array([[v]]) for k, v in SCREEN.items()})
    calib = read_calibration(folder)
    lines = []
    w, h = image_size
    for i in range(n):
        hr = rng.normal(0, 0.15, 3)  # small head rotation, as in the real files
        rot = Rotation.from_rotvec(hr).as_matrix()
        ht = np.array([rng.uniform(-60, 60), rng.uniform(-40, 40), rng.uniform(400, 700)])
        fc = ht + rot @ FACE_OFFSET
        screen = np.array([[rng.uniform(0, 1280), rng.uniform(0, 800)]])
        gt = screen_to_camera(screen, calib)[0]
        pts = (rot @ FACE_MODEL.T).T + ht
        lm, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), CAMERA, None)
        lm = lm.reshape(-1)
        path = f"day{1 + i // 5:02d}/{i:04d}.jpg"
        img = np.full((h, w, 3), 90, np.uint8)
        cv2.circle(img, (int(lm[0]), int(lm[1])), 6, (0, 0, 255), -1)
        (folder / path).parent.mkdir(exist_ok=True)
        cv2.imwrite(str(folder / path), img)
        eye = "left" if i % 2 else "right"
        values = [*screen[0], *lm, *hr, *ht, *fc, *gt]
        lines.append(" ".join([path, *(f"{v:.6f}" for v in values), eye]))
    (folder / f"{pid}.txt").write_text("\n".join(lines) + "\n")
    return folder


def digest(folder):
    h = hashlib.sha256()
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(folder)).encode() + p.read_bytes())
    return h.hexdigest()


@pytest.fixture
def participant(tmp_path):
    return make_participant(tmp_path)


# ----------------------------------------------------------------------------------------------
# §1.1 load and validate


def test_reads_documented_layout(participant):
    df = read_annotations(participant / "p00.txt")
    assert df.shape == (12, 28) and df["head_rot_x"].dtype == np.float64
    assert set(df["eval_eye"]) == {"left", "right"}


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda parts: parts[:-1], "27 columns"),
        (lambda parts: [*parts[:5], "abc", *parts[6:]], "non-numeric"),
        (lambda parts: [*parts[:5], "nan", *parts[6:]], "non-finite"),
        (lambda parts: [*parts[:-1], "both"], "eval eye"),
        (lambda parts: ["images/0001.png", *parts[1:]], "unexpected image paths"),
    ],
)
def test_rejects_layout_violations(participant, mutate, message):
    path = participant / "p00.txt"
    lines = path.read_text().splitlines()
    lines[3] = " ".join(mutate(lines[3].split()))
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(AnnotationError, match=message):
        read_annotations(path)


def test_rejects_duplicates_and_empty_files(participant, tmp_path):
    path = participant / "p00.txt"
    lines = path.read_text().splitlines()
    path.write_text("\n".join([*lines, lines[0]]) + "\n")
    with pytest.raises(AnnotationError, match="duplicated"):
        read_annotations(path)
    empty = tmp_path / "empty.txt"
    empty.write_text("\n")
    with pytest.raises(AnnotationError, match="no annotation rows"):
        read_annotations(empty)


def test_reads_calibration_including_the_rvects_spelling(participant):
    cal = read_calibration(participant)
    assert np.array_equal(cal["camera_matrix"], CAMERA)
    assert cal["dist_coeffs"].shape == (5,)
    assert cal["screen_px"] == (1280, 800)
    assert np.allclose(cal["monitor_rvec"], MONITOR_R.ravel())


def test_rejects_a_non_pinhole_camera(participant):
    bad = CAMERA.copy()
    bad[2] = [0, 1, 1]
    sio.savemat(
        participant / "Calibration" / "Camera.mat",
        {"cameraMatrix": bad, "distCoeffs": DIST, "retval": np.array([[0.5]])},
    )
    with pytest.raises(ValueError, match="pinhole"):
        read_calibration(participant)


def test_integrity_checks_pass_on_consistent_data(participant):
    report = validate_participant(participant)
    assert report["passed"] and report["rows"] == 12
    assert report["gt_from_screen_max_err_mm"] <= 1e-5
    assert report["missing_images"] == 0 and report["image_sizes"] == {"1280x720": 12}
    assert report["face_rigid_offset_mm"]["median"] == pytest.approx(
        np.linalg.norm(FACE_OFFSET), abs=1e-3
    )


def _rewrite(participant, row, column, value):
    path = participant / "p00.txt"
    lines = path.read_text().splitlines()
    parts = lines[row].split()
    parts[column] = value
    lines[row] = " ".join(parts)
    path.write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize(
    ("column", "value", "field"),
    [
        (24, "50.0", "gt_from_screen_max_err_mm"),  # gt no longer on the screen point
        (21, "-5.0", "face_rigid_offset_mm"),  # fc moved away from the rigid face model
        (3, "5000", "landmarks_outside_image"),  # landmark outside the 1280 x 720 image
    ],
)
def test_integrity_checks_catch_corruption(participant, column, value, field):
    _rewrite(participant, 2, column, value)
    report = validate_participant(participant)
    assert not report["passed"]
    assert report[field] not in (0, None)


def test_missing_image_fails_validation(participant):
    (participant / "day01" / "0002.jpg").unlink()
    report = validate_participant(participant)
    assert report["missing_images"] == 1 and not report["passed"]


def test_gaze_pointing_away_from_the_camera_fails(participant):
    _rewrite(participant, 1, 26, "2000.0")  # gt far behind the face
    _rewrite(participant, 1, 1, "0")  # keep it off-screen too: also breaks the gt check
    report = validate_participant(participant)
    assert report["gaze_away_from_camera"] == 1 and not report["passed"]


def test_images_of_another_size_are_flagged_not_dropped(participant):
    # Like p01 day14: a 320 x 240 image whose head pose used the 1280 x 720 intrinsics.
    small = np.full((240, 320, 3), 90, np.uint8)
    cv2.imwrite(str(participant / "day01" / "0003.jpg"), small)
    _rewrite(participant, 3, 3, "100")
    _rewrite(participant, 3, 4, "100")
    report = validate_participant(participant)
    assert report["unexpected_image_size"] == 1 and not report["passed"]
    assert report["flagged_images"]["day01/0003.jpg"][0] == "image_size_320x240"
    assert len(participant_labels(participant)) == 12  # still labelled, only flagged


def test_raw_files_are_never_modified(participant):
    before = digest(participant)
    validate_participant(participant)
    participant_labels(participant)
    review_sheets(participant, CANDIDATE_PARAMS, undistort=False)
    assert digest(participant) == before


# ----------------------------------------------------------------------------------------------
# §1.2 gaze vector and §1.6 pitch/yaw


def test_gaze_vector_is_gt_minus_fc(participant):
    df = read_annotations(participant / "p00.txt")
    g = gaze_vectors(df)
    assert np.allclose(g, columns(df, "gt") - columns(df, "fc"))
    first = gaze_vector(tuple(columns(df, "fc")[0]), tuple(columns(df, "gt")[0]))
    assert np.allclose(g[0], first)


def test_vectorized_angles_equal_the_existing_scalar_convention():
    rng = np.random.default_rng(1)
    v = rng.normal(size=(200, 3))
    ours = vectors_to_pitch_yaw(v)
    for row, vec in zip(ours, v, strict=True):
        ref = vector_to_pitch_yaw(tuple(vec))
        assert row == pytest.approx([ref.pitch_deg, ref.yaw_deg], abs=1e-12)


@pytest.mark.parametrize(
    ("vector", "expected"),
    [
        ((0, 0, -1), (0, 0)),  # straight into the camera
        ((0, -1, -1), (45, 0)),  # up (camera y points down)
        ((0, 1, -1), (-45, 0)),
        ((-1, 0, -1), (0, 45)),  # towards camera -x
        ((1, 0, -1), (0, -45)),
    ],
)
def test_known_angles(vector, expected):
    assert vectors_to_pitch_yaw(np.array([vector], float))[0] == pytest.approx(expected)


def test_round_trips():
    rng = np.random.default_rng(2)
    v = rng.normal(size=(500, 3))
    unit = v / np.linalg.norm(v, axis=1, keepdims=True)
    assert np.abs(pitch_yaw_to_vectors(vectors_to_pitch_yaw(v)) - unit).max() < 1e-12
    py = np.column_stack([rng.uniform(-89, 89, 500), rng.uniform(-179, 179, 500)])
    assert np.abs(vectors_to_pitch_yaw(pitch_yaw_to_vectors(py)) - py).max() < 1e-9


def test_zero_vector_is_rejected():
    with pytest.raises(ValueError, match="zero-length"):
        vectors_to_pitch_yaw(np.zeros((1, 3)))


# ----------------------------------------------------------------------------------------------
# §1.3 normalisation


def test_rodrigues_matches_opencv():
    rng = np.random.default_rng(3)
    for rvec in rng.normal(0, 1, (20, 3)):
        assert np.allclose(rotation_matrices(rvec)[0], cv2.Rodrigues(rvec)[0], atol=1e-12)


def test_normalisation_rotation_properties():
    rng = np.random.default_rng(4)
    hr = rng.normal(0, 0.3, (100, 3))
    fc = np.column_stack(
        [rng.uniform(-100, 100, 100), rng.uniform(-80, 80, 100), rng.uniform(300, 900, 100)]
    )
    r = normalization_rotation(hr, fc)
    assert np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-12)
    assert np.allclose(np.linalg.det(r), 1.0)
    forward = np.einsum("nij,nj->ni", r, fc)
    assert np.allclose(forward[:, :2], 0, atol=1e-9)  # the virtual camera looks at fc
    assert np.allclose(forward[:, 2], np.linalg.norm(fc, axis=1))
    head_x = np.einsum("nij,nj->ni", r, rotation_matrices(hr)[:, :, 0])
    assert np.allclose(head_x[:, 1], 0, atol=1e-12)  # roll removed: head x-axis stays horizontal


def test_frontal_face_on_the_axis_needs_no_rotation():
    r = normalization_rotation(np.zeros((1, 3)), np.array([[0, 0, 500.0]]))
    assert np.allclose(r[0], np.eye(3))


def test_warp_puts_the_face_centre_in_the_middle_at_a_fixed_scale():
    params = NormalizationParams(focal_px=960, distance_mm=600, size_px=224)
    for distance in (350.0, 500.0, 800.0):
        fc = np.array([40.0, -30.0, distance])
        r = normalization_rotation(np.array([[0.1, -0.2, 0.05]]), fc[None])[0]
        w = warp_matrix(r, fc, CAMERA, params)

        def to_norm(point, w=w):
            p = CAMERA @ point
            q = w @ (p / p[2])
            return q[:2] / q[2]

        assert to_norm(fc) == pytest.approx([112, 112], abs=1e-6)
        # A 20 mm segment across the face spans focal * 20 / 600 px whatever the distance.
        side = r.T @ np.array([10.0, 0, 0])
        span = np.linalg.norm(to_norm(fc + side) - to_norm(fc - side))
        assert span == pytest.approx(960 * 20 / 600, rel=1e-3)


def test_normalised_gaze_points_where_the_target_projects():
    """The numeric counterpart of the §1.3 visual check."""
    params = CANDIDATE_PARAMS
    rng = np.random.default_rng(5)
    for _ in range(50):
        fc = np.array([rng.uniform(-80, 80), rng.uniform(-60, 60), rng.uniform(350, 800)])
        g = np.array([rng.uniform(-200, 200), rng.uniform(0, 250), -fc[2] + rng.uniform(-40, 0)])
        hr = rng.normal(0, 0.2, (1, 3))
        r = normalization_rotation(hr, fc[None])[0]
        w = warp_matrix(r, fc, CAMERA, params)
        tip = fc + 1.0 * g / np.linalg.norm(g)  # a point 1 mm along the gaze
        p = CAMERA @ tip
        q = w @ (p / p[2])
        direction = q[:2] / q[2] - params.size_px / 2
        py = vectors_to_pitch_yaw(normalize_gaze(g[None], r[None]))[0]
        arrow = gaze_arrow_2d(py, 1.0)
        cosine = direction @ arrow / np.linalg.norm(direction) / np.linalg.norm(arrow)
        assert cosine > 0.9999


def test_normalisation_preserves_the_angle_to_the_camera_ray():
    rng = np.random.default_rng(6)
    fc = np.column_stack(
        [rng.uniform(-80, 80, 30), rng.uniform(-60, 60, 30), rng.uniform(350, 800, 30)]
    )
    g = rng.normal(size=(30, 3))
    r = normalization_rotation(rng.normal(0, 0.2, (30, 3)), fc)
    gn = normalize_gaze(g, r)
    before = np.einsum(
        "ni,ni->n",
        g / np.linalg.norm(g, axis=1, keepdims=True),
        fc / np.linalg.norm(fc, axis=1, keepdims=True),
    )
    assert np.allclose(gn[:, 2], before)  # angle to the face-centre ray is unchanged


def test_labels_do_not_depend_on_focal_length_distance_or_undistortion(participant):
    # participant_labels takes no normalisation parameters: R uses only head pose and fc.
    labels = participant_labels(participant)
    df = read_annotations(participant / "p00.txt")
    r = normalization_rotation(columns(df, "head_rot"), columns(df, "fc"))
    expected = vectors_to_pitch_yaw(normalize_gaze(gaze_vectors(df), r))
    assert np.allclose(labels[["gaze_pitch_norm_deg", "gaze_yaw_norm_deg"]], expected)
    assert len(labels) == 12 and labels["participant"].eq("p00").all()


def test_normalised_head_pose_is_r_times_head_rotation():
    hr = np.array([[0.1, -0.2, 0.3]])
    r = normalization_rotation(hr, np.array([[30.0, 20.0, 600.0]]))
    m = rotation_matrices(normalize_head(hr, r))[0]
    assert np.allclose(m, r[0] @ rotation_matrices(hr)[0])


def test_warp_face_output_and_colour_order():
    image = np.zeros((720, 1280, 3), np.uint8)
    image[:] = (255, 0, 0)  # pure blue in OpenCV's BGR order
    w = warp_matrix(np.eye(3), np.array([0, 0, 600.0]), CAMERA, CANDIDATE_PARAMS)
    out = warp_face(image, w, CANDIDATE_PARAMS)
    assert out.shape == (224, 224, 3) and out.dtype == np.uint8
    assert tuple(out[112, 112]) == (0, 0, 255)  # RGB


def test_warp_face_input_checks():
    w = np.eye(3)
    with pytest.raises(ValueError, match="8-bit"):
        warp_face(np.zeros((10, 10, 3), np.float32), w, CANDIDATE_PARAMS)
    with pytest.raises(ValueError, match="undistortion"):
        warp_face(np.zeros((10, 10, 3), np.uint8), w, CANDIDATE_PARAMS, undistort=True)


def test_undistortion_is_applied_only_on_request():
    image = np.random.default_rng(7).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    w = warp_matrix(np.eye(3), np.array([0, 0, 600.0]), CAMERA, CANDIDATE_PARAMS)
    plain = warp_face(image, w, CANDIDATE_PARAMS)
    undist = warp_face(image, w, CANDIDATE_PARAMS, CAMERA, DIST.ravel(), undistort=True)
    assert np.array_equal(plain, warp_face(image, w, CANDIDATE_PARAMS, CAMERA, DIST.ravel()))
    assert not np.array_equal(plain, undist)


def test_parameters_have_no_defaults():
    with pytest.raises(TypeError):
        NormalizationParams()  # values are a decision, not a default
    assert prep.CANDIDATE_UNDISTORT is False and "CANDIDATE" in prep.CANDIDATE_SOURCE


# ----------------------------------------------------------------------------------------------
# §1.4 resize and §1.5 ImageNet normalisation


def test_resize_is_a_no_op_at_224_and_needs_an_explicit_interpolation_otherwise():
    img = np.zeros((224, 224, 3), np.uint8)
    assert resize_rgb(img) is img
    with pytest.raises(ValueError, match="interpolation"):
        resize_rgb(np.zeros((448, 448, 3), np.uint8))
    assert resize_rgb(np.zeros((448, 448, 3), np.uint8), interpolation=cv2.INTER_AREA).shape == (
        224,
        224,
        3,
    )
    with pytest.raises(ValueError, match="8-bit"):
        resize_rgb(np.zeros((224, 224, 3), np.float32))


def test_imagenet_normalisation():
    rng = np.random.default_rng(8)
    img = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
    x = imagenet_normalize(img)
    assert x.shape == (3, 224, 224) and x.dtype == np.float32
    assert x[0, 5, 7] == pytest.approx((img[5, 7, 0] / 255 - 0.485) / 0.229, abs=1e-5)
    assert x[2, 5, 7] == pytest.approx((img[5, 7, 2] / 255 - 0.406) / 0.225, abs=1e-5)
    assert np.array_equal(imagenet_denormalize(x), img)
    with pytest.raises(ValueError):
        imagenet_normalize(img.astype(np.float32))


# ----------------------------------------------------------------------------------------------
# LOPO split


def test_lopo_split_is_participant_independent():
    folds = lopo_splits()
    assert len(folds) == 15
    check_splits(folds)
    assert sorted(f["test"][0] for f in folds) == list(prep.PARTICIPANTS)
    assert all(len(f["validation"]) == 2 and len(f["train"]) == 12 for f in folds)
    counts = {p: sum(p in f["validation"] for f in folds) for p in prep.PARTICIPANTS}
    assert set(counts.values()) == {2}
    assert folds == lopo_splits(list(reversed(prep.PARTICIPANTS)))


def test_split_checks_catch_leaks():
    folds = lopo_splits()
    folds[3]["train"].append(folds[3]["test"][0])
    with pytest.raises(ValueError, match="two partitions"):
        check_splits(folds)
    folds = lopo_splits()
    folds[0]["train"].remove("p05")
    with pytest.raises(ValueError, match="cover"):
        check_splits(folds)
    folds = lopo_splits()
    folds[1]["test"], folds[1]["validation"] = ["p00"], ["p01", "p02"]
    folds[1]["train"] = [p for p in prep.PARTICIPANTS if p not in ("p00", "p01", "p02")]
    with pytest.raises(ValueError, match="exactly once"):
        check_splits(folds)


# ----------------------------------------------------------------------------------------------
# Visual-check sample


def test_review_sample_is_fixed_distinct_and_per_participant():
    a = review_sample(2927, "p00")
    assert len(a) == 20 and len(set(a)) == 20
    assert np.array_equal(a, review_sample(2927, "p00"))
    assert not np.array_equal(a, review_sample(2927, "p01"))
    assert len(review_sample(7, "p03")) == 7


def test_review_sheets_layout(participant):
    make_participant(participant.parent, "p01", n=25, seed=3)
    sheets = review_sheets(participant.parent / "p01", CANDIDATE_PARAMS, undistort=False)
    assert sheets["normalized"].shape == (4 * 224, 5 * 224, 3)
    assert sheets["original"].shape == (4 * 180, 5 * 320, 3)
    assert len(sheets["rows"]) == 20 and len(set(sheets["images"])) == 20


# ----------------------------------------------------------------------------------------------
# Command line, end to end on a synthetic data root


def test_main_end_to_end_on_synthetic_data(tmp_path, monkeypatch):
    raw = tmp_path / "raw" / "mpiifacegaze" / "extracted" / "Data"
    raw.mkdir(parents=True)
    for i, pid in enumerate(prep.PARTICIPANTS):
        make_participant(raw, pid, n=4, seed=i)
    before = digest(raw)
    monkeypatch.setenv("MBA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(prep, "SPLIT_PATH", tmp_path / "repo" / "splits.json")
    monkeypatch.setattr(prep, "METADATA_PATH", tmp_path / "repo" / "meta.json")
    assert prep.main(["--review-candidate"]) == 0
    assert digest(raw) == before
    out = tmp_path / "interim" / "eye" / "mpiifacegaze"
    assert len((out / "labels.csv").read_text().splitlines()) == 1 + 15 * 4
    assert "integrity_flags" in (out / "labels.csv").read_text().splitlines()[0]
    meta = json.loads((out / "preprocess_meta.json").read_text())
    assert meta["normalization"]["v1_status"] == "approved"
    assert meta["normalization"]["v2_status"] == "confirmed"
    assert meta["participants_passed_integrity"] == 15
    assert meta["flagged_rows"] == 0 and meta["excluded_rows"] == 0
    split = json.loads((tmp_path / "repo" / "splits.json").read_text())
    check_splits(split["folds"])
    assert set(split["rows_per_participant"].values()) == {4}
    assert len(list((out / "visual_check").glob("*.png"))) == 30
    assert not list(tmp_path.rglob("*.tmp*"))


def test_main_refuses_without_the_dataset(tmp_path, monkeypatch):
    monkeypatch.setenv("MBA_DATA_DIR", str(tmp_path))
    assert prep.main([]) == 2
