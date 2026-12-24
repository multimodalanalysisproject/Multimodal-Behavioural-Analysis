"""Tests T1-T10 for the MPIIFaceGaze decisions V1-V8 (MPIIFACEGAZE_REVIEW_DECISIONS.md §4).

Synthetic data and committed metadata only. One optional check re-derives the V8 report from
the real annotation files; it runs only with MBA_REAL_DATA_TESTS=1 and only reads.
"""

import copy
import hashlib
import importlib.util
import json
import os
import tracemalloc
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from mba_ml.data.verify import REPO_ROOT, data_dir
from mba_ml.features.eye import mpiifacegaze_crops as crops
from mba_ml.features.eye import mpiifacegaze_prep as prep
from mba_ml.features.eye.mpiifacegaze_crops import (
    COVERAGE_THRESHOLD,
    CropGenerationRefused,
    apply_exclusions,
    canonical_sha256,
    content_mask,
    coverage_passes,
    crop_coverage,
    crop_generation_allowed,
    flagged_mask,
    fold_rows,
    load_json,
    load_labels,
    undistort_points,
    validate_exclusions,
    write_participant_crops,
)
from mba_ml.features.eye.mpiifacegaze_prep import (
    CANDIDATE_PARAMS,
    landmark_order_severity,
    lopo_splits,
    normalization_rotation,
    warp_face,
    warp_matrix,
)

_spec = importlib.util.spec_from_file_location(
    "mpii_prep_test_helpers", Path(__file__).with_name("test_mpiifacegaze_prep.py")
)
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
make_participant, CAMERA, DIST, digest = (
    _helpers.make_participant,
    _helpers.CAMERA,
    _helpers.DIST,
    _helpers.digest,
)

META = REPO_ROOT / "data" / "metadata"
DECISIONS = load_json(META / "mpiifacegaze_decisions.json")
EXCLUSIONS = load_json(META / "mpiifacegaze_exclusions.json")
PREPROCESSING = load_json(META / "verification" / "mpiifacegaze_preprocessing.json")
RERUN = load_json(META / "verification" / "mpiifacegaze_labels_v8_rerun.json")
LANDMARK_ORDER = load_json(META / "verification" / "mpiifacegaze_landmark_order.json")
SPLIT_PATH = REPO_ROOT / "data" / "splits" / "eye" / "mpiifacegaze_lopo.json"

# Pinned 2026-12-21 when the decisions were recorded; decisions and exclusions re-pinned the same
# day when V6 changed from "retain flagged" to "exclude". A change here needs a new review.
# Re-pinned 2026-12-23 for V9 (O1 off-screen gaze targets); V1 is unchanged.
# Re-pinned 2026-12-24 for V2: confirmed by the project owner after the visual review
# (previous pin 609fdead...); V1 is unchanged.
# Re-pinned 2026-12-24 for V1: approved by the project owner (previous pins 365aa959... and
# V1 f4f9924d...); the settings are unchanged, only the status and the sign-off fields.
DECISIONS_SHA256 = "80051cd57a068b5e47a4f6b4af8866305cee60d5ee94b25c3997e86a29e1e010"
V1_SHA256 = "179341da52a71b89e467666226c9e6fe3ee6a38dd886e5c5fc4cb4324af7ccb7"
# The provisional V1 entry the V2 sheets were reviewed against (kept in the V2 record).
V1_SHA256_AT_V2_REVIEW = "f4f9924d22b2f3740be14b99da6e66aeb32646d4c2322cc8310d4101e97c1598"
EXCLUSIONS_SHA256 = "61bbadbf1dafa3c6168b5aec0c76c7670060d74ffc8909819dcaa6b3b603cea0"
# The 18 V3/V5/V6 entries of 2026-12-21, byte-for-byte (previous EXCLUSIONS_SHA256 2daf72f5...).
ORIGINAL_18_ENTRIES_SHA256 = "7176cd7988229ead8523fcbf10e8937cfa41095eaca08926b564a7b33c90df0e"
LANDMARK_ORDER_SHA256 = "d93939d9434a908865619657e31bec593893fa73d0ed6db88adf68c90fc8bc58"
SPLIT_FILE_SHA256 = "54ab80709f8bddd610a62c572b400e48d56e96003c709c0a4156eb28b015ea87"

V3_IDS = {
    ("p01", f"day14/{n}.jpg") for n in ("0086", "0087", "0088", "0091", "0100", "0108", "0124")
}
V5_IDS = {("p10", "day08/0058.jpg"), ("p07", "day18/0124.jpg"), ("p08", "day21/0081.jpg")}
V6_IDS = {
    ("p08", f"day{d}.jpg")
    for d in (
        "07/0115",
        "10/0288",
        "19/0034",
        "22/0319",
        "23/0053",
        "26/0023",
        "39/0217",
        "46/0056",
    )
}
V6B_IDS = {("p12", "day05/0356.jpg"), ("p13", "day10/0125.jpg")}
# V9 (2026-12-23): O1 off-screen gaze targets. p07: every image of these days (images per day).
V9_P07_DAYS = {
    "day02": 24, "day04": 82, "day06": 57, "day07": 24, "day11": 36, "day12": 98,
    "day13": 13, "day14": 27, "day15": 48, "day17": 23, "day19": 81, "day21": 13,
    "day23": 22, "day38": 88, "day47": 145, "day50": 84, "day55": 86, "day56": 34,
}  # fmt: skip
V9_P02_IDS = {("p02", f"day21/{i}.jpg") for i in ("0008", "0014", "0019", "0020", "0024")}
V9_P10_IDS = {
    ("p10", f"day05/{i:04d}.jpg") for i in range(1, 20) if i not in (12, 17)
}  # 0012 and 0017 do not exist
V9_COUNT = 1007
TOTAL_EXCLUDED = 18 + V9_COUNT
ROWS_USED = 37667 - TOTAL_EXCLUDED  # 36,642


def confirmed(decisions=DECISIONS):
    """A copy with V1 signed off and V2 confirmed: synthetic tests of the writer only."""
    d = copy.deepcopy(decisions)
    d["decisions"]["V1"]["status"] = "approved"
    d["decisions"]["V2"]["status"] = "confirmed"
    return d


# ----------------------------------------------------------------------------------------------
# Recorded decisions


def test_decisions_are_recorded_and_pinned():
    assert canonical_sha256(DECISIONS) == DECISIONS_SHA256
    d = DECISIONS["decisions"]
    assert d["V1"]["status"] == "approved"  # by the project owner, 2026-12-24
    assert d["V2"]["status"] == "confirmed"  # by the project owner, 2026-12-24
    assert {
        k: d[k]["status"] for k in ("V3", "V4", "V5", "V6", "V6b", "V7", "V8", "V9")
    } == dict.fromkeys(("V3", "V4", "V5", "V6", "V6b", "V7", "V8", "V9"), "approved")
    assert d["V9"]["excluded"] == {"p07": 985, "p02": 5, "p10": 17}
    assert (
        "not rescaled" in d["V9"]["annotations"] or "no label is rescaled" in d["V9"]["annotations"]
    )
    assert "never primary ground truth" in d["V9"]["sensitivity_only"]
    assert "exclude" in d["V6"]["outcome"] and "preserved" in d["V6"]["annotations"]
    assert d["V7"] == {**d["V7"], "threshold": 0.8, "enforced": False}
    assert d["V8"]["precedence"] == ["severe", "minor", "moderate"]
    assert d["V8"]["mouth_coincident_px"] == prep.MOUTH_COINCIDENT_PX
    assert d["V7"]["threshold"] == COVERAGE_THRESHOLD and crops.COVERAGE_ENFORCED is False


# ----------------------------------------------------------------------------------------------
# T1 exclusion list


def test_t1_exclusion_list_is_valid_and_pinned():
    assert canonical_sha256(EXCLUSIONS) == EXCLUSIONS_SHA256
    keys = validate_exclusions(EXCLUSIONS)
    v9 = {
        (e["participant"], e["image_path"]) for e in EXCLUSIONS["excluded"] if e["decision"] == "V9"
    }
    assert keys == V3_IDS | V5_IDS | V6_IDS | v9 and len(keys) == TOTAL_EXCLUDED == 1025
    by_decision = {e["decision"] for e in EXCLUSIONS["excluded"]}
    assert by_decision == {"V3", "V5", "V6", "V9"}
    # The original 18 entries and their reasons are preserved unchanged, ahead of the V9 entries.
    assert canonical_sha256(EXCLUSIONS["excluded"][:18]) == ORIGINAL_18_ENTRIES_SHA256
    assert {
        (e["participant"], e["image_path"]) for e in EXCLUSIONS["excluded"] if e["decision"] == "V6"
    } == V6_IDS
    # Every excluded ID is a recorded finding in the committed metadata.
    size_flagged = {
        ("p01", p)
        for p, r in PREPROCESSING["per_participant"]["p01"]["flagged_images"].items()
        if any(x.startswith("image_size") for x in r)
    }
    severe = {
        (pid, p)
        for pid, d in LANDMARK_ORDER["flagged"].items()
        for p, s in d.items()
        if s == "severe"
    }
    moderate = {
        (pid, p)
        for pid, d in LANDMARK_ORDER["flagged"].items()
        for p, s in d.items()
        if s == "moderate"
    }
    assert size_flagged == V3_IDS and severe == V5_IDS and moderate == V6_IDS


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.update(excluded=[]), "non-empty"),
        (lambda d: d["excluded"][0].pop("reason"), "lacks"),
        (lambda d: d["excluded"][0].update(decision="V4"), "cannot exclude"),
        (lambda d: d["excluded"][0].update(reason="  "), "empty reason"),
        (lambda d: d["excluded"].append(dict(d["excluded"][0])), "duplicate"),
    ],
)
def test_t1_malformed_exclusion_lists_are_rejected(mutate, message):
    doc = copy.deepcopy(EXCLUSIONS)
    mutate(doc)
    with pytest.raises(ValueError, match=message):
        validate_exclusions(doc)


def test_t1_ids_must_exist_in_the_annotations():
    doc = {
        "excluded": [
            {"participant": "p00", "image_path": "day01/0001.jpg", "decision": "V3", "reason": "x"}
        ]
    }
    assert validate_exclusions(doc, [("p00", "day01/0001.jpg")])
    with pytest.raises(ValueError, match="not in the annotations"):
        validate_exclusions(doc, [("p00", "day01/0002.jpg")])


# ----------------------------------------------------------------------------------------------
# T2 applied at load time only


def synthetic_labels():
    rows = []
    for pid in prep.PARTICIPANTS:
        for i in range(4):
            rows.append(
                {
                    "participant": pid,
                    "image_path": f"day01/{i:04d}.jpg",
                    "gaze_pitch_norm_deg": -10.0 + i,
                    "gaze_yaw_norm_deg": float(i),
                    "integrity_flags": "landmark_order_moderate" if i == 3 else "",
                }
            )
    return pd.DataFrame(rows)


def test_t2_exclusions_apply_in_memory_and_never_touch_labels_csv(tmp_path):
    path = tmp_path / "labels.csv"
    synthetic_labels().to_csv(path, index=False)
    before = path.read_bytes()
    excluded = {("p01", "day01/0000.jpg"), ("p05", "day01/0002.jpg")}
    loaded = load_labels(path, excluded)
    assert path.read_bytes() == before
    assert len(loaded) == 15 * 4 - 2
    keys = set(zip(loaded["participant"], loaded["image_path"], strict=True))
    assert not keys & excluded


def test_t2_real_row_count_after_exclusions():
    total = PREPROCESSING["rows"]
    assert total == 37667
    assert total - len(validate_exclusions(EXCLUSIONS)) == ROWS_USED == 36642
    per = PREPROCESSING["per_participant"]
    assert sum(v["rows"] for v in per.values()) == total


# ----------------------------------------------------------------------------------------------
# T3 folds and the split file


def test_t3_no_excluded_id_in_any_fold():
    labels = synthetic_labels()
    excluded = {("p03", "day01/0001.jpg"), ("p09", "day01/0000.jpg")}
    used = apply_exclusions(labels, excluded)
    for fold in lopo_splits():
        parts = fold_rows(used, fold)
        for part in parts.values():
            assert not set(zip(part["participant"], part["image_path"], strict=True)) & excluded
        assert sum(len(p) for p in parts.values()) == len(used)
        assert set(parts["test"]["participant"]) == set(fold["test"])


def test_t3_split_file_is_unchanged_and_participant_level():
    assert hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest() == SPLIT_FILE_SHA256
    split = json.loads(SPLIT_PATH.read_text())
    prep.check_splits(split["folds"])
    assert split["folds"] == lopo_splits()  # row exclusions cannot change any fold


# ----------------------------------------------------------------------------------------------
# T4 flagged rows stay


def test_t4_flagged_rows_are_kept_and_identifiable():
    labels = synthetic_labels()
    used = apply_exclusions(labels, {("p00", "day01/0000.jpg")})
    flagged = flagged_mask(used)
    assert flagged.sum() == 15  # one flagged row per participant, none dropped
    assert set(used.loc[flagged, "integrity_flags"]) == {"landmark_order_moderate"}
    assert not flagged_mask(used.drop(columns="integrity_flags")).any()


def test_t4_recorded_flag_sets_match_the_decisions():
    flagged = {(pid, p): s for pid, d in LANDMARK_ORDER["flagged"].items() for p, s in d.items()}
    assert {k for k, s in flagged.items() if s == "moderate"} == V6_IDS
    assert {k for k, s in flagged.items() if s == "minor"} == V6B_IDS
    excluded = validate_exclusions(EXCLUSIONS)
    assert excluded >= V6_IDS  # V6: excluded, annotations kept as they are
    assert not (V6B_IDS | {("p13", "day03/0070.jpg")}) & excluded  # V4, V6b kept


# ----------------------------------------------------------------------------------------------
# T5 V8 rule


def face(eye_x=(100, 140, 180, 220), eye_y=100, mouth=((130, 200), (190, 200))):
    lm = [(x, eye_y) for x in eye_x] + list(mouth)
    return np.array([lm], float)


@pytest.mark.parametrize(
    ("landmarks", "expected"),
    [
        (face(), None),
        (face(eye_x=(220, 180, 140, 100), mouth=((190, 200), (130, 200))), None),  # mirrored
        (face(eye_x=(100, 180, 140, 220)), "severe"),  # eye corners out of order
        (face(eye_x=(100, 140, 140, 220)), "severe"),  # equal x: not strictly ordered
        (face(mouth=((130, 90), (190, 200))), "severe"),  # mouth corner above the eyes
        (face(mouth=((130, 100), (190, 200))), "severe"),  # mouth at eye height: not below
        (face(mouth=((190, 200), (130, 200))), "moderate"),  # mouth corners swapped
        (face(mouth=((160, 200), (163, 200))), "minor"),  # 3 px apart: boundary is minor
        (face(mouth=((160, 200), (163.5, 200))), None),  # 3.5 px, same order: no flag
        (face(mouth=((163, 200), (160, 200))), "minor"),  # swapped but coincident: minor wins
        (face(mouth=((160, 200), (160, 211))), "minor"),  # stacked vertically, dx = 0 (p13 #17)
        (face(eye_x=(100, 180, 140, 220), mouth=((160, 200), (160, 200))), "severe"),  # severe wins
    ],
)
def test_t5_landmark_order_rule(landmarks, expected):
    assert landmark_order_severity(landmarks) == [expected]


def test_t5_rule_is_part_of_the_integrity_checks(tmp_path):
    folder = make_participant(tmp_path)
    assert validate_participant_counts(folder) == {"severe": 0, "minor": 0, "moderate": 0}
    path = folder / "p00.txt"
    lines = path.read_text().splitlines()
    parts = lines[2].split()
    parts[11], parts[13] = parts[13], parts[11]  # swap the mouth corners' x (dims 12 and 14)
    lines[2] = " ".join(parts)
    path.write_text("\n".join(lines) + "\n")
    report = prep.validate_participant(folder)
    assert report["landmark_order"]["moderate"] == 1 and not report["passed"]
    assert "landmark_order_moderate" in report["flagged_images"]["day01/0002.jpg"]


def validate_participant_counts(folder):
    return prep.validate_participant(folder)["landmark_order"]


# ----------------------------------------------------------------------------------------------
# T6 regression on the real data (via committed metadata)


def test_t6_committed_landmark_order_report_matches_the_review():
    assert canonical_sha256(LANDMARK_ORDER) == LANDMARK_ORDER_SHA256
    assert LANDMARK_ORDER["counts"] == {"severe": 3, "moderate": 8, "minor": 2}
    flagged = {(pid, p) for pid, d in LANDMARK_ORDER["flagged"].items() for p in d}
    assert flagged == V5_IDS | V6_IDS | V6B_IDS


@pytest.mark.parametrize(
    ("record_name", "key"),
    [
        ("mpiifacegaze_v6b_p13_day10_0125.json", ("p13", "day10/0125.jpg")),
        ("mpiifacegaze_v6b_p12_day05_0356.json", ("p12", "day05/0356.jpg")),
    ],
)
def test_v6b_investigations_change_no_decision(record_name, key):
    """2026-12-23 V6b investigations: genuine defects, read-only, nothing excluded."""
    record = load_json(META / "verification" / record_name)
    image = record["image"]
    assert (image["participant"], image["image_path"]) == key
    assert LANDMARK_ORDER["flagged"][key[0]][key[1]] == "minor"
    assert record["flag"] == "landmark_order_minor"
    assert record["landmark_checks"]["v8_severity_reproduced"] == "minor"
    assert record["read_only"]["raw_files_modified"] == 0
    assert key in V6B_IDS and key not in validate_exclusions(EXCLUSIONS)  # not silently removed
    assert DECISIONS["decisions"]["V6b"]["status"] == "approved"


def test_v6b_p13_day10_0125_owner_decision_is_keep():
    record = load_json(META / "verification" / "mpiifacegaze_v6b_p13_day10_0125.json")
    assert record["image"]["sheet_tile"] == 17
    assert record["decision"]["outcome"].startswith("KEEP")
    assert not V6B_IDS & validate_exclusions(EXCLUSIONS)  # the KEEP decision excluded nothing
    assert len(validate_exclusions(EXCLUSIONS)) == TOTAL_EXCLUDED  # 18 + V9 only


def test_v6b_keep_decisions_are_signed_off_for_both_images():
    """2026-12-23: the owner kept both V6b images; the exclusion list is unchanged."""
    doc = (REPO_ROOT / "documentation" / "MPIIFACEGAZE_REVIEW_DECISIONS.md").read_text()
    for pid, image in sorted(V6B_IDS):
        row = f"| V6b ({pid} {image.removesuffix('.jpg')}) | Reconfirmed"
        assert row in doc and f"**{pid} {image.removesuffix('.jpg')}: KEEP**" in doc
    assert not V6B_IDS & validate_exclusions(EXCLUSIONS)
    assert len(validate_exclusions(EXCLUSIONS)) == TOTAL_EXCLUDED  # 18 + V9 only


# ----------------------------------------------------------------------------------------------
# V9: O1 off-screen gaze targets (2026-12-23)


def v9_entries():
    return [e for e in EXCLUSIONS["excluded"] if e["decision"] == "V9"]


def test_v9_exclusions_match_the_approved_decision():
    entries = v9_entries()
    keys = {(e["participant"], e["image_path"]) for e in entries}
    assert len(entries) == len(keys) == V9_COUNT
    p07 = {k for k in keys if k[0] == "p07"}
    by_day = {}
    for _, image in p07:
        by_day[image[:5]] = by_day.get(image[:5], 0) + 1
    assert by_day == V9_P07_DAYS and sum(by_day.values()) == 985
    assert {k for k in keys if k[0] == "p02"} == V9_P02_IDS
    assert {k for k in keys if k[0] == "p10"} == V9_P10_IDS and len(V9_P10_IDS) == 17
    assert not keys & (V3_IDS | V5_IDS | V6_IDS | V6B_IDS)
    # The excluded p07 days are exactly the days with off-screen targets in the O1 record.
    record = load_json(META / "verification" / "mpiifacegaze_offscreen_targets.json")
    assert set(record["per_participant"]["p07"]["off_screen_by_day"]) == set(V9_P07_DAYS)
    assert record["totals"]["participants"] == {"p02": 5, "p07": 228, "p10": 10}
    for e in entries:
        assert e["reason"].startswith("O1:") and "not rescaled" in e["reason"]
    assert all(
        "sensitivity-analysis hypothesis only" in e["reason"]
        for e in entries
        if e["participant"] == "p07"
    )


def test_v9_p07_keeps_its_clean_days_and_every_fold_stays_usable():
    rows = {p: v["rows"] for p, v in PREPROCESSING["per_participant"].items()}
    excluded = validate_exclusions(EXCLUSIONS)
    used = {p: n - sum(k[0] == p for k in excluded) for p, n in rows.items()}
    assert rows["p07"] == 2843 and rows["p07"] - 985 == 1858  # images on clean p07 days
    assert used["p07"] == 1857  # V5 already excludes p07 day18/0124, on a clean day
    assert used["p02"] == 2916 - 5 and used["p10"] == 2194 - 17 - 1  # V5 p10 day08/0058
    assert sum(used.values()) == ROWS_USED
    split = json.loads(SPLIT_PATH.read_text())
    for fold in split["folds"]:
        parts = {k: sum(used[p] for p in fold[k]) for k in ("train", "validation", "test")}
        assert parts["test"] >= 1000 and parts["validation"] >= 1000 and parts["train"] >= 25000
        assert sum(parts.values()) == ROWS_USED
    assert any(fold["test"] == ["p07"] for fold in split["folds"])


def test_v9_is_signed_off_in_the_decision_document():
    doc = (REPO_ROOT / "documentation" / "MPIIFACEGAZE_REVIEW_DECISIONS.md").read_text()
    assert "| V9 (O1 off-screen gaze targets) | Approved" in doc
    assert "1,025" in doc and "36,642" in doc
    assert "sensitivity-analysis hypothesis" in doc


@pytest.mark.skipif(
    os.environ.get("MBA_REAL_DATA_TESTS") != "1",
    reason="reads the real annotation files; set MBA_REAL_DATA_TESTS=1",
)
def test_v9_ids_reproduce_from_the_raw_annotations():
    raw = data_dir() / prep.RAW_SUBDIR
    before = {p: p.stat().st_mtime_ns for p in raw.glob("p*/p*.txt")}
    keys = {(e["participant"], e["image_path"]) for e in v9_entries()}
    p07 = prep.read_annotations(raw / "p07" / "p07.txt").image_path
    assert {k for k in keys if k[0] == "p07"} == {("p07", p) for p in p07 if p[:5] in V9_P07_DAYS}
    p02 = [
        p
        for p in prep.read_annotations(raw / "p02" / "p02.txt").image_path
        if p.startswith("day21/")
    ]
    assert {("p02", p) for p in p02[:5]} == V9_P02_IDS
    p10 = [
        p
        for p in prep.read_annotations(raw / "p10" / "p10.txt").image_path
        if p.startswith("day05/")
    ]
    assert {("p10", p) for p in p10[:17]} == V9_P10_IDS
    assert {p: p.stat().st_mtime_ns for p in raw.glob("p*/p*.txt")} == before


@pytest.mark.skipif(
    os.environ.get("MBA_REAL_DATA_TESTS") != "1",
    reason="reads the real annotation files; set MBA_REAL_DATA_TESTS=1",
)
def test_t6_rule_reproduces_the_report_from_the_raw_annotations():
    raw = data_dir() / prep.RAW_SUBDIR
    before = {p: p.stat().st_mtime_ns for p in raw.glob("p*/p*.txt")}
    report = prep.landmark_order_report(raw)
    assert {p: p.stat().st_mtime_ns for p in raw.glob("p*/p*.txt")} == before
    assert report["flagged"] == LANDMARK_ORDER["flagged"]
    assert report["counts"] == LANDMARK_ORDER["counts"]


# ----------------------------------------------------------------------------------------------
# T7 coverage


def shift_warp(x0, y0):
    return np.array([[1.0, 0, -x0], [0, 1.0, -y0], [0, 0, 1.0]])


def test_t7_crop_inside_content_is_fully_covered():
    image = np.full((720, 1280, 3), 120, np.uint8)
    assert crop_coverage(image, shift_warp(500, 300), CANDIDATE_PARAMS) == 1.0


def test_t7_half_plane():
    image = np.zeros((720, 1280, 3), np.uint8)
    image[:, :640] = 120
    cov = crop_coverage(image, shift_warp(640 - 112, 300), CANDIDATE_PARAMS)
    assert cov == pytest.approx(0.5, abs=1 / 224)


def test_t7_dark_face_counts_as_content():
    # Regression for the v1 coverage bug: a dark but non-zero face is content, not blackout.
    image = np.zeros((720, 1280, 3), np.uint8)
    image[200:600, 400:900] = 3
    assert crop_coverage(image, shift_warp(500, 300), CANDIDATE_PARAMS) == 1.0


def test_t7_isolated_jpeg_noise_in_the_blackout_is_ignored():
    rng = np.random.default_rng(0)
    image = np.zeros((720, 1280), np.uint8)
    image[200:600, 400:900] = 90
    ys, xs = rng.integers(0, 720, 300), rng.integers(0, 1280, 300)
    image[ys, xs] = rng.integers(1, 6, 300)
    mask = content_mask(image)
    rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
    assert (rows[0], rows[-1], cols[0], cols[-1]) == (200, 599, 400, 899)


def test_t7_boundary_exactly_0_8_passes():
    assert coverage_passes(0.8)
    assert coverage_passes(1.0)
    assert not coverage_passes(float(np.nextafter(0.8, 0.0)))


def test_t7_coverage_is_report_only(tmp_path):
    folder = make_participant(tmp_path, n=6)
    for p in sorted(folder.glob("day*/*.jpg"))[:3]:  # make half the images mostly blacked out
        img = np.zeros((720, 1280, 3), np.uint8)
        img[:, :200] = 90
        cv2.imwrite(str(p), img)
    out = tmp_path / "out" / "p00.npz"
    summary = write_participant_crops(folder, out, confirmed(), set())
    data = np.load(out)
    assert summary["rows"] == 6 and len(data["crops"]) == 6  # nothing dropped
    assert summary["coverage_below_threshold"] == int((data["coverage"] < 0.8).sum()) >= 1
    assert summary["coverage_enforced"] is False


# ----------------------------------------------------------------------------------------------
# T8 settings pinned; generation gated; deterministic crops


def test_t8_v1_settings_are_pinned():
    v1 = DECISIONS["decisions"]["V1"]
    assert canonical_sha256(v1) == V1_SHA256
    params, undistort = crops.approved_params(DECISIONS)
    assert params == CANDIDATE_PARAMS and undistort is prep.CANDIDATE_UNDISTORT is False


def test_t8_recorded_decisions_pass_the_gate():
    """V1 approved and V2 confirmed (2026-12-24): the gate is open; generation is a separate,
    explicit run."""
    assert crop_generation_allowed(DECISIONS) == (True, [])


def test_t8_generation_still_refuses_a_provisional_v1(tmp_path):
    d = copy.deepcopy(DECISIONS)
    d["decisions"]["V1"]["status"] = "provisionally_approved"
    allowed, reasons = crop_generation_allowed(d)
    assert not allowed and reasons == [
        "V1 (normalisation settings) is not signed off (status 'provisionally_approved')",
    ]
    folder = make_participant(tmp_path, n=2)
    with pytest.raises(CropGenerationRefused, match="V1"):
        write_participant_crops(folder, tmp_path / "p00.npz", d, set())
    assert not (tmp_path / "p00.npz").exists()


@pytest.mark.parametrize("status", ["pending", "rejected", "approved"])
def test_t8_v2_must_be_confirmed_exactly(status):
    d = copy.deepcopy(DECISIONS)
    d["decisions"]["V2"]["status"] = status
    assert not crop_generation_allowed(d)[0]


@pytest.mark.parametrize("status", ["provisionally_approved", "pending", "rejected"])
def test_t8_v1_must_be_signed_off(status):
    """Production gate (2026-12-24): a provisional V1 no longer allows crops or training."""
    d = confirmed()
    assert crop_generation_allowed(d) == (True, [])
    d["decisions"]["V1"]["status"] = status
    assert crop_generation_allowed(d) == (
        False,
        [f"V1 (normalisation settings) is not signed off (status {status!r})"],
    )


def test_t8_crops_are_deterministic(tmp_path):
    folder = make_participant(tmp_path / "src", n=3)
    a, b = tmp_path / "a" / "p00.npz", tmp_path / "b" / "p00.npz"
    write_participant_crops(folder, a, confirmed(), set())
    write_participant_crops(folder, b, confirmed(), set())
    da, db = np.load(a), np.load(b)
    assert all(np.array_equal(da[k], db[k]) for k in da.files)


# ----------------------------------------------------------------------------------------------
# T9 undistortion consistency


def test_t9_undistorted_image_and_points_agree_with_the_warp():
    fc = np.array([230.0, 140.0, 520.0])  # off-axis, where distortion is several pixels
    r = normalization_rotation(np.zeros((1, 3)), fc[None])[0]
    w = warp_matrix(r, fc, CAMERA, CANDIDATE_PARAMS)
    distorted, _ = cv2.projectPoints(fc[None], np.zeros(3), np.zeros(3), CAMERA, DIST)
    dx, dy = distorted.ravel()
    image = np.zeros((720, 1280, 3), np.uint8)
    cv2.circle(image, (int(round(dx)), int(round(dy))), 4, (255, 255, 255), -1)

    def centroid(crop):
        ys, xs = np.nonzero(crop[..., 0] > 100)
        return np.array([xs.mean(), ys.mean()])

    fixed = warp_face(image, w, CANDIDATE_PARAMS, CAMERA, DIST.ravel(), undistort=True)
    plain = warp_face(image, w, CANDIDATE_PARAMS)
    centre = np.array([111.5, 111.5])
    assert np.linalg.norm(centroid(fixed) - centre) < 1.5  # fc lands at the crop centre
    assert np.linalg.norm(centroid(plain) - centre) > 3.0  # without undistortion it does not
    point = undistort_points([[dx, dy]], CAMERA, DIST.ravel())
    warped = cv2.perspectiveTransform(point.reshape(1, 1, 2), w).ravel()
    assert np.linalg.norm(warped - centroid(fixed)) < 1.5  # points follow the same correction


# ----------------------------------------------------------------------------------------------
# T10 crop writer end to end


def test_t10_writer_layout_and_exclusions(tmp_path):
    folder = make_participant(tmp_path / "src", n=8)
    before = digest(folder)
    out = tmp_path / "processed" / "p00.npz"
    excluded = {("p00", "day01/0001.jpg"), ("p00", "day02/0006.jpg"), ("p99", "day01/0001.jpg")}
    summary = write_participant_crops(folder, out, confirmed(), excluded, chunk=3)
    assert digest(folder) == before  # raw files untouched
    data = np.load(out)
    assert set(data.files) == {
        "crops",
        "gaze_pitch_yaw_deg",
        "head_rvec_norm",
        "coverage",
        "image_path",
        "integrity_flags",
    }
    assert data["crops"].shape == (6, 224, 224, 3) and data["crops"].dtype == np.uint8
    assert data["gaze_pitch_yaw_deg"].shape == (6, 2) and data["head_rvec_norm"].shape == (6, 3)
    assert "day01/0001.jpg" not in data["image_path"] and "day02/0006.jpg" not in data["image_path"]
    assert summary == {**summary, "rows": 6, "excluded": 2}
    labels = prep.participant_labels(folder)
    keep = ~labels["image_path"].isin(["day01/0001.jpg", "day02/0006.jpg"])
    assert np.allclose(
        data["gaze_pitch_yaw_deg"],
        labels.loc[keep, ["gaze_pitch_norm_deg", "gaze_yaw_norm_deg"]],
        atol=1e-4,
    )
    assert not list(out.parent.glob("*.partial")) and not list(out.parent.glob("tmp*"))


def test_t10_writer_memory_does_not_grow_with_the_number_of_images(tmp_path):
    def peak(n):
        folder = make_participant(tmp_path / f"src{n}", n=n)
        tracemalloc.start()
        write_participant_crops(folder, tmp_path / f"o{n}" / "p00.npz", confirmed(), set(), chunk=4)
        _, top = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return top

    small, large = peak(6), peak(30)
    # 24 more crops would add 24 * 224 * 224 * 3 bytes (3.6 MB) if they were held in memory.
    assert large - small < 1_500_000


# ----------------------------------------------------------------------------------------------
# V8 preprocessing rerun (2026-12-21)


def test_rerun_record_matches_the_reviewed_flags_and_frozen_split():
    c = RERUN["checks"]
    assert c["gaze_and_all_non_flag_columns_identical"] is True
    assert c["previous_flags_preserved"] is True
    assert (
        c["rows_with_changed_flags"] == 13 and c["landmark_order_flags_match_reviewed_13"] is True
    )
    assert c["flagged_rows_before_after"] == [8, 21] and c["raw_files_modified"] == 0
    assert c["split_sha256"] == SPLIT_FILE_SHA256 and c["split_sha256_unchanged"] is True
    flagged = {
        tuple(k.split("/", 1)): v.removeprefix("landmark_order_")
        for k, v in RERUN["landmark_order_flagged"].items()
    }
    assert flagged == {
        (pid, p): s for pid, d in LANDMARK_ORDER["flagged"].items() for p, s in d.items()
    }
    assert PREPROCESSING["rows"] == RERUN["labels_csv"]["rows"] == 37667
    assert PREPROCESSING["flagged_rows"] == 21


def test_split_file_is_never_rewritten(tmp_path):
    path = tmp_path / "split.json"
    split = prep.split_document({p: 1 for p in prep.PARTICIPANTS})
    assert prep.write_split_once(path, split)
    before, mtime = path.read_bytes(), path.stat().st_mtime_ns
    assert prep.write_split_once(path, split)  # identical: left as it is
    assert path.read_bytes() == before and path.stat().st_mtime_ns == mtime
    changed = {**split, "folds": split["folds"][::-1]}
    assert not prep.write_split_once(path, changed)  # different: refused, not overwritten
    assert path.read_bytes() == before


# ----------------------------------------------------------------------------------------------
# V2 human visual review (2026-12-24)

V2_REVIEW = load_json(META / "verification" / "mpiifacegaze_v2_review.json")
V1_SIGNOFF = load_json(META / "verification" / "mpiifacegaze_v1_signoff.json")


def test_v2_review_is_recorded_by_the_owner():
    v2 = DECISIONS["decisions"]["V2"]
    assert v2["status"] == "confirmed" and v2["result"] == "visual review passed"
    assert v2["reviewed_by"] == V2_REVIEW["reviewer"] == "project owner"
    assert v2["reviewed"] == V2_REVIEW["review_date"] == "2026-12-24"
    assert v2["evidence"] == "data/metadata/verification/mpiifacegaze_v2_review.json"
    assert V2_REVIEW["decision"] == "V2" and V2_REVIEW["result"] == "passed"
    assert V2_REVIEW["scope"]["participants"] == list(prep.PARTICIPANTS)
    expected = {f"{p}_{k}.png" for p in prep.PARTICIPANTS for k in ("original", "normalized")}
    assert set(V2_REVIEW["sheets_sha256"]) == expected and V2_REVIEW["scope"]["sheets"] == 30


def test_v2_dark_tiles_are_not_counted_as_passed():
    recon = V2_REVIEW["dark_tile_reconciliation"]
    tiles = recon["tiles"]
    assert len(tiles) == 15 and recon["contradictions_found"] == 0
    assert recon["counts"] == {"yes": 4, "vertical_only": 4, "no": 7}
    no = {(t["participant"], t["tile"]) for t in tiles if t["judgeable_as_shown"] == "no"}
    assert no == {
        ("p06", 4), ("p06", 17), ("p06", 18), ("p07", 12), ("p10", 19), ("p11", 2), ("p13", 9),
    }  # fmt: skip
    assert "not assessed" in V2_REVIEW["evidence_basis"]
    assert "could not be judged" in DECISIONS["decisions"]["V2"]["limitations"]


def test_v2_review_applies_to_the_recorded_v1_settings():
    """V2 was reviewed on sheets made with these settings; a V1 change needs a new V2 review."""
    reviewed = V2_REVIEW["reviewed_normalisation"]
    v1 = DECISIONS["decisions"]["V1"]
    assert reviewed["params"] == v1["params"] and reviewed["undistort"] == v1["undistort"]
    # The V2 record keeps the hash of the (provisional) V1 entry it was reviewed against. The
    # V1 sign-off changed the entry's status and fields, not its settings.
    assert reviewed["v1_canonical_sha256"] == V1_SHA256_AT_V2_REVIEW != V1_SHA256
    assert V1_SIGNOFF["supersedes"]["v1_canonical_sha256"] == V1_SHA256_AT_V2_REVIEW


@pytest.mark.skipif(
    os.environ.get("MBA_REAL_DATA_TESTS") != "1",
    reason="reads the review sheets; set MBA_REAL_DATA_TESTS=1",
)
def test_real_review_sheets_are_the_ones_recorded():
    folder = data_dir() / "interim" / "eye" / "mpiifacegaze" / "visual_check"
    for name, digest in V2_REVIEW["sheets_sha256"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name
    index = load_json(folder / "index.json")
    for t in V2_REVIEW["dark_tile_reconciliation"]["tiles"]:  # tile numbers -> sampled images
        assert index["participants"][t["participant"]]["images"][t["tile"] - 1] == t["image"]


# ----------------------------------------------------------------------------------------------
# V1 sign-off (2026-12-24)


def test_v1_is_approved_with_unchanged_settings_and_recorded_deviations():
    v1 = DECISIONS["decisions"]["V1"]
    assert v1["status"] == "approved" and v1["approved_by"] == "project owner"
    assert v1["approved"] == V1_SIGNOFF["approval_date"] == "2026-12-24"
    assert v1["params"] == {"focal_px": 960.0, "distance_mm": 600.0, "size_px": 224}
    assert v1["undistort"] is False
    assert v1["evidence"] == "data/metadata/verification/mpiifacegaze_v1_signoff.json"
    assert len(v1["deviations"]) == 3 and v1["deviations"] == V1_SIGNOFF["deviations"]
    assert set(v1["uncertainties"]) == {"focal_px", "distance_mm", "size_px", "undistort"}
    assert v1["uncertainties"] == V1_SIGNOFF["uncertainties"]


def test_v1_signoff_record_matches_the_decision():
    rec = V1_SIGNOFF
    v1 = DECISIONS["decisions"]["V1"]
    assert rec["decision"] == "V1" and rec["result"] == "approved"
    assert rec["settings"] == {"params": v1["params"], "undistort": v1["undistort"]}
    assert rec["v1_canonical_sha256"] == canonical_sha256(v1) == V1_SHA256
    assert rec["supersedes"]["status"] == "provisionally_approved"
    assert rec["sources"] and rec["owner_statement"].startswith("I approve V1")
    assert crops.approved_params(DECISIONS) == (CANDIDATE_PARAMS, False)
