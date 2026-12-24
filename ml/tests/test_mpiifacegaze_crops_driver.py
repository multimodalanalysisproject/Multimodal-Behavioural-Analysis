"""The --all crop driver (mpiifacegaze_crops.generate_all / main): synthetic participants only.

The real-data test runs only with MBA_REAL_DATA_TESTS=1 and only as a dry run (writes nothing).
"""

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from mba_ml.data.verify import data_dir
from mba_ml.features.eye import mpiifacegaze_crops as crops
from mba_ml.features.eye.mpiifacegaze_crops import (
    DECISIONS_PATH,
    EXCLUSIONS_PATH,
    META_NAME,
    CropGenerationRefused,
    CropPlanError,
    canonical_sha256,
    generate_all,
    load_json,
    main,
    npz_array_info,
)
from mba_ml.features.eye.mpiifacegaze_prep import PARTICIPANTS, RAW_SUBDIR, SPLIT_PATH

_spec = importlib.util.spec_from_file_location(
    "mpii_prep_test_helpers_driver", Path(__file__).with_name("test_mpiifacegaze_prep.py")
)
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)
make_participant = _helpers.make_participant

DECISIONS = load_json(DECISIONS_PATH)
PIDS = ("p00", "p01", "p02")
N = 5  # images per synthetic participant
EXCLUDED = [("p00", "day01/0001.jpg", "V3"), ("p02", "day01/0004.jpg", "V9")]
EXPECTED = len(PIDS) * N - len(EXCLUDED)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2))
    return path


def decisions_with(tmp_path, v1="approved", v2="confirmed", name="decisions.json"):
    d = copy.deepcopy(DECISIONS)
    d["decisions"]["V1"]["status"] = v1
    d["decisions"]["V2"]["status"] = v2
    return write_json(tmp_path / name, d)


@pytest.fixture
def setup(tmp_path):
    raw = tmp_path / "raw"
    for k, pid in enumerate(PIDS):
        make_participant(raw, pid=pid, n=N, seed=k)
    exclusions = write_json(
        tmp_path / "exclusions.json",
        {
            "dataset": "synthetic",
            "excluded": [
                {"participant": p, "image_path": i, "decision": d, "reason": "synthetic"}
                for p, i, d in EXCLUDED
            ],
        },
    )
    split = write_json(tmp_path / "split.json", {"participants": list(PIDS), "folds": []})
    return {
        "raw": raw,
        "out": tmp_path / "out" / "crops",
        "decisions": decisions_with(tmp_path),
        "exclusions": exclusions,
        "split": split,
        "tmp": tmp_path,
    }


def run(s, **kw):
    args = {
        "decisions_path": s["decisions"],
        "exclusions_path": s["exclusions"],
        "split_path": s["split"],
        "participants": PIDS,
        "expected_rows": EXPECTED,
    } | kw
    return generate_all(s["raw"], s["out"], **args)


def raw_digest(raw):
    return {str(p): sha256(p) for p in sorted(Path(raw).rglob("*")) if p.is_file()}


# ----------------------------------------------------------------------------------------------
# Gates


def test_a_provisional_v1_refuses_at_once_and_reads_nothing(setup, monkeypatch):
    monkeypatch.setattr(crops, "plan_crops", lambda *a, **k: pytest.fail("planned"))
    provisional = decisions_with(setup["tmp"], "provisionally_approved", "confirmed", "d1.json")
    with pytest.raises(CropGenerationRefused) as e:
        run(setup, decisions_path=provisional)
    assert "V1" in str(e.value) and "V2" not in str(e.value)
    assert not setup["out"].parent.exists()


@pytest.mark.parametrize(
    ("v1", "v2", "blocked"),
    [
        ("provisionally_approved", "confirmed", "V1"),  # the provisional approval is not enough
        ("approved", "pending", "V2"),
        ("approved", "approved", "V2"),  # V2 must be exactly "confirmed"
        ("pending", "pending", "V1"),
    ],
)
def test_both_approvals_are_required(setup, v1, v2, blocked):
    with pytest.raises(CropGenerationRefused, match=blocked):
        run(setup, decisions_path=decisions_with(setup["tmp"], v1, v2, "d2.json"))
    assert not setup["out"].parent.exists()


def test_dry_run_reports_the_plan_and_creates_nothing(setup):
    before = raw_digest(setup["raw"])
    report = run(setup, decisions_path=DECISIONS_PATH, dry_run=True)
    assert report["dry_run"] is True and report["allowed"] is True  # V1 approved 2026-12-24
    assert report["refusal_reasons"] == []
    assert report["totals"] == {"annotated": 3 * N, "excluded": 2, "rows": EXPECTED}
    assert report["participants"]["p00"] == {"annotated": N, "excluded": 1, "rows": N - 1}
    assert report["estimated_bytes"] == EXPECTED * 224 * 224 * 3
    assert not setup["out"].parent.exists()
    assert raw_digest(setup["raw"]) == before


def test_dry_run_on_allowed_decisions_writes_nothing(setup):
    report = run(setup, dry_run=True)
    assert report["allowed"] is True and report["refusal_reasons"] == []
    assert not setup["out"].parent.exists()


# ----------------------------------------------------------------------------------------------
# Writing


def test_full_run_writes_every_participant_and_the_metadata(setup):
    before = raw_digest(setup["raw"])
    result = run(setup)
    out = setup["out"]
    assert result["written"] is True
    assert sorted(p.name for p in out.iterdir()) == sorted([*(f"{p}.npz" for p in PIDS), META_NAME])
    assert raw_digest(setup["raw"]) == before  # sources never written

    total = 0
    for pid in PIDS:
        data = np.load(out / f"{pid}.npz")
        n = len(data["crops"])
        total += n
        assert data["crops"].shape == (n, 224, 224, 3) and data["crops"].dtype == np.uint8
        kept = set(data["image_path"])
        for p, image, _ in EXCLUDED:
            if p == pid:
                assert image not in kept
    assert total == EXPECTED

    meta = json.loads((out / META_NAME).read_text())
    decisions = load_json(setup["decisions"])
    exclusions = load_json(setup["exclusions"])
    assert meta["preprocessing_version"] == crops.PREPROCESSING_VERSION
    assert meta["decisions"]["canonical_sha256"] == canonical_sha256(decisions)
    assert meta["decisions"]["v1_canonical_sha256"] == canonical_sha256(
        decisions["decisions"]["V1"]
    )
    assert meta["decisions"]["file_sha256"] == sha256(setup["decisions"])
    assert (meta["decisions"]["v1_status"], meta["decisions"]["v2_status"]) == (
        "approved",
        "confirmed",
    )
    assert meta["exclusions"]["canonical_sha256"] == canonical_sha256(exclusions)
    assert meta["exclusions"]["ids"] == 2 and meta["exclusions"]["by_decision"] == {
        "V3": 1,
        "V9": 1,
    }
    assert meta["split"]["sha256"] == sha256(setup["split"])
    assert (
        meta["normalisation"]["focal_px"],
        meta["normalisation"]["distance_mm"],
        meta["normalisation"]["size_px"],
        meta["normalisation"]["undistort"],
    ) == (960.0, 600.0, 224, False)
    assert meta["arrays"]["crops"] == {"dtype": "uint8", "shape": ["rows", 224, 224, 3]}
    assert meta["arrays"]["gaze_pitch_yaw_deg"] == {"dtype": "float32", "shape": ["rows", 2]}
    assert meta["totals"] == {
        "annotated": 3 * N,
        "excluded": 2,
        "rows": EXPECTED,
        "expected_rows": EXPECTED,
    }
    for pid in PIDS:
        entry = meta["participants"][pid]
        assert entry["sha256"] == sha256(out / f"{pid}.npz")
        assert entry["arrays"] == npz_array_info(out / f"{pid}.npz")
        assert entry["arrays"]["crops"]["shape"] == [entry["rows"], 224, 224, 3]
        assert meta["raw"]["annotation_sha256"][pid] == sha256(setup["raw"] / pid / f"{pid}.txt")
    assert set(meta["code"]) == {"commit", "dirty"}


def test_written_set_is_readable_by_the_training_loader(setup):
    from mba_ml.training.gaze_data import GazeCropDataset

    run(setup)
    exclusions = crops.excluded_ids(load_json(setup["exclusions"]))
    ds = GazeCropDataset(setup["out"], list(PIDS), exclusions)
    assert len(ds) == EXPECTED and ds.excluded_dropped == 0  # already left out of the files


def test_expected_total_mismatch_stops_before_writing(setup):
    with pytest.raises(CropPlanError, match="expected"):
        run(setup, expected_rows=EXPECTED + 1)
    assert not setup["out"].parent.exists()


def test_exclusion_for_a_missing_image_stops_before_writing(setup):
    doc = load_json(setup["exclusions"])
    doc["excluded"].append(
        {"participant": "p01", "image_path": "day09/9999.jpg", "decision": "V9", "reason": "x"}
    )
    write_json(setup["exclusions"], doc)
    with pytest.raises(ValueError, match="not in the annotations"):
        run(setup)
    assert not setup["out"].parent.exists()


def test_split_must_list_every_participant(setup):
    write_json(setup["split"], {"participants": ["p00", "p01"], "folds": []})
    with pytest.raises(CropPlanError, match="participant"):
        run(setup)


def test_existing_outputs_are_not_overwritten_without_permission(setup):
    run(setup)
    first = sha256(setup["out"] / META_NAME)
    with pytest.raises(CropPlanError, match="outputs exist"):
        run(setup)
    assert sha256(setup["out"] / META_NAME) == first
    assert run(setup, overwrite=True)["written"] is True


def test_no_metadata_when_a_participant_fails(setup, monkeypatch):
    real = crops.write_participant_crops
    calls = []

    def flaky(folder, *a, **k):
        calls.append(folder.name)
        if folder.name == "p01":
            raise OSError("disk full")
        return real(folder, *a, **k)

    monkeypatch.setattr(crops, "write_participant_crops", flaky)
    with pytest.raises(OSError):
        run(setup)
    assert calls == ["p00", "p01"]
    assert not (setup["out"] / META_NAME).exists()  # an incomplete set is never described


# ----------------------------------------------------------------------------------------------
# Command line


def cli(setup, *extra, decisions=None):
    return main(
        [
            "--all",
            "--raw-dir",
            str(setup["raw"]),
            "--output-dir",
            str(setup["out"]),
            "--decisions",
            str(decisions or setup["decisions"]),
            "--exclusions",
            str(setup["exclusions"]),
            "--split",
            str(setup["split"]),
            "--participants",
            *PIDS,
            "--expected-rows",
            str(EXPECTED),
            *extra,
        ]
    )


def test_cli_requires_all(capsys):
    with pytest.raises(SystemExit) as e:
        main([])
    assert e.value.code == 2


def test_cli_exit_codes(setup, capsys):
    provisional = decisions_with(setup["tmp"], "provisionally_approved", "confirmed", "d3.json")
    assert cli(setup, "--dry-run", decisions=provisional) == 3  # plan printed, gate closed
    assert json.loads(capsys.readouterr().out)["totals"]["rows"] == EXPECTED
    assert cli(setup, decisions=provisional) == 3
    assert not setup["out"].parent.exists()
    assert cli(setup, "--dry-run", decisions=DECISIONS_PATH) == 0  # recorded: gate open
    assert not setup["out"].parent.exists()
    assert cli(setup, "--dry-run") == 0
    assert not setup["out"].parent.exists()
    assert cli(setup) == 0 and (setup["out"] / META_NAME).is_file()
    assert cli(setup) == 2  # outputs exist


# ----------------------------------------------------------------------------------------------
# Real data: dry run only


@pytest.mark.skipif(
    os.environ.get("MBA_REAL_DATA_TESTS") != "1",
    reason="reads the real annotation files; set MBA_REAL_DATA_TESTS=1",
)
def test_real_dry_run_plans_36642_crops_and_writes_nothing(tmp_path):
    out = tmp_path / "crops"
    report = generate_all(data_dir() / RAW_SUBDIR, out, DECISIONS_PATH, EXCLUSIONS_PATH, SPLIT_PATH,
                          dry_run=True)  # fmt: skip
    assert report["totals"] == {"annotated": 37667, "excluded": 1025, "rows": 36642}
    assert report["exclusions_recorded"] == 1025 and report["allowed"] is True
    assert report["participants"]["p07"]["rows"] == 1857
    assert set(report["participants"]) == set(PARTICIPANTS)
    assert not out.exists()
