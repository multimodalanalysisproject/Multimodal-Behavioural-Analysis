"""Compatibility smoke test: the real LOPO trainer's output passes the real registration checks.

Phase 4 Task 6a. `registration_evidence` was written against synthetic run folders shaped like
`train_gaze.run_lopo` output. Here the actual trainer (`run_lopo`, the real ResNet-18 builder,
the real crop loader and checkpoint writer) runs on tiny synthetic crops, and every
registration check is run on what it wrote. A mismatch between the two would otherwise only
show up after the production run (about 1-2 days).

This is NOT scientific training:
- the crops are random 224x224 images in the writer's layout, in a temporary folder; no
  MPIIFaceGaze file and no production crop is read;
- 4 synthetic participants, 6 images each, 1 epoch, 1 seed, no pretrained weights, CPU;
- the test-only config differs from the approved one (epochs, seeds, batch size, split path);
  the approved YAML is not read or changed;
- nothing is registered or activated; the production registry is checked to be unchanged.

Read-only production inputs: the decisions file (V1 values and gate) and the exclusions file.
"""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from mba_ml.data.verify import REPO_ROOT
from mba_ml.features.eye.mpiifacegaze_crops import (
    DECISIONS_PATH,
    _npy_bytes,
    approved_params,
    canonical_sha256,
    load_json,
)
from mba_ml.features.eye.mpiifacegaze_prep import lopo_splits
from mba_ml.inference import registry as reg
from mba_ml.inference.registry import REGISTRY_DIR, registration_evidence
from mba_ml.training.train_gaze import GazeTrainConfig, run_lopo

PARTICIPANTS = ["p00", "p01", "p02", "p03"]  # the minimum for LOPO with 2 validation people
N_IMAGES = 6
SEED = 13
DIRTY_CHECK = "run made from committed code"


def _digest(root: Path) -> dict:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def write_crops(crops_dir: Path, size: int) -> None:
    """Participant files in the crop writer's layout, plus a preprocess_meta.json carrying the
    approved V1 normalisation and V1 hash, exactly the keys the production meta has."""
    crops_dir.mkdir()
    for k, pid in enumerate(PARTICIPANTS):
        rng = np.random.default_rng(k)
        crops = rng.integers(0, 256, (N_IMAGES, size, size, 3), dtype=np.uint8)
        arrays = {
            "gaze_pitch_yaw_deg": rng.uniform(-20, 20, (N_IMAGES, 2)).astype(np.float32),
            "head_rvec_norm": np.zeros((N_IMAGES, 3), np.float32),
            "coverage": np.ones(N_IMAGES, np.float32),
            # "smoke" days do not exist in MPIIFaceGaze, so no exclusion can match
            "image_path": np.array([f"smoke/{j:04d}.jpg" for j in range(N_IMAGES)]),
            "integrity_flags": np.array([""] * N_IMAGES),
        }
        with zipfile.ZipFile(crops_dir / f"{pid}.npz", "w") as z:
            z.writestr("crops.npy", _npy_bytes(crops))
            for name, arr in arrays.items():
                z.writestr(f"{name}.npy", _npy_bytes(arr))
    decisions = load_json(DECISIONS_PATH)
    params, undistort = approved_params(decisions)
    meta = {
        "note": "SYNTHETIC smoke-test crops, not MPIIFaceGaze",
        "decisions": {"v1_canonical_sha256": canonical_sha256(decisions["decisions"]["V1"])},
        "normalisation": {
            "focal_px": params.focal_px,
            "distance_mm": params.distance_mm,
            "size_px": params.size_px,
            "undistort": undistort,
        },
    }
    (crops_dir / "preprocess_meta.json").write_text(json.dumps(meta, indent=1))


@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory):
    """One real run_lopo on tiny crops: 4 folds x 1 seed."""
    registry_before = _digest(REGISTRY_DIR)
    tmp = tmp_path_factory.mktemp("smoke")
    decisions = load_json(DECISIONS_PATH)
    size = approved_params(decisions)[0].size_px
    crops = tmp / "crops"
    write_crops(crops, size)
    split_path = tmp / "split.json"
    split_path.write_text(json.dumps({"participants": PARTICIPANTS,
                                      "folds": lopo_splits(PARTICIPANTS)}))  # fmt: skip
    cfg = GazeTrainConfig(
        pretrained=False,  # never download weights
        image_size=size,
        epochs=1,
        batch_size=4,
        seeds=(SEED,),
        device="cpu",
        num_workers=0,
        split_path=str(split_path),  # absolute: REPO_ROOT / abs == abs, read the same way
        crops_dir=str(crops),
        runs_dir=str(tmp / "runs"),
    )
    torch.manual_seed(0)
    summary = run_lopo(
        cfg,
        decisions,
        load_json(split_path),
        load_json(REPO_ROOT / cfg.exclusions_path),
        crops,
        tmp / "runs",
        split_path,
        device=torch.device("cpu"),
        run_id="smoke",
    )
    yield {"cfg": cfg, "crops": crops, "run_dir": Path(summary["run_dir"]), "summary": summary,
           "split_path": split_path}  # fmt: skip
    assert _digest(REGISTRY_DIR) == registry_before  # nothing registered or activated


def evidence(run, checkpoint=None, selection="lopo_fold_checkpoint", **kw):
    ckpt = checkpoint or run["run_dir"] / "checkpoints" / f"fold00_seed{SEED}.pt"
    return registration_evidence(run["run_dir"], ckpt, selection, run["crops"], **kw)


def failed(report) -> list[str]:
    return [c["check"] for c in report["checks"] if not c["ok"]]


def test_the_real_trainer_wrote_a_complete_run(smoke_run):
    run_dir = smoke_run["run_dir"]
    assert smoke_run["summary"]["runs"] == len(PARTICIPANTS)
    log = json.loads((run_dir / "run.json").read_text())
    assert log["status"] == "complete" and log["plan"]["runs"] == len(PARTICIPANTS)
    assert sorted(p.name for p in (run_dir / "checkpoints").glob("*.pt")) == [
        f"fold{f:02d}_seed{SEED}.pt" for f in range(len(PARTICIPANTS))
    ]


def test_every_registration_check_passes_except_possibly_the_code_state(smoke_run):
    report = evidence(smoke_run)
    names = [c["check"] for c in report["checks"]]
    assert len(names) == len(set(names)) == 17  # every check ran, including the conditional two
    dirty = json.loads((smoke_run["run_dir"] / "run.json").read_text())["code"]["dirty"]
    # the working tree's git state is recorded honestly: clean -> passes, dirty -> refused
    assert failed(report) == ([] if dirty is False else [DIRTY_CHECK])
    accepted = evidence(smoke_run, allow_dirty_code=True)
    if dirty is None:  # no git available: the check cannot pass even when accepted
        assert failed(accepted) == [DIRTY_CHECK]
    else:
        assert accepted["ok"] and failed(accepted) == []


def test_recorded_evidence_comes_from_the_trainer_files(smoke_run):
    run_dir = smoke_run["run_dir"]
    report = evidence(smoke_run, allow_dirty_code=True)
    ev = report["evidence"]
    assert ev["evaluation"]["run_id"] == "smoke" and ev["evaluation"]["runs"] == len(PARTICIPANTS)
    assert ev["evaluation"]["config_sha256"] == smoke_run["cfg"].sha256()
    for name in ("run.json", "results.jsonl", "aggregate.json"):
        sha = hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
        assert ev["evaluation"]["files_sha256"][name] == sha
    assert ev["weights"]["fold"] == 0 and ev["weights"]["seed"] == SEED
    assert ev["weights"]["parameters"] > 11_000_000  # the real ResNet-18, not a stand-in
    assert ev["normalisation"]["size_px"] == smoke_run["cfg"].image_size


def test_every_fold_checkpoint_and_a_final_model_file_are_accepted(smoke_run):
    for ckpt in sorted((smoke_run["run_dir"] / "checkpoints").glob("*.pt")):
        assert evidence(smoke_run, ckpt, allow_dirty_code=True)["ok"], ckpt.name
    # a file outside the run (as a final all-participants model would be) needs that selection
    outside = smoke_run["run_dir"].parent / "final.pt"
    source = smoke_run["run_dir"] / "checkpoints" / f"fold01_seed{SEED}.pt"
    outside.write_bytes(source.read_bytes())
    assert failed(evidence(smoke_run, outside, allow_dirty_code=True)) == [
        "fold checkpoint belongs to this run"
    ]
    assert evidence(smoke_run, outside, "final_all_participants", allow_dirty_code=True)["ok"]


def test_cli_check_reads_the_trainer_output(smoke_run, capsys):
    args = ["check", "--run-dir", str(smoke_run["run_dir"]),
            "--checkpoint", str(smoke_run["run_dir"] / "checkpoints" / f"fold02_seed{SEED}.pt"),
            "--weights-selection", "lopo_fold_checkpoint",
            "--crops-dir", str(smoke_run["crops"]), "--allow-dirty-code"]  # fmt: skip
    code = reg.main(args)
    report = json.loads(capsys.readouterr().out)
    assert code == (0 if report["ok"] else 1)
    assert set(failed(report)) <= {DIRTY_CHECK}


def test_changing_the_trainer_inputs_after_the_run_is_caught(smoke_run, tmp_path):
    """The checks compare against the files the trainer recorded, not just their shape."""
    split_path = smoke_run["split_path"]
    original = split_path.read_bytes()
    try:
        split_path.write_bytes(original + b"\n")
        assert "split unchanged since the run" in failed(evidence(smoke_run, allow_dirty_code=True))
    finally:
        split_path.write_bytes(original)
    meta = smoke_run["crops"] / "preprocess_meta.json"
    original = meta.read_bytes()
    try:
        meta.write_bytes(original + b"\n")
        report = evidence(smoke_run, allow_dirty_code=True)
        assert "crops are the ones the run used" in failed(report)
    finally:
        meta.write_bytes(original)
    assert evidence(smoke_run, allow_dirty_code=True)["ok"]


def test_secondary_metrics_aggregate_from_the_trainer_results(smoke_run):
    """What registration stores under metrics.secondary (median, pitch/yaw MAE, baseline) is
    computable from the trainer's own results.jsonl."""
    lines = (smoke_run["run_dir"] / "results.jsonl").read_text().splitlines()
    sec = reg.secondary_metrics([json.loads(line) for line in lines if line.strip()])
    for side in ("model", "baseline"):
        for key in reg.SECONDARY_KEYS:
            across = sec[side][key]["across_participants"]
            assert np.isfinite(across["mean"]) and across["n"] == len(PARTICIPANTS)
    assert sec["flagged_images"] is None  # the smoke crops carry no V4/V6b flags
