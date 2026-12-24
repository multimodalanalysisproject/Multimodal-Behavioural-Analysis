"""Model registry: the committed gaze_estimator/v1 skeleton and the loader (synthetic runs only)."""

import hashlib
import json
import shutil

import pytest
import torch

from mba_ml.data.verify import REPO_ROOT
from mba_ml.evaluation.gaze_metrics import aggregate_lopo
from mba_ml.features.eye.mpiifacegaze_crops import DECISIONS_PATH, canonical_sha256, load_json
from mba_ml.inference import registry as reg_mod
from mba_ml.inference.registry import (
    EVALUATED,
    GAZE,
    NOT_EVALUATED,
    REGISTRY_DIR,
    ModelRegistry,
    RegistryError,
    register_gaze_estimator,
)
from mba_ml.models.gaze_net import build_gaze_model
from mba_ml.training.train_gaze import GazeTrainConfig


@pytest.fixture
def registry(tmp_path):
    """A copy of the committed registry, so tests never write to the repository."""
    root = tmp_path / "model_registry"
    shutil.copytree(REGISTRY_DIR, root, ignore=shutil.ignore_patterns("*.pt"))
    return ModelRegistry(root)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fake_run(tmp_path, status="complete", dirty=False):
    """A complete synthetic LOPO run shaped like train_gaze.run_lopo output (45 placeholder
    results on the real split), its crops metadata, and a fold checkpoint. Values are not
    measurements: random weights and made-up errors."""
    cfg = GazeTrainConfig(pretrained=False)
    split = load_json(REPO_ROOT / cfg.split_path)
    decisions = load_json(DECISIONS_PATH)
    crops = tmp_path / "crops"
    crops.mkdir()
    (crops / "preprocess_meta.json").write_text(json.dumps({
        "decisions": {"v1_canonical_sha256": canonical_sha256(decisions["decisions"]["V1"])},
        "normalisation": {"focal_px": 960.0, "distance_mm": 600.0, "size_px": 224,
                          "undistort": False},
    }))  # fmt: skip
    run_dir = tmp_path / "run"
    (run_dir / "checkpoints").mkdir(parents=True)

    def errors(base):  # the keys of gaze_metrics.summarise_errors
        return {"n": 100, "mean_angular_error_deg": base, "median_angular_error_deg": base - 0.5,
                "pitch_mae_deg": base * 0.6, "yaw_mae_deg": base * 0.5}  # fmt: skip

    results = [
        {"fold": f["fold"], "seed": s, "test_participant": f["test"][0],
         "test": errors(5.0 + 0.1 * f["fold"] + 0.01 * s), "baseline_test": errors(9.0)}
        for s in cfg.seeds for f in split["folds"]
    ]  # fmt: skip
    (run_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    agg = {  # exactly as train_gaze.run_lopo writes it
        "model": aggregate_lopo(results),
        "model_median": aggregate_lopo(results, "median_angular_error_deg"),
        "baseline": aggregate_lopo([{**r, "test": r["baseline_test"]} for r in results]),
    }
    (run_dir / "aggregate.json").write_text(json.dumps(agg))
    (run_dir / "run.json").write_text(json.dumps({
        "status": status, "run_id": "synthetic", "config": cfg.to_dict(),
        "config_sha256": cfg.sha256(), "code": {"commit": "abc", "dirty": dirty},
        "split_file": {"path": cfg.split_path, "sha256": _sha(REPO_ROOT / cfg.split_path)},
        "exclusions": {"canonical_sha256": canonical_sha256(
            load_json(REPO_ROOT / cfg.exclusions_path))},
        "dataset_md5": {}, "torch": torch.__version__, "device": "cpu",
        "preprocessing_meta": {"sha256": _sha(crops / "preprocess_meta.json")},
        "plan": {"runs": len(results)},
    }))  # fmt: skip
    ckpt = run_dir / "checkpoints" / "fold00_seed13.pt"
    torch.save({"state_dict": build_gaze_model(pretrained=False).state_dict(),
                "config": cfg.to_dict(), "fold": 0, "seed": 13}, ckpt)  # fmt: skip
    return run_dir, ckpt, crops


def register(registry, run_dir, ckpt, crops, version="v1", **kw):
    kw.setdefault("weights_selection", "lopo_fold_checkpoint")
    return register_gaze_estimator(registry, version, ckpt, run_dir, "synthetic test weights",
                                   crops_dir=crops, **kw)  # fmt: skip


def complete_card(info):
    """What a person does after registration: replace the placeholders, state the hash."""
    sha = json.loads((info.path / "metrics.json").read_text())["weights"]["sha256"]
    (info.path / "MODEL_CARD.md").write_text(f"# Model card\n\nWeights SHA-256: {sha}\n")


# ------------------------------------------------------------------ committed skeleton


def test_committed_v1_skeleton_has_no_metrics_and_no_weights():
    info = ModelRegistry().info(GAZE, "v1")
    assert info.status == NOT_EVALUATED and info.metrics is None
    assert not info.has_checkpoint and not info.has_config and info.has_model_card
    assert not info.loadable
    doc = json.loads((REGISTRY_DIR / GAZE / "v1" / "metrics.json").read_text())
    assert doc["evaluation"] is None and doc["weights"] is None


def test_committed_model_card_claims_no_results():
    card = (REGISTRY_DIR / GAZE / "v1" / "MODEL_CARD.md").read_text()
    assert "NOT EVALUATED" in card
    results = card.split("## 5. Results")[1].split("## 6.")[0]
    assert "not yet evaluated" in results.lower()
    assert not any(ch.isdigit() for ch in results.replace("V4", "").replace("V6b", ""))


def test_nothing_is_active_and_checkpoints_are_git_ignored():
    assert ModelRegistry().active() == {}
    ignore = (REPO_ROOT / ".gitignore").read_text()
    assert "model_registry/**/*.pt" in ignore


def test_loading_the_unevaluated_version_is_refused():
    reg = ModelRegistry()
    with pytest.raises(RegistryError, match="no active"):
        reg.load_gaze_estimator()
    with pytest.raises(RegistryError, match="not loadable"):
        reg.load_gaze_estimator("v1")


# ------------------------------------------------------------------ loader on a temporary copy


def test_register_then_load_round_trip(registry, tmp_path):
    run_dir, ckpt, crops = fake_run(tmp_path)
    info = register(registry, run_dir, ckpt, crops)
    assert info.status == EVALUATED and info.loadable
    assert registry.active() == {}  # registering never activates
    doc = json.loads((info.path / "metrics.json").read_text())
    assert doc["evaluation"]["run_id"] == "synthetic" and len(doc["weights"]["sha256"]) == 64
    assert doc["weights"]["selection"] == "lopo_fold_checkpoint" and doc["weights"]["fold"] == 0
    assert doc["evaluation"]["runs"] == 45 and all(c["ok"] for c in doc["registration_checks"])
    with pytest.raises(RegistryError, match="placeholder"):
        registry.set_active(GAZE, "v1")  # the model card is still the template
    complete_card(info)
    registry.set_active(GAZE, "v1")
    model, loaded = registry.load_gaze_estimator()
    assert loaded.version == "v1" and not model.training
    reference = torch.load(ckpt, weights_only=True)["state_dict"]
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, reference[k])
    assert model(torch.zeros(1, 3, 32, 32)).shape == (1, 2)


def test_an_evaluated_version_is_never_overwritten(registry, tmp_path):
    run_dir, ckpt, crops = fake_run(tmp_path)
    register(registry, run_dir, ckpt, crops)
    with pytest.raises(RegistryError, match="already evaluated"):
        register(registry, run_dir, ckpt, crops)


def test_incomplete_runs_and_wrong_checkpoints_are_refused(registry, tmp_path):
    run_dir, ckpt, crops = fake_run(tmp_path, status="running")
    with pytest.raises(RegistryError, match="run complete"):
        register(registry, run_dir, ckpt, crops)
    (run_dir / "run.json").write_text(
        (run_dir / "run.json").read_text().replace('"running"', '"complete"')
    )
    torch.save({"state_dict": {"bogus": torch.zeros(1)}, "fold": 0, "seed": 13}, ckpt)
    with pytest.raises(RegistryError, match="checkpoint loads"):
        register(registry, run_dir, ckpt, crops)
    assert registry.info(GAZE, "v1").status == NOT_EVALUATED  # nothing was written
    assert not (registry.root / GAZE / "v1" / "model.pt").exists()


def test_unloadable_versions_cannot_be_activated(registry):
    with pytest.raises(RegistryError, match="cannot be made active"):
        registry.set_active(GAZE, "v1")
    assert registry.active() == {}


def test_inconsistent_metrics_files_are_rejected(registry):
    path = registry.root / GAZE / "v1" / "metrics.json"
    doc = json.loads(path.read_text())
    path.write_text(json.dumps(doc | {"metrics": {"mean": 1.0}}))
    with pytest.raises(RegistryError, match="metrics present"):
        registry.info(GAZE, "v1")
    path.write_text(json.dumps(doc | {"status": "trained"}))
    with pytest.raises(RegistryError, match="unknown status"):
        registry.info(GAZE, "v1")
    path.write_text(json.dumps(doc | {"version": "v2"}))
    with pytest.raises(RegistryError, match="names"):
        registry.info(GAZE, "v1")
    assert registry.versions(GAZE) == ["v1"] and registry.versions("speech_emotion") == []


# ------------------------------------------------------------------ registration evidence


def failed_checks(run_dir, ckpt, crops, selection="lopo_fold_checkpoint", **kw):
    report = reg_mod.registration_evidence(run_dir, ckpt, selection, crops, **kw)
    return [c["check"] for c in report["checks"] if not c["ok"]]


def test_a_complete_synthetic_run_passes_every_check(tmp_path):
    run_dir, ckpt, crops = fake_run(tmp_path)
    report = reg_mod.registration_evidence(run_dir, ckpt, "lopo_fold_checkpoint", crops)
    assert report["ok"] and len(report["checks"]) >= 17
    ev = report["evidence"]
    assert ev["normalisation"] == {"focal_px": 960.0, "distance_mm": 600.0, "size_px": 224,
                                   "undistort": False}  # fmt: skip
    assert set(ev["evaluation"]["files_sha256"]) == {"run.json", "results.jsonl",
                                                     "aggregate.json"}  # fmt: skip


def _edit_json(path, change):
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc))


@pytest.mark.parametrize(
    ("tamper", "check"),
    [
        (lambda r, c: (r / "results.jsonl").write_text(
            "".join((r / "results.jsonl").read_text().splitlines(True)[:-1])),
         "every fold x seed run present exactly once"),
        (lambda r, c: _edit_json(r / "aggregate.json", lambda d: d["model"][
            "across_participants"].update(mean=1.0)), "aggregate.json matches results.jsonl"),
        (lambda r, c: _edit_json(r / "aggregate.json", lambda d: d["baseline"][
            "across_participants"].update(mean=1.0)), "aggregate.json matches results.jsonl"),
        (lambda r, c: (r / "results.jsonl").write_text("".join(
            json.dumps({k: v for k, v in json.loads(line).items() if k != "baseline_test"}) + "\n"
            for line in (r / "results.jsonl").read_text().splitlines())),
         "every run has the secondary metrics (median, pitch and yaw MAE; baseline)"),
        (lambda r, c: _edit_json(c / "preprocess_meta.json", lambda d: d.update(x=1)),
         "crops are the ones the run used"),
        (lambda r, c: _edit_json(r / "run.json", lambda d: d["split_file"].update(sha256="0")),
         "split unchanged since the run"),
        (lambda r, c: _edit_json(r / "run.json", lambda d: d["exclusions"].update(
            canonical_sha256="0")), "exclusions unchanged since the run"),
        (lambda r, c: _edit_json(r / "run.json", lambda d: d["config"].update(image_size=448)),
         "config image size equals the crop size"),
    ],
)  # fmt: skip
def test_each_tampered_piece_of_evidence_is_caught(tmp_path, registry, tamper, check):
    run_dir, ckpt, crops = fake_run(tmp_path)
    tamper(run_dir, crops)
    assert check in failed_checks(run_dir, ckpt, crops)
    with pytest.raises(RegistryError, match="registration refused"):
        register(registry, run_dir, ckpt, crops)
    assert registry.info(GAZE, "v1").status == NOT_EVALUATED


def test_crops_with_other_normalisation_are_refused(tmp_path):
    run_dir, ckpt, crops = fake_run(tmp_path)
    _edit_json(crops / "preprocess_meta.json", lambda d: d["normalisation"].update(focal_px=900.0))
    _edit_json(run_dir / "run.json", lambda d: d["preprocessing_meta"].update(
        sha256=_sha(crops / "preprocess_meta.json")))  # fmt: skip
    assert failed_checks(run_dir, ckpt, crops) == ["crops use the approved V1 normalisation"]


def test_uncommitted_code_needs_explicit_acceptance(tmp_path):
    run_dir, ckpt, crops = fake_run(tmp_path, dirty=True)
    assert failed_checks(run_dir, ckpt, crops) == ["run made from committed code"]
    assert failed_checks(run_dir, ckpt, crops, allow_dirty_code=True) == []


def test_the_weights_decision_must_be_recorded_and_consistent(tmp_path):
    run_dir, ckpt, crops = fake_run(tmp_path)
    assert "deployed-weights decision recorded" in failed_checks(run_dir, ckpt, crops, "best")
    outside = tmp_path / "final.pt"
    shutil.copyfile(ckpt, outside)
    assert failed_checks(run_dir, outside, crops) == ["fold checkpoint belongs to this run"]
    assert failed_checks(run_dir, outside, crops, "final_all_participants") == []
    other = GazeTrainConfig(pretrained=False, epochs=3).to_dict()
    torch.save({"state_dict": build_gaze_model(pretrained=False).state_dict(), "config": other,
                "fold": 0, "seed": 13}, ckpt)  # fmt: skip
    assert failed_checks(run_dir, ckpt, crops) == ["checkpoint config equals the run config"]


def test_registered_config_carries_the_normalisation_used_by_inference(registry, tmp_path):
    from mba_ml.inference.gaze_estimator import GazeEstimator

    run_dir, ckpt, crops = fake_run(tmp_path)
    info = register(registry, run_dir, ckpt, crops, weights_selection="final_all_participants")
    config = (info.path / "config.yaml").read_text()
    assert "focal_px: 960.0" in config and "undistort: false" in config
    complete_card(info)
    registry.set_active(GAZE, "v1")
    est = GazeEstimator.from_registry(registry)
    assert (est.params.focal_px, est.params.distance_mm, est.params.size_px) == (960.0, 600.0, 224)


def test_activation_needs_the_weights_hash_in_the_card(registry, tmp_path):
    run_dir, ckpt, crops = fake_run(tmp_path)
    info = register(registry, run_dir, ckpt, crops)
    (info.path / "MODEL_CARD.md").write_text("# Model card\n\nAll filled in.\n")
    with pytest.raises(RegistryError, match="SHA-256"):
        registry.set_active(GAZE, "v1")
    assert registry.active() == {}


def _digest(root):
    return {str(p): _sha(p) for p in sorted(root.rglob("*")) if p.is_file()}


def test_cli_is_read_only_on_the_real_registry(tmp_path, capsys):
    before = _digest(REGISTRY_DIR)
    assert reg_mod.main(["status"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["active"] == {} and status[GAZE]["v1"]["status"] == NOT_EVALUATED
    assert status[GAZE]["v1"]["model_card_problems"]  # the committed card is a template
    run_dir, ckpt, crops = fake_run(tmp_path)
    args = ["check", "--run-dir", str(run_dir), "--checkpoint", str(ckpt),
            "--weights-selection", "lopo_fold_checkpoint", "--crops-dir", str(crops)]  # fmt: skip
    assert reg_mod.main(args) == 0 and json.loads(capsys.readouterr().out)["ok"] is True
    (run_dir / "results.jsonl").write_text("")
    assert reg_mod.main(args) == 1
    assert _digest(REGISTRY_DIR) == before


def test_committed_card_reflects_approved_v1_and_open_training():
    card = (REGISTRY_DIR / GAZE / "v1" / "MODEL_CARD.md").read_text()
    assert "Training is blocked" not in card and "provisional" not in card.lower()
    assert "approved 2026-12-24" in card
    doc = json.loads((REGISTRY_DIR / GAZE / "v1" / "metrics.json").read_text())
    assert "blocked until V1" not in doc["note"] and doc["status"] == NOT_EVALUATED
