"""Run 2 (frozen ResNet-18 layer4 maps + spatial head): model, training rules, registry, pipeline.

Synthetic maps and random weights only, CPU. The real-data tests (MBA_REAL_DATA_TESTS=1) only
read the Run 2 outputs under the data root.
"""

import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from mba_ml.data.verify import REPO_ROOT, data_dir
from mba_ml.features.eye.mpiifacegaze_crops import load_json
from mba_ml.features.eye.mpiifacegaze_prep import CANDIDATE_PARAMS
from mba_ml.inference import registry as reg
from mba_ml.inference.gaze_estimator import GazeEstimator
from mba_ml.models import gaze_spatial as gs
from mba_ml.training import gaze_spatial_head as gsh

SPLIT = REPO_ROOT / "data/splits/eye/mpiifacegaze_lopo.json"
HEAD = {
    "conv_channels": 8,
    "spatial_dropout": 0.1,
    "dropout": 0.3,
    "hidden": 8,
    "weight_decay": 0.01,
}
SPEC = {k: v for k, v in HEAD.items() if k != "weight_decay"}

torch.set_num_threads(1)


def tiny_cfg(**kw) -> gsh.SpatialConfig:
    base = dict(
        head_device="cpu",
        epochs=3,
        early_stopping_patience=2,
        batch_size=8,
        pilot_heads={"A": HEAD, "B": HEAD | {"conv_channels": 4}},
        head=HEAD,
    )
    return gsh.SpatialConfig(**(base | kw))


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    """15 participants x 6 rows of random maps whose labels depend on the maps."""
    root = tmp_path_factory.mktemp("spatial")
    maps_dir = root / "maps"
    maps_dir.mkdir()
    rng = np.random.default_rng(0)
    w = rng.normal(size=(2, 512))
    for k, pid in enumerate(load_json(SPLIT)["participants"]):
        m = rng.normal(size=(6, *gs.MAP_SHAPE)).astype(np.float16) + np.float16(k * 0.01)
        y = (m.astype(np.float32).mean(axis=(2, 3)) @ w.T * 3).astype(np.float32)
        np.save(maps_dir / f"{pid}_maps.npy", m)
        np.savez(
            maps_dir / f"{pid}_meta.npz",
            gaze_pitch_yaw_deg=y,
            participant=np.array([pid] * 6),
            image_path=np.array([f"{pid}/img{i}.jpg" for i in range(6)]),
            flagged=np.zeros(6, bool),
        )
    (maps_dir / "maps_meta.json").write_text("{}\n")
    paths = gsh.Paths(
        crops=root / "crops",
        maps=maps_dir,
        run1=root / "run1",
        runs=root / "runs",
        split=SPLIT,
        exclusions=REPO_ROOT / "data/metadata/mpiifacegaze_exclusions.json",
        decisions=REPO_ROOT / "data/metadata/mpiifacegaze_decisions.json",
    )
    return paths


# ------------------------------------------------------------------------------- model


def test_trunk_gives_layer4_maps_and_is_frozen():
    trunk = gs.build_trunk(pretrained=False)
    with torch.no_grad():
        out = trunk(torch.zeros(1, 3, 224, 224))
    assert out.shape == (1, *gs.MAP_SHAPE)
    assert not any(p.requires_grad for p in trunk.parameters())


def test_head_has_no_global_average_pooling_and_outputs_two_angles():
    head = gs.SpatialHead(**SPEC)
    assert not any(isinstance(m, torch.nn.AdaptiveAvgPool2d) for m in head.modules())
    assert head(torch.zeros(3, *gs.MAP_SHAPE)).shape == (3, 2)


def test_train_mode_never_unfreezes_batchnorm():
    model = gs.build_frozen_spatial_model(SPEC)
    model.train()
    assert not model.trunk.training and model.regressor.training


def test_state_dict_round_trip_and_estimator_interface():
    torch.manual_seed(0)
    a = gs.build_frozen_spatial_model(SPEC)
    b = gs.build_frozen_spatial_model(SPEC)
    b.load_state_dict(a.state_dict())
    crop = np.random.default_rng(1).integers(0, 256, (2, 224, 224, 3), dtype=np.uint8)
    ea, eb = GazeEstimator(a, CANDIDATE_PARAMS), GazeEstimator(b, CANDIDATE_PARAMS)
    pa = ea.predict(crop)
    assert pa.shape == (2, 2) and np.isfinite(pa).all()
    assert np.allclose(pa, eb.predict(crop), atol=1e-6)


def test_regressor_on_maps_equals_full_model_on_images():
    torch.manual_seed(0)
    model = gs.build_frozen_spatial_model(SPEC).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(model(x), model.regressor(model.trunk(x)), atol=1e-6)


# ------------------------------------------------------------------------------- config


def test_config_requires_weight_decay_and_known_head_keys():
    with pytest.raises(ValueError, match="weight decay"):
        tiny_cfg(head=HEAD | {"weight_decay": 0})
    with pytest.raises(ValueError, match="keys"):
        tiny_cfg(head={"conv_channels": 8})
    with pytest.raises(ValueError):
        tiny_cfg(augmentation="flip")


def test_repository_config_is_frozen_on_h1():
    cfg = gsh.load_config()
    assert cfg.head == cfg.pilot_heads["H1"]
    assert cfg.pilot_folds == (0, 5, 10) and cfg.seed == 13
    assert cfg.epochs == 50 and cfg.early_stopping_patience == 5


def test_approved_and_run1_configs_untouched_by_run2():
    approved = yaml.safe_load((REPO_ROOT / "ml/configs/gaze_resnet18.yaml").read_text())
    assert approved["seeds"] == [13, 42, 2024] and approved["epochs"] == 20
    run1 = yaml.safe_load((REPO_ROOT / "ml/configs/gaze_resnet18_frozen_head.yaml").read_text())
    assert run1["arch"] == "resnet18_frozen_mlp"


# ------------------------------------------------------------------------------- training rules


def test_standardisation_uses_training_rows_only(synthetic):
    store = gsh.MapStore(synthetic, load_json(SPLIT)["participants"], torch.device("cpu"))
    tr = store.rows(["p00", "p01"])
    before = store.channel_stats(tr)
    store.host[store.rows(["p02"])] += np.float16(50)
    after = store.channel_stats(tr)
    assert all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))
    store.host[store.rows(["p02"])] -= np.float16(50)


def test_channel_stats_match_numpy(synthetic):
    store = gsh.MapStore(synthetic, ["p00", "p01"], torch.device("cpu"))
    rows = store.rows(["p00", "p01"])
    mean, sd = store.channel_stats(rows)
    ref = store.host[rows].astype(np.float64)
    assert np.allclose(mean, ref.mean(axis=(0, 2, 3)), atol=1e-5)
    assert np.allclose(sd, ref.std(axis=(0, 2, 3)), atol=1e-4)


def test_pilot_never_predicts_a_test_participant(synthetic, monkeypatch):
    seen = []
    real = gsh.predict

    def spy(model, store, rows, batch=1024):
        seen.append(set(store.participant[rows].tolist()))
        return real(model, store, rows, batch)

    monkeypatch.setattr(gsh, "predict", spy)
    cfg = tiny_cfg(pilot_folds=(0, 5, 10))
    doc = gsh.pilot(cfg, synthetic, log=lambda *_: None)
    folds = [f for f in load_json(SPLIT)["folds"] if f["fold"] in cfg.pilot_folds]
    allowed = [set(f["train"]) for f in folds] + [set(f["validation"]) for f in folds]
    # every prediction is on one pilot fold's training or validation participants, never a test set
    assert seen and all(s in allowed for s in seen)
    assert not any(s == set(f["test"]) for s in seen for f in folds)
    assert set(doc["heads"]) == {"A", "B"} and doc["best_by_validation"] in {"A", "B"}
    for h in doc["heads"].values():
        assert [f["fold"] for f in h["folds"]] == [0, 5, 10]
        assert h["passes_gate"] == (h["margin_deg"] >= cfg.pilot_gate_deg)


def test_lopo_refuses_without_a_frozen_head(synthetic):
    with pytest.raises(RuntimeError, match="head"):
        gsh.run_lopo(tiny_cfg(head=None), synthetic, "x")


def test_lopo_saves_every_fold_and_resumes(synthetic):
    cfg = tiny_cfg()
    gsh.run_lopo(cfg, synthetic, "resume", log=lambda *_: None)
    out = synthetic.runs / "resume"
    for k in range(15):
        fdir = out / "folds" / f"fold{k:02d}"
        names = {"checkpoint.pt", "predictions.npz", "metrics.json", "epochs.csv"}
        assert names <= {p.name for p in fdir.iterdir()}
        r = json.loads((fdir / "metrics.json").read_text())
        assert {"baseline_test", "test", "best_epoch", "curves"} <= set(r)
        assert r["test_participant"] not in r["validation_participants"] + r["train_participants"]
    (out / "folds" / "fold03" / "metrics.json").unlink()
    logs = []
    gsh.run_lopo(cfg, synthetic, "resume", log=logs.append)
    assert sum("already complete" in line for line in logs) == 14
    assert json.loads((out / "run.json").read_text())["status"] == "complete"
    with pytest.raises(RuntimeError, match="changed"):
        gsh.run_lopo(dataclasses.replace(cfg, learning_rate=0.5), synthetic, "resume")


def test_test_participant_is_used_once_per_fold(synthetic, monkeypatch):
    calls = []
    real = gsh.predict

    def spy(model, store, rows, batch=1024):
        calls.append(set(store.participant[rows].tolist()))
        return real(model, store, rows, batch)

    monkeypatch.setattr(gsh, "predict", spy)
    gsh.run_lopo(tiny_cfg(), synthetic, "once", log=lambda *_: None)
    for fold in load_json(SPLIT)["folds"]:
        assert sum(c == {fold["test"][0]} for c in calls) == 1


# ------------------------------------------------------------------------------- success rule


def _results(model, baseline):
    return [
        {"test": {"mean_angular_error_deg": m}, "baseline_test": {"mean_angular_error_deg": b}}
        for m, b in zip(model, baseline, strict=True)
    ]


def test_success_rule_all_pass():
    rng = np.random.default_rng(0)
    b = 11 + rng.normal(0, 1, 15)
    v = gsh.success_rule(_results(b - 2 + rng.normal(0, 0.2, 15), b), run1_mean=10.8)
    assert v["success"] and all(v["checks"].values()) and v["wins"] == 15


def test_success_rule_each_condition_can_fail():
    b = np.full(15, 11.0)
    small = gsh.success_rule(_results(b - 0.5, b), run1_mean=12)
    assert not small["checks"]["mean_at_least_1deg_below_baseline"]
    m = b.copy()
    m[:4] += 1.0  # 4 losses
    m[4:] -= 3.0
    few = gsh.success_rule(_results(m, b), run1_mean=12)
    assert few["wins"] == 11 and not few["checks"]["beats_baseline_for_at_least_12_of_15"]
    noisy = gsh.success_rule(_results(b + np.tile([-12.0, 9.0, 0.0], 5), b), run1_mean=20)
    assert not noisy["checks"]["ci95_of_paired_improvement_excludes_zero"]
    worse = gsh.success_rule(_results(b - 2, b), run1_mean=8.5)
    assert not worse["checks"]["mean_lower_than_run1"] and not worse["success"]


def test_median_best_epoch_count_rounds_half_up():
    assert gsh.median_best_epochs([{"best_epoch": e} for e in (0, 1, 2)]) == 2
    assert gsh.median_best_epochs([{"best_epoch": e} for e in (0, 1)]) == 2  # median 1.5 -> 2
    assert gsh.median_best_epochs([{"best_epoch": e} for e in (7, 8, 8, 23)]) == 9


def test_final_refuses_without_a_successful_rule(synthetic):
    out = synthetic.runs / "failed"
    out.mkdir(parents=True)
    (out / "success_rule.json").write_text(json.dumps({"success": False}))
    with pytest.raises(RuntimeError, match="success rule"):
        gsh.train_final(tiny_cfg(), synthetic, "failed")


# ------------------------------------------------------------------------------- registry


def test_registry_builds_the_spatial_architecture():
    model = reg.build_registered_model({"head": HEAD}, gs.ARCH)
    ref = gs.build_frozen_spatial_model(SPEC)
    model.load_state_dict(ref.state_dict())
    with pytest.raises(reg.RegistryError, match="unsupported"):
        reg.build_registered_model({}, "mystery")


def test_registry_load_of_an_evaluated_spatial_entry(tmp_path):
    d = tmp_path / "gaze_estimator" / "v9"
    d.mkdir(parents=True)
    torch.manual_seed(2)
    model = gs.build_frozen_spatial_model(SPEC)
    torch.save({"state_dict": model.state_dict(), "arch": gs.ARCH}, d / "model.pt")
    (d / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "arch": gs.ARCH,
                "head": HEAD,
                "normalisation": {"focal_px": 960, "distance_mm": 600, "size_px": 224},
            }
        )
    )
    (d / "metrics.json").write_text(
        json.dumps(
            {"name": "gaze_estimator", "version": "v9", "status": "evaluated", "metrics": {"x": 1}}
        )
    )
    est = GazeEstimator.from_registry(reg.ModelRegistry(tmp_path), "v9")
    crop = np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    with torch.no_grad():
        expected = model.eval()(est.preprocess(crop)).numpy()
    assert np.allclose(est.predict(crop), expected, atol=1e-5)


def test_provenance_of_a_train_gaze_record_is_unchanged(tmp_path):
    run = {
        "config": {"seeds": [13, 42], "arch": "resnet18"},
        "plan": {"runs": 30},
        "preprocessing_meta": {"sha256": "aa"},
        "split_file": {"sha256": "bb"},
        "exclusions": {"canonical_sha256": "cc"},
    }
    p = reg.run_provenance(run, tmp_path)
    assert (
        p["seeds"],
        p["planned_runs"],
        p["preprocessing_meta_sha256"],
        p["split_sha256"],
        p["exclusions_sha256"],
        p["arch"],
    ) == ([13, 42], 30, "aa", "bb", "cc", "resnet18")


def _run2_record(root: Path) -> dict:
    maps = root / "maps_dir"
    maps.mkdir(exist_ok=True)
    (maps / "maps_meta.json").write_text(json.dumps({"preprocessing": {"meta_sha256": "pp"}}))
    return {
        "config": {"seed": 13, "crops_dir": "crops_dir", "features_dir": "maps_dir"},
        "maps_meta_sha256": reg._sha256(maps / "maps_meta.json"),
        "split_sha256": "bb",
        "exclusions_canonical_sha256": "cc",
    }


def test_provenance_of_a_run2_record_goes_through_the_verified_maps_meta(tmp_path):
    run = _run2_record(tmp_path)
    p = reg.run_provenance(run, tmp_path / "crops_dir")
    assert (p["seeds"], p["planned_runs"], p["plan_source"]) == ([13], None, None)
    assert (p["preprocessing_meta_sha256"], p["split_sha256"], p["exclusions_sha256"]) == (
        "pp",
        "bb",
        "cc",
    )


def test_provenance_refuses_a_changed_maps_meta(tmp_path):
    run = _run2_record(tmp_path)
    (tmp_path / "maps_dir" / "maps_meta.json").write_text(
        json.dumps({"preprocessing": {"meta_sha256": "forged"}})
    )
    p = reg.run_provenance(run, tmp_path / "crops_dir")
    assert p["preprocessing_meta_sha256"] is None and "changed" in p["preprocessing_source"]


# ------------------------------------------------------------------------------- pipeline


def test_webcam_pipeline_runs_with_the_spatial_model():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "wg_tests", Path(__file__).with_name("test_webcam_gaze.py")
    )
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    torch.manual_seed(0)
    est = GazeEstimator(gs.build_frozen_spatial_model(SPEC), CANDIDATE_PARAMS, source="random")
    table = t.pipeline(estimator=est).run([(i / 30, t.FRAME) for i in range(3)])
    assert (table["status"] == "ok").all()
    cols = ["pitch_norm_deg", "yaw_norm_deg", "pitch_cam_deg", "yaw_cam_deg"]
    assert np.isfinite(table[cols]).all().all()


# ------------------------------------------------------------------------------- real data

REAL = pytest.mark.skipif(
    os.environ.get("MBA_REAL_DATA_TESTS") != "1",
    reason="reads the Run 2 outputs; set MBA_REAL_DATA_TESTS=1",
)


def _run2_dir() -> Path:
    return data_dir() / gsh.load_config().runs_dir / "run2_lopo_seed13"


@REAL
def test_real_final_model_matches_cached_maps_on_real_crops():
    from mba_ml.training.gaze_data import load_participant

    cfg = gsh.load_config()
    paths = gsh.Paths.from_config(cfg)
    model, info = gsh.load_final_model(_run2_dir() / "final" / "model.pt")
    assert info["epochs"] >= 1 and info["rows"] == 36642
    est = GazeEstimator(model)
    crops = load_participant(paths.crops / "p07.npz")["crops"]
    idx = np.arange(0, len(crops), 97)[:16]
    maps = torch.from_numpy(np.asarray(np.load(paths.maps / "p07_maps.npy", mmap_mode="r")[idx]))
    with torch.inference_mode():
        cached = model.regressor(maps).double().numpy()
    assert np.abs(est.predict(np.asarray(crops[idx])) - cached).max() < 0.05


@REAL
def test_real_run2_registry_checks_fail_only_on_uncommitted_code():
    run = _run2_dir()
    ev = reg.registration_evidence(run, run / "final" / "model.pt", "final_all_participants")
    failed = [c["check"] for c in ev["checks"] if not c["ok"]]
    assert failed in ([], ["run made from committed code"])
