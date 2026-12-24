"""Gaze CNN infrastructure: metrics, model, dataset, LOPO orchestration (synthetic data only).

No real training: models are tiny or run a single step on a few 32-px synthetic images, and no
MPIIFaceGaze file is read.
"""

import copy
import json
import zipfile

import numpy as np
import pytest
import torch
from torch import nn

from mba_ml.data.verify import REPO_ROOT
from mba_ml.evaluation.gaze_metrics import (
    aggregate_lopo,
    angular_error_deg,
    mean_gaze_baseline,
    mean_sd,
    summarise_errors,
)
from mba_ml.features.eye.mpiifacegaze_crops import _npy_bytes, crop_generation_allowed, load_json
from mba_ml.features.eye.mpiifacegaze_prep import imagenet_normalize, lopo_splits
from mba_ml.models.gaze_net import build_gaze_model
from mba_ml.training import train_gaze
from mba_ml.training.gaze_data import AugmentConfig, GazeCropDataset, load_participant
from mba_ml.training.train_gaze import (
    DEFAULT_SEEDS,
    GazeTrainConfig,
    TrainingRefused,
    load_config,
    run_lopo,
    train_fold,
)

SIZE = 32
PARTICIPANTS = ["p00", "p01", "p02", "p03"]
DECISIONS = load_json(REPO_ROOT / "data" / "metadata" / "mpiifacegaze_decisions.json")
CPU = torch.device("cpu")


def confirmed():
    """Synthetic decisions that pass the production gate (V1 signed off, V2 confirmed)."""
    d = copy.deepcopy(DECISIONS)
    d["decisions"]["V1"]["status"] = "approved"
    d["decisions"]["V2"]["status"] = "confirmed"
    return d


def write_npz(path, n=12, seed=0, flags=None, compress=False):
    """Participant file in the writer's layout; the target is a function of the image."""
    rng = np.random.default_rng(seed)
    crops = rng.integers(0, 256, (n, SIZE, SIZE, 3), dtype=np.uint8)
    brightness = crops.reshape(n, -1).mean(axis=1) / 255.0
    targets = np.column_stack((-20 + 20 * brightness, 30 * (brightness - 0.5))).astype(np.float32)
    arrays = {
        "gaze_pitch_yaw_deg": targets,
        "head_rvec_norm": np.zeros((n, 3), np.float32),
        "coverage": np.ones(n, np.float32),
        "image_path": np.array([f"day01/{k:04d}.jpg" for k in range(n)]),
        "integrity_flags": np.array(flags if flags is not None else [""] * n),
    }
    mode = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    with zipfile.ZipFile(path, "w", compression=mode) as z:
        z.writestr("crops.npy", _npy_bytes(crops))
        for name, arr in arrays.items():
            z.writestr(f"{name}.npy", _npy_bytes(arr))
    return crops, targets


@pytest.fixture
def crops_dir(tmp_path):
    d = tmp_path / "crops"
    d.mkdir()
    for k, pid in enumerate(PARTICIPANTS):
        flags = ["landmark_order_minor" if j == 1 else "" for j in range(12)]
        write_npz(d / f"{pid}.npz", seed=k, flags=flags)
    return d


def tiny_model():
    return nn.Sequential(nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(48, 2))


def small_config(**kw):
    return GazeTrainConfig(
        **{
            "image_size": SIZE,
            "epochs": 3,
            "batch_size": 5,
            "seeds": (13, 42),
            "pretrained": False,
            "device": "cpu",
            **kw,
        }
    )


def split_doc():
    return {"participants": PARTICIPANTS, "folds": lopo_splits(PARTICIPANTS)}


# ------------------------------------------------------------------ metrics


def test_angular_error_known_values():
    err = angular_error_deg(
        [[0, 0], [10, 0], [0, 90], [-5, 20]], [[0, 0], [0, 0], [0, 0], [-5, 20]]
    )
    np.testing.assert_allclose(err, [0, 10, 90, 0], atol=1e-6)


def test_summarise_errors_known_values():
    s = summarise_errors([[0, 10], [0, -10], [4, 0]], [[0, 0], [0, 0], [0, 0]])
    assert s["n"] == 3
    assert s["mean_angular_error_deg"] == pytest.approx(8.0, abs=1e-9)
    assert s["median_angular_error_deg"] == pytest.approx(10.0, abs=1e-9)
    assert s["pitch_mae_deg"] == pytest.approx(4 / 3) and s["yaw_mae_deg"] == pytest.approx(20 / 3)


def test_mean_gaze_baseline_is_the_mean_direction():
    np.testing.assert_allclose(mean_gaze_baseline([[-10, 20], [-10, -20]]), [-10.6, 0], atol=0.1)
    np.testing.assert_allclose(mean_gaze_baseline([[5, 7]] * 4), [5, 7], atol=1e-9)
    with pytest.raises(ValueError):
        mean_gaze_baseline([[0, 90], [0, -90]])  # opposite directions cancel


@pytest.mark.parametrize("bad", [np.zeros((3,)), np.zeros((2, 3)), [[np.nan, 0]]])
def test_metrics_reject_bad_input(bad):
    with pytest.raises(ValueError):
        angular_error_deg(bad, bad)


def test_aggregate_lopo_known_values():
    runs = [
        {"seed": s, "test_participant": p, "test": {"mean_angular_error_deg": v}}
        for s, p, v in [(1, "a", 4.0), (2, "a", 6.0), (1, "b", 8.0), (2, "b", 10.0)]
    ]
    agg = aggregate_lopo(runs)
    assert agg["per_participant"] == {"a": 5.0, "b": 9.0}
    assert agg["across_participants"]["mean"] == 7.0
    assert agg["across_participants"]["sd"] == pytest.approx(np.sqrt(8))
    assert agg["per_seed"]["1"]["mean"] == 6.0 and agg["per_seed"]["2"]["mean"] == 8.0
    assert agg["across_seeds_and_folds"]["mean"] == 7.0
    with pytest.raises(ValueError):
        aggregate_lopo(runs[:3])  # participant b has only one seed
    assert np.isnan(mean_sd([1.0])["sd"])


# ------------------------------------------------------------------ model


def test_resnet18_has_a_two_output_head_and_trains_one_step():
    model = build_gaze_model("resnet18", pretrained=False)
    assert isinstance(model.fc, nn.Linear) and model.fc.out_features == 2
    assert model.fc.in_features == 512
    x = torch.randn(2, 3, SIZE, SIZE)
    out = model(x)
    assert out.shape == (2, 2)
    out.abs().sum().backward()
    assert model.fc.weight.grad is not None and model.conv1.weight.grad is not None


def test_unknown_architecture_is_rejected():
    with pytest.raises(ValueError):
        build_gaze_model("vgg16")


# ------------------------------------------------------------------ dataset


def test_stored_crops_are_memory_mapped_and_match(tmp_path):
    crops, _ = write_npz(tmp_path / "p00.npz")
    arrays = load_participant(tmp_path / "p00.npz")
    assert isinstance(arrays["crops"], np.memmap)
    np.testing.assert_array_equal(arrays["crops"], crops)
    crops2, _ = write_npz(tmp_path / "p01.npz", seed=3, compress=True)  # fallback path
    np.testing.assert_array_equal(load_participant(tmp_path / "p01.npz")["crops"], crops2)


def test_missing_arrays_are_an_error(tmp_path):
    with zipfile.ZipFile(tmp_path / "p00.npz", "w") as z:
        z.writestr("crops.npy", _npy_bytes(np.zeros((1, SIZE, SIZE, 3), np.uint8)))
    with pytest.raises(ValueError, match="missing"):
        load_participant(tmp_path / "p00.npz")


def test_exclusions_are_applied_and_flags_kept(crops_dir):
    excluded = {("p00", "day01/0003.jpg"), ("p01", "day01/0000.jpg"), ("p09", "day01/0001.jpg")}
    ds = GazeCropDataset(crops_dir, ["p00", "p01"], excluded)
    assert len(ds) == 22 and ds.excluded_dropped == 2
    assert not set(ds.ids) & excluded
    assert ds.flagged.sum() == 2  # row 1 of each participant, flagged but kept
    assert ("p00", "day01/0001.jpg") in ds.ids


def test_items_are_imagenet_normalised_without_augmentation(crops_dir):
    ds = GazeCropDataset(crops_dir, ["p02"], set())
    x, y, i = ds[4]
    expected = imagenet_normalize(ds.image(4))
    expected = expected if expected.shape[0] == 3 else np.transpose(expected, (2, 0, 1))
    np.testing.assert_allclose(x.numpy(), expected, atol=1e-5)
    np.testing.assert_array_equal(y.numpy(), ds.targets[4])
    assert i == 4 and x.dtype == torch.float32
    torch.testing.assert_close(ds[4][0], x)  # deterministic


def test_augmentation_is_reproducible_never_flips_and_keeps_targets(tmp_path):
    img = np.zeros((1, SIZE, SIZE, 3), np.uint8)
    img[:, :, : SIZE // 2] = 220  # bright left half, dark right half
    with zipfile.ZipFile(tmp_path / "p00.npz", "w") as z:
        z.writestr("crops.npy", _npy_bytes(img))
        z.writestr("gaze_pitch_yaw_deg.npy", _npy_bytes(np.array([[1.0, 2.0]], np.float32)))
        z.writestr("image_path.npy", _npy_bytes(np.array(["day01/0000.jpg"])))
        z.writestr("integrity_flags.npy", _npy_bytes(np.array([""])))
    aug = AugmentConfig(blur_probability=1.0)
    a = GazeCropDataset(tmp_path, ["p00"], set(), aug, seed=13)
    b = GazeCropDataset(tmp_path, ["p00"], set(), aug, seed=13)
    torch.testing.assert_close(a[0][0], b[0][0])
    first = a[0][0]
    a.set_epoch(1)
    assert not torch.equal(first, a[0][0])  # a new draw each epoch
    for epoch in range(5):
        a.set_epoch(epoch)
        x, y, _ = a[0]
        assert x[:, :, : SIZE // 2 - 2].mean() > x[:, :, SIZE // 2 + 2 :].mean()  # left stays left
        np.testing.assert_array_equal(y.numpy(), [1.0, 2.0])


@pytest.mark.parametrize(
    "kw",
    [
        {"brightness": 1.0},
        {"blur_probability": 2.0},
        {"blur_sigma": (0.0, 1.0)},
        {"blur_sigma": (2.0, 1.0)},
    ],
)
def test_invalid_augmentation_is_rejected(kw):
    with pytest.raises(ValueError):
        AugmentConfig(**kw)


# ------------------------------------------------------------------ config


def test_repository_config_loads_with_the_planned_settings():
    cfg = load_config(REPO_ROOT / "ml" / "configs" / "gaze_resnet18.yaml")
    assert cfg.seeds == DEFAULT_SEEDS == (13, 42, 2024)
    assert (cfg.arch, cfg.image_size, cfg.loss) == ("resnet18", 224, "l1")
    assert cfg.sha256() == load_config(REPO_ROOT / "ml" / "configs" / "gaze_resnet18.yaml").sha256()


def test_config_rejects_unknown_keys_and_bad_values(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("arch: resnet18\nlearnin_rate: 0.1\n")
    with pytest.raises(ValueError, match="learnin_rate"):
        load_config(path)
    for kw in (
        {"arch": "vgg"},
        {"loss": "huber"},
        {"seeds": ()},
        {"seeds": (1, 1)},
        {"epochs": 0},
        {"learning_rate": 0.0},
        {"device": "tpu"},
    ):
        with pytest.raises(ValueError):
            GazeTrainConfig(**kw)
    assert small_config().sha256() != small_config(learning_rate=0.5).sha256()


# ------------------------------------------------------------------ training a fold


def test_train_fold_selects_on_validation_and_tests_once(crops_dir, monkeypatch, tmp_path):
    fold = lopo_splits(PARTICIPANTS)[0]  # test p00, validation p01 p02, train p03
    calls = []
    real_predict = train_gaze.predict
    monkeypatch.setattr(
        train_gaze,
        "predict",
        lambda m, ds, b, d: calls.append(tuple(ds.participants)) or real_predict(m, ds, b, d),
    )
    r = train_fold(
        small_config(), fold, 13, crops_dir, set(), CPU, tiny_model, tmp_path / "ckpt.pt"
    )
    assert calls.count(("p00",)) == 1  # the test participant is predicted exactly once
    assert calls[-1] == ("p00",) and calls[:-1] == [("p01", "p02")] * r["epochs_run"]
    best = min(c["val_mean_angular_error_deg"] for c in r["curves"])
    assert r["best_val_mean_angular_error_deg"] == best
    assert r["rows"] == {"train": 12, "validation": 24, "test": 12}
    assert set(r["test"]) == set(r["baseline_test"]) >= {"mean_angular_error_deg", "pitch_mae_deg"}
    assert r["test_flagged"]["n"] == 1 and r["test_unflagged"]["n"] == 11
    saved = torch.load(tmp_path / "ckpt.pt", weights_only=False)
    assert saved["seed"] == 13 and saved["best_epoch"] == r["best_epoch"]


def test_train_fold_is_reproducible_per_seed(crops_dir):
    fold = lopo_splits(PARTICIPANTS)[1]
    cfg = small_config()
    a = train_fold(cfg, fold, 13, crops_dir, set(), CPU, tiny_model)
    b = train_fold(cfg, fold, 13, crops_dir, set(), CPU, tiny_model)
    c = train_fold(cfg, fold, 42, crops_dir, set(), CPU, tiny_model)
    assert a == b
    assert a["test"] != c["test"]


def test_early_stopping_respects_patience(crops_dir, monkeypatch):
    errors = iter([5.0, 4.0, 6.0, 7.0, 8.0, 9.0])
    monkeypatch.setattr(
        train_gaze,
        "summarise_errors",
        lambda p, t: {"mean_angular_error_deg": next(errors, 1.0), "n": len(t)},
    )
    r = train_fold(
        small_config(epochs=6, early_stopping_patience=2),
        lopo_splits(PARTICIPANTS)[0],
        13,
        crops_dir,
        set(),
        CPU,
        tiny_model,
    )
    assert r["epochs_run"] == 4 and r["best_epoch"] == 1


def test_overlapping_partitions_are_refused(crops_dir):
    bad = {"fold": 0, "test": ["p00"], "validation": ["p00"], "train": ["p01"]}
    with pytest.raises(ValueError, match="two partitions"):
        train_fold(small_config(), bad, 13, crops_dir, set(), CPU, tiny_model)


def test_wrong_crop_size_is_refused(crops_dir):
    with pytest.raises(ValueError, match="px"):
        train_fold(
            small_config(image_size=224),
            lopo_splits(PARTICIPANTS)[0],
            13,
            crops_dir,
            set(),
            CPU,
            tiny_model,
        )


# ------------------------------------------------------------------ LOPO orchestration and gate


def exclusions_doc():
    return load_json(REPO_ROOT / "data" / "metadata" / "mpiifacegaze_exclusions.json")


def test_recorded_decisions_pass_the_training_gate():
    """V1 approved and V2 confirmed (2026-12-24); training is still a separate, explicit run."""
    assert crop_generation_allowed(DECISIONS) == (True, [])


def test_training_is_refused_for_a_provisional_v1(crops_dir, tmp_path):
    provisional = copy.deepcopy(DECISIONS)
    provisional["decisions"]["V1"]["status"] = "provisionally_approved"
    with pytest.raises(TrainingRefused, match="V1"):
        run_lopo(
            small_config(),
            provisional,
            split_doc(),
            exclusions_doc(),
            crops_dir,
            tmp_path / "runs",
            tmp_path / "split.json",
            model_factory=tiny_model,
            device=CPU,
        )
    assert not (tmp_path / "runs").exists()


def test_dry_run_reports_the_plan_and_trains_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(train_gaze, "train_fold", lambda *a, **k: pytest.fail("trained"))
    plan = run_lopo(
        small_config(seeds=DEFAULT_SEEDS),
        DECISIONS,
        split_doc(),
        exclusions_doc(),
        tmp_path / "none",
        tmp_path / "runs",
        tmp_path / "split.json",
        dry_run=True,
    )
    assert plan["dry_run"] and plan["runs"] == 12 and plan["seeds"] == [13, 42, 2024]
    assert plan["missing_crop_files"] == PARTICIPANTS and plan["training_allowed"]
    assert not (tmp_path / "runs").exists()


def test_lopo_runs_every_fold_and_seed_and_logs_the_run(crops_dir, tmp_path):
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps(split_doc()))
    summary = run_lopo(
        small_config(epochs=2),
        confirmed(),
        split_doc(),
        exclusions_doc(),
        crops_dir,
        tmp_path / "runs",
        split_path,
        model_factory=tiny_model,
        device=CPU,
        run_id="test",
    )
    out = tmp_path / "runs" / "test"
    assert summary["runs"] == 8  # 4 folds x 2 seeds
    log = json.loads((out / "run.json").read_text())
    assert log["status"] == "complete" and log["config_sha256"] == small_config(epochs=2).sha256()
    for key in ("config", "code", "dataset_md5", "split_file", "exclusions", "preprocessing_meta"):
        assert key in log
    assert (
        log["split_file"]["sha256"] is not None and log["exclusions"]["ids"] == 1025
    )  # 18 + V9 (2026-12-23)
    assert set(log["dataset_md5"]) and all(len(v) == 32 for v in log["dataset_md5"].values())
    results = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert sorted((r["seed"], r["test_participant"]) for r in results) == sorted(
        (s, p) for s in (13, 42) for p in PARTICIPANTS
    )
    for r in results:
        assert r["test_participant"] not in r["validation_participants"]
        assert r["curves"] and "val_mean_angular_error_deg" in r["curves"][0]
    agg = json.loads((out / "aggregate.json").read_text())
    assert set(agg["model"]["per_participant"]) == set(PARTICIPANTS)
    assert set(agg["model"]["per_seed"]) == {"13", "42"}
    assert set(agg) == {"model", "model_median", "baseline"}
    assert len(list((out / "checkpoints").glob("*.pt"))) == 8
    with pytest.raises(FileExistsError):  # a run directory is never overwritten
        run_lopo(
            small_config(epochs=1),
            confirmed(),
            split_doc(),
            exclusions_doc(),
            crops_dir,
            tmp_path / "runs",
            split_path,
            model_factory=tiny_model,
            device=CPU,
            run_id="test",
        )


def test_missing_crop_files_stop_a_real_run(crops_dir, tmp_path):
    (crops_dir / "p03.npz").unlink()
    with pytest.raises(FileNotFoundError, match="p03"):
        run_lopo(
            small_config(),
            confirmed(),
            split_doc(),
            exclusions_doc(),
            crops_dir,
            tmp_path / "runs",
            tmp_path / "split.json",
            model_factory=tiny_model,
            device=CPU,
        )


def test_cli_dry_run_on_the_repository_config(capsys):
    assert train_gaze.main(["--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] and plan["runs"] == 45 and plan["training_allowed"]
    assert plan["refusal_reasons"] == []
