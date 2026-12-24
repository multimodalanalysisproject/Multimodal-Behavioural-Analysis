"""Revised, compute-reduced gaze LOPO: frozen ResNet-18 features + MLP head.

Method and every deviation from the approved fine-tuning plan: GAZE_FROZEN_HEAD_METHOD.md.
Config: ml/configs/gaze_resnet18_frozen_head.yaml (the approved gaze_resnet18.yaml is untouched).

    python -m mba_ml.training.gaze_frozen_head bench   [--n 500]  # time extraction, project total
    python -m mba_ml.training.gaze_frozen_head extract            # cache features (resumable)
    python -m mba_ml.training.gaze_frozen_head verify             # counts, NaNs, label alignment
    python -m mba_ml.training.gaze_frozen_head lopo               # 15 folds (resumable)
    python -m mba_ml.training.gaze_frozen_head final              # all-participant head + export

- Same crops, exclusions (re-applied by `GazeCropDataset`), pixel normalisation and committed
  split file as the approved method. No augmentation of any kind (no flip was ever used).
- Per fold: 12 training, 2 validation (split file's cyclic rule), 1 test participant. Feature and
  label standardisation are fitted on the 12 training participants only. Early stopping and the
  best epoch use validation mean angular error only; the test participant is predicted once.
- Baseline per fold: training-set mean gaze (`mean_gaze_baseline`), on the same test rows.
- The final head (all 15 participants, epochs = median best epoch) is for deployment only; its
  expected performance is the LOPO result, never its own training error.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from mba_ml.data.verify import REPO_ROOT, data_dir
from mba_ml.evaluation.gaze_metrics import aggregate_lopo, mean_gaze_baseline, summarise_errors
from mba_ml.features.eye.mpiifacegaze_crops import (
    canonical_sha256,
    crop_generation_allowed,
    load_json,
    validate_exclusions,
)
from mba_ml.features.eye.mpiifacegaze_prep import check_splits
from mba_ml.models.gaze_frozen import (
    ARCH,
    FEATURE_DIM,
    FrozenGazeModel,
    GazeHead,
    HeadRegressor,
    Standardiser,
    build_backbone,
)
from mba_ml.training.gaze_data import GazeCropDataset, load_participant
from mba_ml.training.train_gaze import TrainingRefused, git_commit

CONFIG_PATH = REPO_ROOT / "ml/configs/gaze_resnet18_frozen_head.yaml"
FEATURES_VERSION = 1


@dataclass(frozen=True)
class FrozenHeadConfig:
    arch: str = ARCH
    backbone: str = "resnet18"
    image_size: int = 224
    extract_device: str = "mps"
    extract_batch_size: int = 256
    head_hidden: int = 256
    head_dropout: float = 0.1
    epochs: int = 50
    early_stopping_patience: int = 5
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    loss: str = "l1"
    seed: int = 13
    head_device: str = "cpu"
    augmentation: str = "none"
    crops_dir: str = "processed/eye/mpiifacegaze"
    features_dir: str = "processed/eye/mpiifacegaze_features_resnet18"
    runs_dir: str = "runs/gaze_estimator_frozen_head"
    split_path: str = "data/splits/eye/mpiifacegaze_lopo.json"
    exclusions_path: str = "data/metadata/mpiifacegaze_exclusions.json"
    decisions_path: str = "data/metadata/mpiifacegaze_decisions.json"

    def __post_init__(self) -> None:
        if self.arch != ARCH or self.backbone != "resnet18":
            raise ValueError(f"arch must be {ARCH} with a resnet18 backbone")
        if self.loss not in ("l1", "mse"):
            raise ValueError("loss must be l1 or mse")
        if self.augmentation != "none":
            raise ValueError("cached features cannot be augmented")
        if min(self.epochs, self.early_stopping_patience, self.batch_size, self.head_hidden) < 1:
            raise ValueError("epochs, patience, batch_size and head_hidden must be >= 1")
        if not (self.learning_rate > 0 and self.weight_decay >= 0 and 0 <= self.head_dropout < 1):
            raise ValueError("bad learning_rate, weight_decay or head_dropout")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def sha256(self) -> str:
        return canonical_sha256(self.to_dict())


def load_config(path: Path = CONFIG_PATH) -> FrozenHeadConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = sorted(set(raw) - {f.name for f in dataclasses.fields(FrozenHeadConfig)})
    if unknown:
        raise ValueError(f"unknown config keys: {unknown}")
    return FrozenHeadConfig(**raw)


def sha256_file(path: Path) -> str | None:
    path = Path(path)
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def resolve_device(name: str) -> torch.device:
    if name == "mps" and not torch.backends.mps.is_available():
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


@dataclass
class Paths:
    crops: Path
    features: Path
    runs: Path
    split: Path
    exclusions: Path
    decisions: Path

    @classmethod
    def from_config(cls, cfg: FrozenHeadConfig, root: Path | None = None) -> Paths:
        root = Path(root) if root else data_dir()
        return cls(
            root / cfg.crops_dir,
            root / cfg.features_dir,
            root / cfg.runs_dir,
            REPO_ROOT / cfg.split_path,
            REPO_ROOT / cfg.exclusions_path,
            REPO_ROOT / cfg.decisions_path,
        )


def _gate(paths: Paths) -> None:
    allowed, reasons = crop_generation_allowed(load_json(paths.decisions))
    if not allowed:
        raise TrainingRefused("; ".join(reasons))


def backbone_weights_info() -> dict:
    from torchvision.models import ResNet18_Weights

    url = ResNet18_Weights.IMAGENET1K_V1.url
    path = Path(torch.hub.get_dir()) / "checkpoints" / url.rsplit("/", 1)[-1]
    return {"weights": "torchvision ResNet18_Weights.IMAGENET1K_V1", "url": url,
            "sha256": sha256_file(path)}  # fmt: skip


# ----------------------------------------------------------------------------- extraction


def _extract_dataset(ds, backbone: nn.Module, device: torch.device, batch: int) -> np.ndarray:
    out = []
    with torch.inference_mode():
        for x, _, _ in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0):
            out.append(backbone(x.to(device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, FEATURE_DIM), np.float32)


def bench(cfg: FrozenHeadConfig, paths: Paths, n: int = 500) -> dict:
    """Time feature extraction on the first n crops of the first participant; project the total."""
    split = load_json(paths.split)
    exclusions = validate_exclusions(load_json(paths.exclusions))
    pid = split["participants"][0]
    ds = GazeCropDataset(paths.crops, [pid], exclusions)
    sub = torch.utils.data.Subset(ds, range(min(n, len(ds))))
    device = resolve_device(cfg.extract_device)
    backbone = build_backbone(pretrained=True).to(device)
    _extract_dataset(torch.utils.data.Subset(ds, range(64)), backbone, device, 64)  # warm-up
    t0 = time.perf_counter()
    feats = _extract_dataset(sub, backbone, device, cfg.extract_batch_size)
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - t0
    total = sum(split["rows_per_participant"].values())
    rate = len(sub) / elapsed
    return {"device": str(device), "images": len(sub), "seconds": round(elapsed, 2),
            "images_per_s": round(rate, 1), "total_rows_before_exclusions": total,
            "projected_extraction_s": round(total / rate, 1),
            "finite": bool(np.isfinite(feats).all())}  # fmt: skip


def extract(cfg: FrozenHeadConfig, paths: Paths, log=print) -> dict:
    """One features file per participant, written atomically; existing valid files are kept."""
    _gate(paths)
    split = load_json(paths.split)
    exclusions_doc = load_json(paths.exclusions)
    exclusions = validate_exclusions(exclusions_doc)
    paths.features.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.extract_device)
    backbone = None
    per_pid = {}
    t_start = time.perf_counter()
    for pid in split["participants"]:
        out = paths.features / f"{pid}.npz"
        ds = GazeCropDataset(paths.crops, [pid], exclusions)
        if out.is_file():
            with np.load(out, allow_pickle=False) as z:
                if len(z["features"]) == len(ds) and z["features"].shape[1] == FEATURE_DIM:
                    per_pid[pid] = {"rows": len(ds), "seconds": None, "reused": True}
                    log(f"{pid}: kept existing {out.name} ({len(ds)} rows)")
                    continue
        if backbone is None:
            backbone = build_backbone(pretrained=True).to(device)
        t0 = time.perf_counter()
        feats = _extract_dataset(ds, backbone, device, cfg.extract_batch_size)
        seconds = time.perf_counter() - t0
        tmp = out.with_name(out.stem + ".tmp.npz")
        np.savez(
            tmp,
            features=feats.astype(np.float32),
            gaze_pitch_yaw_deg=ds.targets.astype(np.float32),
            participant=np.array([pid] * len(ds)),
            image_path=np.array([p for _, p in ds.ids]),
            flagged=ds.flagged,
        )
        os.replace(tmp, out)
        per_pid[pid] = {"rows": len(ds), "excluded_dropped": ds.excluded_dropped,
                        "seconds": round(seconds, 2), "reused": False}  # fmt: skip
        log(f"{pid}: {len(ds)} rows in {seconds:.1f} s")
    meta_path = paths.crops / "preprocess_meta.json"
    meta = {
        "features_version": FEATURES_VERSION,
        "written": _now(),
        "config_sha256": cfg.sha256(),
        "backbone": backbone_weights_info(),
        "backbone_mode": "eval() (BatchNorm frozen), torch.inference_mode(), fc removed",
        "feature": "global-average-pooled 512-d ResNet-18 output, float32",
        "device": str(device),
        "torch": torch.__version__,
        "preprocessing_meta": {"path": str(meta_path), "sha256": sha256_file(meta_path)},
        "exclusions_canonical_sha256": canonical_sha256(exclusions_doc),
        "split_sha256": sha256_file(paths.split),
        "augmentation": "none",
        "participants": per_pid,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    _atomic_write_text(paths.features / "features_meta.json", json.dumps(meta, indent=1) + "\n")
    return meta


def load_features(paths: Paths, pid: str) -> dict:
    with np.load(paths.features / f"{pid}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def verify_features(cfg: FrozenHeadConfig, paths: Paths, n_recompute: int = 32) -> dict:
    """Counts vs the crop files minus exclusions, finiteness, and label/feature alignment."""
    split = load_json(paths.split)
    exclusions = validate_exclusions(load_json(paths.exclusions))
    rng = np.random.default_rng(0)
    device = resolve_device("cpu")
    backbone = build_backbone(pretrained=True).to(device)
    report, problems = {}, []
    for pid in split["participants"]:
        f = load_features(paths, pid)
        crops = load_participant(paths.crops / f"{pid}.npz")
        keep = np.array([(pid, str(p)) not in exclusions for p in crops["image_path"]], bool)
        n = int(keep.sum())
        row = {"rows_in_crops": len(keep), "excluded": int((~keep).sum()), "rows": n,
               "features": int(len(f["features"]))}  # fmt: skip
        if len(f["features"]) != n or f["features"].shape[1] != FEATURE_DIM:
            problems.append(f"{pid}: {len(f['features'])} feature rows, expected {n}")
        if not (np.isfinite(f["features"]).all() and np.isfinite(f["gaze_pitch_yaw_deg"]).all()):
            problems.append(f"{pid}: non-finite values")
        if set(f["participant"].tolist()) != {pid}:
            problems.append(f"{pid}: participant column mismatch")
        # labels: independent lookup by image path in the crop file
        index = {str(p): i for i, p in enumerate(crops["image_path"])}
        rows = np.array([index[str(p)] for p in f["image_path"]])
        label_ok = np.array_equal(
            f["gaze_pitch_yaw_deg"], crops["gaze_pitch_yaw_deg"][rows].astype(np.float32)
        )
        excluded_leak = any((pid, str(p)) in exclusions for p in f["image_path"])
        # features: recompute a random sample on CPU from the crop at that image path
        pick = rng.choice(len(rows), size=min(n_recompute, len(rows)), replace=False)
        ds = GazeCropDataset(paths.crops, [pid], exclusions)
        if [p for _, p in ds.ids] != [str(p) for p in f["image_path"]]:
            problems.append(f"{pid}: sample order differs from the dataset")
        fresh = _extract_dataset(torch.utils.data.Subset(ds, pick.tolist()), backbone, device, 64)
        cached = f["features"][pick]
        cos = (fresh * cached).sum(1) / (
            np.linalg.norm(fresh, axis=1) * np.linalg.norm(cached, axis=1)
        )
        rel = np.abs(fresh - cached).max() / max(np.abs(cached).max(), 1e-12)
        row |= {"labels_match_crop_file": bool(label_ok), "excluded_ids_present": excluded_leak,
                "recomputed": len(pick), "min_cosine_vs_cpu": float(cos.min()),
                "max_rel_diff_vs_cpu": float(rel)}  # fmt: skip
        if not label_ok:
            problems.append(f"{pid}: labels do not match the crop file")
        if excluded_leak:
            problems.append(f"{pid}: an excluded image is present")
        if cos.min() < 0.9999:
            problems.append(f"{pid}: cached features differ from a CPU recompute")
        report[pid] = row
    return {"verified": _now(), "ok": not problems, "problems": problems,
            "total_rows": sum(r["rows"] for r in report.values()),
            "participants": report}  # fmt: skip


# ----------------------------------------------------------------------------- head training


def _stack(features: dict, pids: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    x = np.concatenate([features[p]["features"] for p in pids]).astype(np.float32)
    y = np.concatenate([features[p]["gaze_pitch_yaw_deg"] for p in pids]).astype(np.float32)
    flagged = np.concatenate([features[p]["flagged"] for p in pids]).astype(bool)
    ids = [(p, str(s)) for p in pids for s in features[p]["image_path"]]
    return x, y, flagged, ids


def fit_regressor(cfg: FrozenHeadConfig, x_train: np.ndarray, y_train: np.ndarray) -> HeadRegressor:
    """Fresh head; standardisation statistics from the given (training) rows only."""
    f_std = x_train.std(0)
    f_std = np.where(f_std > 1e-6, f_std, 1.0)
    l_std = y_train.std(0)
    return HeadRegressor(
        GazeHead(cfg.head_hidden, cfg.head_dropout),
        Standardiser(torch.from_numpy(x_train.mean(0)), torch.from_numpy(f_std)),
        Standardiser(torch.from_numpy(y_train.mean(0)), torch.from_numpy(l_std)),
    )


def _predict(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        return model(torch.from_numpy(x).to(device)).double().cpu().numpy()


def train_head(
    cfg: FrozenHeadConfig,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    epochs: int | None = None,
) -> tuple[HeadRegressor, list[dict], dict | None]:
    """Early stopping on validation mean angular error when validation rows are given;
    otherwise exactly `epochs` epochs. Returns the best (or last) model, curves and best."""
    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.head_device)
    model = fit_regressor(cfg, x_train, y_train).to(device)
    optimiser = torch.optim.AdamW(
        model.head.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    criterion = nn.L1Loss() if cfg.loss == "l1" else nn.MSELoss()
    xt, yt = torch.from_numpy(x_train).to(device), torch.from_numpy(y_train).to(device)
    generator = torch.Generator().manual_seed(cfg.seed)
    n_epochs = cfg.epochs if epochs is None else int(epochs)
    curves, best, best_state, stale = [], None, None, 0
    for epoch in range(n_epochs):
        model.train()
        order = torch.randperm(len(xt), generator=generator).to(device)
        total = 0.0
        for start in range(0, len(xt), cfg.batch_size):
            idx = order[start : start + cfg.batch_size]
            optimiser.zero_grad()
            loss = criterion(model(xt[idx]), yt[idx])  # degrees
            loss.backward()
            optimiser.step()
            total += loss.item() * len(idx)
        entry = {"epoch": epoch, "train_loss": total / len(xt)}
        if x_val is not None:
            val_error = summarise_errors(_predict(model, x_val, device), y_val)[
                "mean_angular_error_deg"
            ]
            entry["val_mean_angular_error_deg"] = val_error
            if best is None or val_error < best["val_mean_angular_error_deg"]:
                best = {"epoch": epoch, "val_mean_angular_error_deg": val_error}
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
        curves.append(entry)
        if x_val is not None and stale >= cfg.early_stopping_patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.cpu().eval(), curves, best


def run_fold(cfg: FrozenHeadConfig, fold: dict, features: dict) -> tuple[dict, HeadRegressor, dict]:
    parts = [set(fold[k]) for k in ("train", "validation", "test")]
    overlap = [sorted(a & b) for i, a in enumerate(parts) for b in parts[i + 1 :]]
    if any(overlap):
        raise ValueError(f"fold {fold['fold']}: participant overlap {overlap}")
    if len(fold["test"]) != 1 or len(fold["validation"]) != 2 or len(fold["train"]) != 12:
        raise ValueError(f"fold {fold['fold']}: expected 12 train, 2 validation, 1 test")
    x_tr, y_tr, _, ids_tr = _stack(features, fold["train"])
    x_va, y_va, _, ids_va = _stack(features, fold["validation"])
    x_te, y_te, fl_te, ids_te = _stack(features, fold["test"])
    if {i[0] for i in ids_tr} & ({i[0] for i in ids_va} | {i[0] for i in ids_te}):
        raise ValueError("row-level participant overlap")
    t0 = time.perf_counter()
    model, curves, best = train_head(cfg, x_tr, y_tr, x_va, y_va)
    prediction = _predict(model, x_te, torch.device("cpu"))  # the only use of the test fold
    baseline = np.repeat(mean_gaze_baseline(y_tr)[None], len(y_te), axis=0)
    result = {
        "fold": int(fold["fold"]),
        "seed": int(cfg.seed),
        "test_participant": fold["test"][0],
        "validation_participants": list(fold["validation"]),
        "train_participants": list(fold["train"]),
        "rows": {"train": len(y_tr), "validation": len(y_va), "test": len(y_te)},
        "best_epoch": best["epoch"],
        "best_val_mean_angular_error_deg": best["val_mean_angular_error_deg"],
        "epochs_run": len(curves),
        "stopped_early": len(curves) < cfg.epochs,
        "curves": curves,
        "test": summarise_errors(prediction, y_te),
        "baseline_test": summarise_errors(baseline, y_te),
        "baseline_prediction_pitch_yaw_deg": baseline[0].tolist(),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    if fl_te.any():
        result["test_flagged"] = summarise_errors(prediction[fl_te], y_te[fl_te])
        result["test_unflagged"] = summarise_errors(prediction[~fl_te], y_te[~fl_te])
    arrays = {
        "image_path": np.array([s for _, s in ids_te]),
        "participant": np.array([p for p, _ in ids_te]),
        "true_pitch_yaw_deg": y_te,
        "pred_pitch_yaw_deg": prediction.astype(np.float32),
        "baseline_pitch_yaw_deg": baseline.astype(np.float32),
        "flagged": fl_te,
    }
    return result, model, arrays


def _run_log(cfg: FrozenHeadConfig, paths: Paths, run_id: str) -> dict:
    return {
        "task": "gaze_estimator, revised frozen-backbone method (MPIIFaceGaze LOPO)",
        "method_doc": "documentation/GAZE_FROZEN_HEAD_METHOD.md",
        "run_id": run_id,
        "started": _now(),
        "config": cfg.to_dict(),
        "config_sha256": cfg.sha256(),
        "config_path": str(CONFIG_PATH.relative_to(REPO_ROOT)),
        "code": git_commit(),
        "split_file": {"path": cfg.split_path, "sha256": sha256_file(paths.split)},
        "exclusions": {"path": cfg.exclusions_path,
                       "canonical_sha256": canonical_sha256(load_json(paths.exclusions))},
        "features_meta_sha256": sha256_file(paths.features / "features_meta.json"),
        "torch": torch.__version__,
        "status": "running",
    }  # fmt: skip


def run_lopo(cfg: FrozenHeadConfig, paths: Paths, run_id: str = "lopo_seed13", log=print) -> dict:
    """All 15 folds; each fold's outputs are saved as it finishes and skipped on restart."""
    _gate(paths)
    split = load_json(paths.split)
    check_splits(split["folds"], split["participants"])
    out = paths.runs / run_id
    out.mkdir(parents=True, exist_ok=True)
    run_path = out / "run.json"
    fresh = _run_log(cfg, paths, run_id)
    if run_path.is_file():
        previous = json.loads(run_path.read_text())
        for key in ("config_sha256", "features_meta_sha256", "split_file", "exclusions"):
            if previous.get(key) != fresh.get(key):
                raise RuntimeError(f"{run_path}: {key} changed; use a new run id")
        log_doc = previous | {"resumed": [*previous.get("resumed", []), _now()]}
    else:
        log_doc = fresh
    _atomic_write_text(run_path, json.dumps(log_doc, indent=1) + "\n")
    features = {p: load_features(paths, p) for p in split["participants"]}
    results = []
    t0 = time.perf_counter()
    for fold in split["folds"]:
        fdir = out / "folds" / f"fold{fold['fold']:02d}"
        done = fdir / "metrics.json"
        if done.is_file():
            results.append(json.loads(done.read_text()))
            log(f"fold {fold['fold']:2d}: already complete, skipped")
            continue
        result, model, arrays = run_fold(cfg, fold, features)
        fdir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state_dict": model.state_dict(), "arch": ARCH, "head_hidden": cfg.head_hidden,
             "head_dropout": cfg.head_dropout, "config": cfg.to_dict(), "fold": result["fold"],
             "seed": cfg.seed, "best_epoch": result["best_epoch"],
             "note": "evaluation-only fold head (input: cached ResNet-18 features)"},
            fdir / "checkpoint.pt",
        )  # fmt: skip
        np.savez(fdir / "predictions.npz", **arrays)
        lines = ["epoch,train_loss,val_mean_angular_error_deg"] + [
            f"{c['epoch']},{c['train_loss']:.6f},{c['val_mean_angular_error_deg']:.6f}"
            for c in result["curves"]
        ]
        (fdir / "epochs.csv").write_text("\n".join(lines) + "\n")
        result["checkpoint_sha256"] = sha256_file(fdir / "checkpoint.pt")
        _atomic_write_text(done, json.dumps(result, indent=1) + "\n")  # completion marker
        results.append(result)
        log(f"fold {fold['fold']:2d} test {result['test_participant']}: "
            f"{result['test']['mean_angular_error_deg']:.2f} deg (baseline "
            f"{result['baseline_test']['mean_angular_error_deg']:.2f}), best epoch "
            f"{result['best_epoch']}, {result['epochs_run']} epochs, "
            f"{result['seconds']} s")  # fmt: skip
    with (out / "results.jsonl").open("w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    aggregate = {
        "model": aggregate_lopo(results),
        "model_median": aggregate_lopo(results, "median_angular_error_deg"),
        "baseline": aggregate_lopo([{**r, "test": r["baseline_test"]} for r in results]),
        "folds": len(results),
        "seeds": [cfg.seed],
    }
    _atomic_write_text(out / "aggregate.json", json.dumps(aggregate, indent=1) + "\n")
    log_doc = json.loads(run_path.read_text()) | {
        "status": "complete" if len(results) == len(split["folds"]) else "incomplete",
        "finished": _now(),
        "folds_completed": len(results),
        "lopo_elapsed_this_session_s": round(time.perf_counter() - t0, 2),
    }
    _atomic_write_text(run_path, json.dumps(log_doc, indent=1) + "\n")
    return {"run_dir": str(out), "aggregate": aggregate, "folds": len(results)}


def median_best_epochs(results: list[dict]) -> int:
    """Epoch count for the final head: median over folds of (best epoch index + 1), half up."""
    return int(math.floor(float(np.median([r["best_epoch"] + 1 for r in results])) + 0.5))


def train_final(cfg: FrozenHeadConfig, paths: Paths, run_id: str = "lopo_seed13") -> dict:
    """Head on all 15 participants for the median best epoch count; export one inference model."""
    _gate(paths)
    out = paths.runs / run_id
    run = json.loads((out / "run.json").read_text())
    if run.get("status") != "complete":
        raise RuntimeError("LOPO is not complete; the final head needs all 15 best epochs")
    results = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    split = load_json(paths.split)
    features = {p: load_features(paths, p) for p in split["participants"]}
    x, y, _, _ = _stack(features, split["participants"])
    epochs = median_best_epochs(results)
    regressor, curves, _ = train_head(cfg, x, y, epochs=epochs)
    model = FrozenGazeModel(build_backbone(pretrained=True), regressor).eval()
    fdir = out / "final"
    fdir.mkdir(parents=True, exist_ok=True)
    aggregate = json.loads((out / "aggregate.json").read_text())
    crop_meta = load_json(paths.crops / "preprocess_meta.json")
    norm = crop_meta.get("normalisation")
    doc = {
        "arch": ARCH,
        "state_dict": model.state_dict(),
        "head_hidden": cfg.head_hidden,
        "head_dropout": cfg.head_dropout,
        "input": "(N, 3, 224, 224) float32 RGB, [0,1] then ImageNet mean/std",
        "output": "(N, 2) pitch, yaw in degrees, normalised camera frame",
        "normalisation": norm,
        "v1_canonical_sha256": (crop_meta.get("decisions") or {}).get("v1_canonical_sha256"),
        "config": cfg.to_dict(),
        "config_sha256": cfg.sha256(),
        "epochs": epochs,
        "epochs_rule": "median over the 15 LOPO folds of (validation-selected best epoch + 1)",
        "trained_on": split["participants"],
        "rows": len(y),
        "seed": cfg.seed,
        "expected_performance": {
            "source": "LOPO (15 folds, seed 13); the final head's own training error is not "
            "an accuracy estimate",
            "mean_angular_error_deg": aggregate["model"]["across_participants"],
            "median_angular_error_deg": aggregate["model_median"]["across_participants"],
            "baseline_mean_angular_error_deg": aggregate["baseline"]["across_participants"],
        },
        "code": git_commit(),
        "lopo_run_id": run_id,
        "written": _now(),
    }
    torch.save(doc, fdir / "model.pt")
    lines = ["epoch,train_loss"] + [f"{c['epoch']},{c['train_loss']:.6f}" for c in curves]
    (fdir / "epochs.csv").write_text("\n".join(lines) + "\n")
    summary = {k: v for k, v in doc.items() if k != "state_dict"}
    summary["model_sha256"] = sha256_file(fdir / "model.pt")
    _atomic_write_text(fdir / "final.json", json.dumps(summary, indent=1, default=str) + "\n")
    return summary


def load_final_model(path: Path) -> tuple[FrozenGazeModel, dict]:
    """Rebuild the exported inference model (no download: the backbone weights are inside)."""
    from mba_ml.models.gaze_frozen import build_frozen_gaze_model

    doc = torch.load(Path(path), map_location="cpu", weights_only=False)
    if doc.get("arch") != ARCH:
        raise ValueError(f"{path}: not a {ARCH} model")
    model = build_frozen_gaze_model(doc["head_hidden"], doc["head_dropout"], pretrained=False)
    model.load_state_dict(doc["state_dict"])
    return model.eval(), {k: v for k, v in doc.items() if k != "state_dict"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["bench", "extract", "verify", "lopo", "final"])
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--run-id", default="lopo_seed13")
    parser.add_argument("--n", type=int, default=500, help="bench: images to time")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    paths = Paths.from_config(cfg)
    t0 = time.perf_counter()
    if args.command == "bench":
        result = bench(cfg, paths, args.n)
    elif args.command == "extract":
        result = extract(cfg, paths)
    elif args.command == "verify":
        result = verify_features(cfg, paths)
        _atomic_write_text(
            paths.features / "verification.json", json.dumps(result, indent=1) + "\n"
        )
    elif args.command == "lopo":
        result = run_lopo(cfg, paths, args.run_id)
    else:
        result = train_final(cfg, paths, args.run_id)
    result = {"command": args.command, "wall_s": round(time.perf_counter() - t0, 2), **result}
    print(json.dumps(result, indent=1, default=str))
    return 0 if result.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
