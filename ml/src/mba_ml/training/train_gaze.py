"""LOPO training and evaluation of the gaze CNN (MODEL_EVALUATION_PLAN.md §1, §2, §4).

    uv run python -m mba_ml.training.train_gaze --config ml/configs/gaze_resnet18.yaml --dry-run

- Folds come from the committed split file (data/splits/eye/mpiifacegaze_lopo.json), never re-drawn.
- Every fold runs with every seed in the config (default {13, 42, 2024}). Seeds set model
  initialisation, data order and augmentation; they never change the split.
- Model selection (early stopping) uses only the fold's validation participants. The test
  participant is predicted once, with the best validation weights.
- Baseline: the training-set mean gaze (`gaze_metrics.mean_gaze_baseline`), on the same test rows.
- Logged per run (§1): config and its hash, code commit, dataset MD5s, split-file hash, exclusion
  hash, preprocessing metadata, seed, metrics per fold and training curves.
- Gate: training refuses to start unless the recorded decisions allow crop generation (V1 signed
  off as "approved", not just provisionally, AND V2 confirmed), the same rule as the crop writer.
  Neither holds today, so only --dry-run works.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import random
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from mba_ml.data.registry import MPIIFACEGAZE
from mba_ml.data.verify import REPO_ROOT, data_dir
from mba_ml.evaluation.gaze_metrics import aggregate_lopo, mean_gaze_baseline, summarise_errors
from mba_ml.features.eye.mpiifacegaze_crops import (
    canonical_sha256,
    crop_generation_allowed,
    load_json,
    validate_exclusions,
)
from mba_ml.features.eye.mpiifacegaze_prep import check_splits
from mba_ml.models.gaze_net import ARCHITECTURES, build_gaze_model
from mba_ml.training.gaze_data import AugmentConfig, GazeCropDataset

DEFAULT_SEEDS = (13, 42, 2024)  # MODEL_EVALUATION_PLAN §1
LOSSES = ("l1", "mse")


class TrainingRefused(RuntimeError):
    """The recorded decisions do not allow training on the crops."""


@dataclass(frozen=True)
class GazeTrainConfig:
    """Training settings. Paths: data-root-relative (crops, runs) or repo-relative (metadata)."""

    arch: str = "resnet18"
    pretrained: bool = True
    image_size: int = 224
    epochs: int = 20
    batch_size: int = 64
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    loss: str = "l1"
    early_stopping_patience: int = 3
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    device: str = "auto"
    num_workers: int = 0
    save_checkpoints: bool = True
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    crops_dir: str = "processed/eye/mpiifacegaze"
    runs_dir: str = "runs/gaze_estimator"
    split_path: str = "data/splits/eye/mpiifacegaze_lopo.json"
    exclusions_path: str = "data/metadata/mpiifacegaze_exclusions.json"
    decisions_path: str = "data/metadata/mpiifacegaze_decisions.json"

    def __post_init__(self) -> None:
        if self.arch not in ARCHITECTURES:
            raise ValueError(f"arch must be one of {ARCHITECTURES}")
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}")
        if min(self.epochs, self.batch_size, self.early_stopping_patience, self.image_size) < 1:
            raise ValueError("epochs, batch_size, patience and image_size must be >= 1")
        if not (self.learning_rate > 0 and self.weight_decay >= 0):
            raise ValueError("learning_rate must be > 0 and weight_decay >= 0")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be distinct and non-empty")
        if self.device not in ("auto", "cpu", "mps", "cuda"):
            raise ValueError("device must be auto, cpu, mps or cuda")

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["seeds"] = list(self.seeds)
        d["augment"]["blur_sigma"] = list(self.augment.blur_sigma)
        return d

    def sha256(self) -> str:
        return canonical_sha256(self.to_dict())


def load_config(path: Path) -> GazeTrainConfig:
    """Read a YAML config; unknown keys are an error, missing keys take the defaults."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    known = {f.name for f in dataclasses.fields(GazeTrainConfig)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"unknown config keys: {unknown}")
    if "augment" in raw:
        aug = dict(raw["augment"] or {})
        if "blur_sigma" in aug:
            aug["blur_sigma"] = tuple(aug["blur_sigma"])
        raw["augment"] = AugmentConfig(**aug)
    if "seeds" in raw:
        raw["seeds"] = tuple(int(s) for s in raw["seeds"])
    return GazeTrainConfig(**raw)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_commit() -> dict:
    """Current commit and whether the working tree has changes (both None outside git)."""

    def run(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def _sha256_file(path: Path) -> str | None:
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def predict(model: nn.Module, dataset, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for x, _, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            out.append(model(x.to(device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 2), np.float32)


def train_fold(
    cfg: GazeTrainConfig,
    fold: dict,
    seed: int,
    crops_dir: Path,
    exclusions: set[tuple[str, str]],
    device: torch.device,
    model_factory: Callable[[], nn.Module] | None = None,
    checkpoint_path: Path | None = None,
) -> dict:
    """Train on fold["train"], select the epoch on fold["validation"], test once on fold["test"]."""
    parts = [set(fold[k]) for k in ("train", "validation", "test")]
    if any(a & b for i, a in enumerate(parts) for b in parts[i + 1 :]):
        raise ValueError(f"fold {fold['fold']}: a participant is in two partitions")
    seed_everything(seed)
    train = GazeCropDataset(crops_dir, fold["train"], exclusions, cfg.augment, seed)
    val = GazeCropDataset(crops_dir, fold["validation"], exclusions)
    test = GazeCropDataset(crops_dir, fold["test"], exclusions)
    for ds in (train, val, test):
        size = ds.image(0).shape[0] if len(ds) else cfg.image_size
        if size != cfg.image_size:
            raise ValueError(f"crops are {size} px, config expects {cfg.image_size}")

    model = (model_factory or (lambda: build_gaze_model(cfg.arch, cfg.pretrained)))().to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    criterion = nn.L1Loss() if cfg.loss == "l1" else nn.MSELoss()
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        train,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=cfg.num_workers,
    )

    curves, best, best_state, stale = [], None, None, 0
    for epoch in range(cfg.epochs):
        train.set_epoch(epoch)
        model.train()
        total, count = 0.0, 0
        for x, y, _ in loader:
            optimiser.zero_grad()
            loss = criterion(model(x.to(device)), y.to(device))
            loss.backward()
            optimiser.step()
            total += loss.item() * len(x)
            count += len(x)
        val_error = summarise_errors(predict(model, val, cfg.batch_size, device), val.targets)[
            "mean_angular_error_deg"
        ]
        curves.append(
            {
                "epoch": epoch,
                "train_loss": total / max(count, 1),
                "val_mean_angular_error_deg": val_error,
            }
        )
        if best is None or val_error < best["val_mean_angular_error_deg"]:
            best = {"epoch": epoch, "val_mean_angular_error_deg": val_error}
            best_state, stale = copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= cfg.early_stopping_patience:
                break

    model.load_state_dict(best_state)
    prediction = predict(model, test, cfg.batch_size, device)  # the only use of the test fold
    baseline = np.repeat(mean_gaze_baseline(train.targets)[None], len(test), axis=0)
    result = {
        "fold": int(fold["fold"]),
        "seed": int(seed),
        "test_participant": fold["test"][0] if len(fold["test"]) == 1 else list(fold["test"]),
        "validation_participants": list(fold["validation"]),
        "rows": {"train": len(train), "validation": len(val), "test": len(test)},
        "excluded_rows_dropped": {
            "train": train.excluded_dropped,
            "validation": val.excluded_dropped,
            "test": test.excluded_dropped,
        },
        "best_epoch": best["epoch"],
        "best_val_mean_angular_error_deg": best["val_mean_angular_error_deg"],
        "epochs_run": len(curves),
        "curves": curves,
        "test": summarise_errors(prediction, test.targets),
        "baseline_test": summarise_errors(baseline, test.targets),
        "baseline_prediction_pitch_yaw_deg": baseline[0].tolist() if len(test) else None,
    }
    if test.flagged.any():
        result["test_flagged"] = summarise_errors(
            prediction[test.flagged], test.targets[test.flagged]
        )
        result["test_unflagged"] = summarise_errors(
            prediction[~test.flagged], test.targets[~test.flagged]
        )
    if checkpoint_path is not None and cfg.save_checkpoints:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": best_state,
                "config": cfg.to_dict(),
                "fold": result["fold"],
                "seed": seed,
                "best_epoch": best["epoch"],
            },
            checkpoint_path,
        )
    return result


def run_log(cfg: GazeTrainConfig, split_path: Path, exclusions_doc: dict, crops_dir: Path) -> dict:
    meta = crops_dir / "preprocess_meta.json"
    return {
        "task": "gaze_estimator (MPIIFaceGaze LOPO)",
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": cfg.to_dict(),
        "config_sha256": cfg.sha256(),
        "code": git_commit(),
        "dataset_md5": {a.name: a.md5 for a in MPIIFACEGAZE.archives},
        "split_file": {"path": cfg.split_path, "sha256": _sha256_file(split_path)},
        "exclusions": {
            "path": cfg.exclusions_path,
            "canonical_sha256": canonical_sha256(exclusions_doc),
            "ids": len(validate_exclusions(exclusions_doc)),
        },
        "preprocessing_meta": {"path": str(meta), "sha256": _sha256_file(meta)},
        "torch": torch.__version__,
    }


def run_lopo(
    cfg: GazeTrainConfig,
    decisions: dict,
    split: dict,
    exclusions_doc: dict,
    crops_dir: Path,
    runs_dir: Path,
    split_path: Path,
    dry_run: bool = False,
    model_factory: Callable[[], nn.Module] | None = None,
    device: torch.device | None = None,
    run_id: str | None = None,
) -> dict:
    """Every fold and seed; writes run.json, results.jsonl and aggregate.json to runs_dir/run_id."""
    folds = split["folds"]
    check_splits(folds, split["participants"])
    exclusions = validate_exclusions(exclusions_doc)
    missing = [p for p in split["participants"] if not (Path(crops_dir) / f"{p}.npz").is_file()]
    allowed, reasons = crop_generation_allowed(decisions)
    plan = {
        "folds": len(folds),
        "seeds": list(cfg.seeds),
        "runs": len(folds) * len(cfg.seeds),
        "missing_crop_files": missing,
        "training_allowed": allowed,
        "refusal_reasons": reasons,
    }
    if dry_run:
        return {"dry_run": True, **plan}
    if not allowed:
        raise TrainingRefused("; ".join(reasons))
    if missing:
        raise FileNotFoundError(f"crop files missing for {missing}")

    device = device or resolve_device(cfg.device)
    run_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = Path(runs_dir) / run_id
    out.mkdir(parents=True, exist_ok=False)
    log = {
        **run_log(cfg, split_path, exclusions_doc, Path(crops_dir)),
        "run_id": run_id,
        "device": str(device),
        "plan": plan,
        "status": "running",
    }
    (out / "run.json").write_text(json.dumps(log, indent=1) + "\n")
    results = []
    with (out / "results.jsonl").open("w") as f:
        for seed in cfg.seeds:
            for fold in folds:
                ckpt = out / "checkpoints" / f"fold{fold['fold']:02d}_seed{seed}.pt"
                r = train_fold(
                    cfg, fold, seed, Path(crops_dir), exclusions, device, model_factory, ckpt
                )
                results.append(r)
                f.write(json.dumps(r) + "\n")
                f.flush()
    aggregate = {
        "model": aggregate_lopo(results),
        "model_median": aggregate_lopo(results, "median_angular_error_deg"),
        "baseline": aggregate_lopo([{**r, "test": r["baseline_test"]} for r in results]),
    }
    (out / "aggregate.json").write_text(json.dumps(aggregate, indent=1) + "\n")
    log |= {
        "status": "complete",
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (out / "run.json").write_text(json.dumps(log, indent=1) + "\n")
    return {"run_dir": str(out), "aggregate": aggregate, "runs": len(results)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LOPO training of the gaze CNN")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "ml/configs/gaze_resnet18.yaml")
    parser.add_argument(
        "--dry-run", action="store_true", help="check the gate, split and crop files; train nothing"
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    split_path = REPO_ROOT / cfg.split_path
    summary = run_lopo(
        cfg,
        decisions=load_json(REPO_ROOT / cfg.decisions_path),
        split=load_json(split_path),
        exclusions_doc=load_json(REPO_ROOT / cfg.exclusions_path),
        crops_dir=data_dir() / cfg.crops_dir,
        runs_dir=data_dir() / cfg.runs_dir,
        split_path=split_path,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
