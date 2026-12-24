"""Run 2: frozen ResNet-18 layer4 maps (512x7x7, float16 cache) + spatial head, LOPO.

Method, deviations and results: GAZE_FROZEN_HEAD_METHOD.md (Run 2).
Config: ml/configs/gaze_resnet18_spatial_head.yaml.

    python -m mba_ml.training.gaze_spatial_head bench [--n 500]
    python -m mba_ml.training.gaze_spatial_head extract      # resumable, one file per participant
    python -m mba_ml.training.gaze_spatial_head verify       # counts, labels, NaNs, Run 1 match
    python -m mba_ml.training.gaze_spatial_head pilot        # folds 0, 5, 10; validation only
    python -m mba_ml.training.gaze_spatial_head lopo         # 15 folds, needs `head:` set
    python -m mba_ml.training.gaze_spatial_head final        # all-participant head + export

Same crops, exclusions, split file, seed, gaze format, metrics and baseline as Run 1. Channel
and label standardisation are fitted on training participants only. Early stopping and the head
choice use validation angular error only. The pilot never predicts a test participant.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import resource
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Subset

from mba_ml.data.verify import REPO_ROOT, data_dir
from mba_ml.evaluation.gaze_metrics import aggregate_lopo, mean_gaze_baseline, summarise_errors
from mba_ml.features.eye.mpiifacegaze_crops import (
    canonical_sha256,
    load_json,
    validate_exclusions,
)
from mba_ml.features.eye.mpiifacegaze_prep import check_splits
from mba_ml.models.gaze_frozen import Standardiser
from mba_ml.models.gaze_spatial import (
    ARCH,
    MAP_SHAPE,
    FrozenSpatialGazeModel,
    SpatialHead,
    SpatialRegressor,
    build_trunk,
)
from mba_ml.training.gaze_data import GazeCropDataset, load_participant
from mba_ml.training.gaze_frozen_head import (
    _atomic_write_text,
    _gate,
    _now,
    backbone_weights_info,
    resolve_device,
    sha256_file,
)
from mba_ml.training.train_gaze import git_commit

CONFIG_PATH = REPO_ROOT / "ml/configs/gaze_resnet18_spatial_head.yaml"
HEAD_KEYS = ("conv_channels", "spatial_dropout", "dropout", "hidden", "weight_decay")


@dataclass(frozen=True)
class SpatialConfig:
    backbone: str = "resnet18"
    image_size: int = 224
    extract_device: str = "mps"
    extract_batch_size: int = 128
    map_dtype: str = "float16"
    head_device: str = "mps"
    epochs: int = 50
    early_stopping_patience: int = 5
    batch_size: int = 256
    learning_rate: float = 1e-3
    loss: str = "l1"
    seed: int = 13
    augmentation: str = "none"
    pilot_folds: tuple[int, ...] = (0, 5, 10)
    pilot_gate_deg: float = 1.0
    pilot_heads: dict = field(default_factory=dict)
    head: dict | None = None
    crops_dir: str = "processed/eye/mpiifacegaze"
    features_dir: str = "processed/eye/mpiifacegaze_maps_resnet18_layer4"
    run1_features_dir: str = "processed/eye/mpiifacegaze_features_resnet18"
    runs_dir: str = "runs/gaze_estimator_spatial_head"
    split_path: str = "data/splits/eye/mpiifacegaze_lopo.json"
    exclusions_path: str = "data/metadata/mpiifacegaze_exclusions.json"
    decisions_path: str = "data/metadata/mpiifacegaze_decisions.json"

    def __post_init__(self) -> None:
        if self.map_dtype != "float16" or self.augmentation != "none" or self.loss != "l1":
            raise ValueError("Run 2 uses float16 maps, no augmentation and L1 loss")
        for name, spec in {
            **self.pilot_heads,
            **({"head": self.head} if self.head else {}),
        }.items():
            if sorted(spec) != sorted(HEAD_KEYS):
                raise ValueError(f"head {name}: keys must be {HEAD_KEYS}")
            if spec["weight_decay"] <= 0:
                raise ValueError(f"head {name}: weight decay is required")

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["pilot_folds"] = list(self.pilot_folds)
        return d

    def sha256(self) -> str:
        return canonical_sha256(self.to_dict())


def load_config(path: Path = CONFIG_PATH) -> SpatialConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    unknown = sorted(set(raw) - {f.name for f in dataclasses.fields(SpatialConfig)})
    if unknown:
        raise ValueError(f"unknown config keys: {unknown}")
    if "pilot_folds" in raw:
        raw["pilot_folds"] = tuple(raw["pilot_folds"])
    return SpatialConfig(**raw)


@dataclass
class Paths:
    crops: Path
    maps: Path
    run1: Path
    runs: Path
    split: Path
    exclusions: Path
    decisions: Path

    @classmethod
    def from_config(cls, cfg: SpatialConfig, root: Path | None = None) -> Paths:
        root = Path(root) if root else data_dir()
        return cls(
            root / cfg.crops_dir,
            root / cfg.features_dir,
            root / cfg.run1_features_dir,
            root / cfg.runs_dir,
            REPO_ROOT / cfg.split_path,
            REPO_ROOT / cfg.exclusions_path,
            REPO_ROOT / cfg.decisions_path,
        )


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS


# ----------------------------------------------------------------------------- extraction


def _maps(ds, trunk: nn.Module, device: torch.device, batch: int, out: np.ndarray) -> None:
    k = 0
    with torch.inference_mode():
        for x, _, _ in DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0):
            m = trunk(x.to(device)).to(torch.float16).cpu().numpy()
            out[k : k + len(m)] = m
            k += len(m)
    if k != len(out):
        raise RuntimeError("row count mismatch while extracting")


def bench(cfg: SpatialConfig, paths: Paths, n: int = 500) -> dict:
    split = load_json(paths.split)
    exclusions = validate_exclusions(load_json(paths.exclusions))
    ds = GazeCropDataset(paths.crops, [split["participants"][0]], exclusions)
    device = resolve_device(cfg.extract_device)
    trunk = build_trunk(True).to(device)
    _maps(Subset(ds, range(64)), trunk, device, 64, np.empty((64, *MAP_SHAPE), np.float16))
    buf = np.empty((min(n, len(ds)), *MAP_SHAPE), np.float16)
    t0 = time.perf_counter()
    _maps(Subset(ds, range(len(buf))), trunk, device, cfg.extract_batch_size, buf)
    elapsed = time.perf_counter() - t0
    rows = sum(split["rows_per_participant"].values())
    rate = len(buf) / elapsed
    bytes_per = int(np.prod(MAP_SHAPE)) * 2
    return {
        "device": str(device),
        "images": len(buf),
        "seconds": round(elapsed, 2),
        "images_per_s": round(rate, 1),
        "projected_extraction_s": round(rows / rate, 1),
        "projected_cache_gb": round(36642 * bytes_per / 1e9, 3),
        "largest_participant_gb": round(2929 * bytes_per / 1e9, 3),
        "peak_rss_gb": round(peak_rss_gb(), 2),
        "finite": bool(np.isfinite(buf.astype(np.float32)).all()),
    }


def extract(cfg: SpatialConfig, paths: Paths, log=print) -> dict:
    """Per participant: <pid>_maps.npy (N, 512, 7, 7) float16 and <pid>_meta.npz; atomic."""
    _gate(paths)
    split = load_json(paths.split)
    exclusions_doc = load_json(paths.exclusions)
    exclusions = validate_exclusions(exclusions_doc)
    paths.maps.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.extract_device)
    trunk, per_pid, t_start = None, {}, time.perf_counter()
    for pid in split["participants"]:
        maps_path, meta_path = paths.maps / f"{pid}_maps.npy", paths.maps / f"{pid}_meta.npz"
        ds = GazeCropDataset(paths.crops, [pid], exclusions)
        if maps_path.is_file() and meta_path.is_file():
            m = np.load(maps_path, mmap_mode="r")
            if m.shape == (len(ds), *MAP_SHAPE) and m.dtype == np.float16:
                per_pid[pid] = {"rows": len(ds), "seconds": None, "reused": True}
                log(f"{pid}: kept existing ({len(ds)} rows)")
                continue
        trunk = trunk or build_trunk(True).to(device)
        t0 = time.perf_counter()
        tmp = maps_path.with_name(maps_path.stem + ".tmp.npy")
        out = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=np.float16, shape=(len(ds), *MAP_SHAPE)
        )
        _maps(ds, trunk, device, cfg.extract_batch_size, out)
        out.flush()
        del out
        tmp_meta = meta_path.with_name(meta_path.stem + ".tmp.npz")
        np.savez(
            tmp_meta,
            gaze_pitch_yaw_deg=ds.targets.astype(np.float32),
            participant=np.array([pid] * len(ds)),
            image_path=np.array([p for _, p in ds.ids]),
            flagged=ds.flagged,
        )
        os.replace(tmp, maps_path)
        os.replace(tmp_meta, meta_path)
        seconds = time.perf_counter() - t0
        per_pid[pid] = {"rows": len(ds), "seconds": round(seconds, 2), "reused": False}
        log(f"{pid}: {len(ds)} rows in {seconds:.1f} s")
    crop_meta_path = paths.crops / "preprocess_meta.json"
    crop_meta = load_json(crop_meta_path)
    meta = {
        "written": _now(),
        "config_sha256": cfg.sha256(),
        "backbone": backbone_weights_info(),
        "backbone_mode": "eval() (BatchNorm frozen), torch.inference_mode(), up to layer4",
        "map": "ResNet-18 layer4 output before average pooling",
        "shape_per_sample": list(MAP_SHAPE),
        "dtype": "float16",
        "device": str(device),
        "torch": torch.__version__,
        "preprocessing": {
            "meta_path": str(crop_meta_path),
            "meta_sha256": sha256_file(crop_meta_path),
            "normalisation": crop_meta.get("normalisation"),
            "pixels": "uint8 RGB -> [0,1] -> ImageNet mean/std (GazeCropDataset)",
        },
        "exclusions_canonical_sha256": canonical_sha256(exclusions_doc),
        "split_sha256": sha256_file(paths.split),
        "augmentation": "none",
        "participants": per_pid,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "peak_rss_gb": round(peak_rss_gb(), 2),
    }
    _atomic_write_text(paths.maps / "maps_meta.json", json.dumps(meta, indent=1) + "\n")
    return meta


def load_meta(paths: Paths, pid: str) -> dict:
    with np.load(paths.maps / f"{pid}_meta.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def verify(cfg: SpatialConfig, paths: Paths) -> dict:
    split = load_json(paths.split)
    exclusions = validate_exclusions(load_json(paths.exclusions))
    report, problems = {}, []
    for pid in split["participants"]:
        maps = np.load(paths.maps / f"{pid}_maps.npy", mmap_mode="r")
        meta = load_meta(paths, pid)
        crops = load_participant(paths.crops / f"{pid}.npz")
        keep = np.array([(pid, str(p)) not in exclusions for p in crops["image_path"]], bool)
        n = int(keep.sum())
        index = {str(p): i for i, p in enumerate(crops["image_path"])}
        rows = np.array([index[str(p)] for p in meta["image_path"]])
        labels_ok = np.array_equal(
            meta["gaze_pitch_yaw_deg"], crops["gaze_pitch_yaw_deg"][rows].astype(np.float32)
        )
        with np.load(paths.run1 / f"{pid}.npz", allow_pickle=False) as r1:
            same_ids = [str(p) for p in r1["image_path"]] == [str(p) for p in meta["image_path"]]
            run1 = r1["features"]
        finite, max_abs, pooled_err = True, 0.0, 0.0
        for s in range(0, len(maps), 512):
            block = np.asarray(maps[s : s + 512], np.float32)
            finite &= bool(np.isfinite(block).all())
            max_abs = max(max_abs, float(np.abs(block).max()))
            pooled = block.mean(axis=(2, 3))
            pooled_err = max(pooled_err, float(np.abs(pooled - run1[s : s + 512]).max()))
        run1_scale = float(np.abs(run1).max())
        row = {
            "rows": n,
            "maps": int(maps.shape[0]),
            "shape": list(maps.shape[1:]),
            "dtype": str(maps.dtype),
            "labels_match_crop_file": bool(labels_ok),
            "ids_match_run1": same_ids,
            "finite": finite,
            "max_abs_activation": max_abs,
            "pooled_vs_run1_max_abs_diff": pooled_err,
            "pooled_vs_run1_rel_to_max": pooled_err / max(run1_scale, 1e-12),
        }
        if maps.shape != (n, *MAP_SHAPE) or maps.dtype != np.float16:
            problems.append(f"{pid}: maps {maps.shape} {maps.dtype}, expected ({n}, 512, 7, 7)")
        if not (labels_ok and same_ids and finite):
            problems.append(f"{pid}: labels/ids/finite check failed")
        if max_abs >= 65504:
            problems.append(f"{pid}: float16 overflow")
        # float16 has a 2^-11 relative step; allow 2e-3 of the largest pooled value
        if row["pooled_vs_run1_rel_to_max"] > 2e-3:
            problems.append(f"{pid}: pooled maps differ from Run 1 features beyond fp16 tolerance")
        report[pid] = row
    return {
        "verified": _now(),
        "ok": not problems,
        "problems": problems,
        "total_rows": sum(r["rows"] for r in report.values()),
        "participants": report,
    }


# ----------------------------------------------------------------------------- head training


class MapStore:
    """All participants' maps in one float16 tensor on the head device; folds are row indices."""

    def __init__(self, paths: Paths, participants: list[str], device: torch.device) -> None:
        metas = [load_meta(paths, p) for p in participants]
        counts = [len(m["image_path"]) for m in metas]
        self.offsets = dict(zip(participants, np.cumsum([0, *counts[:-1]]).tolist(), strict=True))
        self.counts = dict(zip(participants, counts, strict=True))
        host = np.empty((sum(counts), *MAP_SHAPE), np.float16)
        for p, off, c in zip(participants, self.offsets.values(), counts, strict=True):
            host[off : off + c] = np.load(paths.maps / f"{p}_maps.npy", mmap_mode="r")
        self.host = host
        self.maps = torch.from_numpy(host).to(device)
        self.labels = np.concatenate([m["gaze_pitch_yaw_deg"] for m in metas]).astype(np.float32)
        self.flagged = np.concatenate([m["flagged"] for m in metas]).astype(bool)
        self.ids = [
            (p, str(s)) for p, m in zip(participants, metas, strict=True) for s in m["image_path"]
        ]
        self.participant = np.concatenate(
            [[p] * c for p, c in zip(participants, counts, strict=True)]
        )
        self.device = device

    def rows(self, pids: list[str]) -> np.ndarray:
        return np.concatenate(
            [np.arange(self.offsets[p], self.offsets[p] + self.counts[p]) for p in pids]
        )

    def channel_stats(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-channel mean and SD over the given rows and all 7x7 positions (float64)."""
        s1 = np.zeros(MAP_SHAPE[0])
        s2 = np.zeros(MAP_SHAPE[0])
        n = 0
        for start in range(0, len(rows), 1024):
            b = self.host[rows[start : start + 1024]].astype(np.float64)
            s1 += b.sum(axis=(0, 2, 3))
            s2 += (b * b).sum(axis=(0, 2, 3))
            n += b.shape[0] * b.shape[2] * b.shape[3]
        mean = s1 / n
        sd = np.sqrt(np.maximum(s2 / n - mean * mean, 0.0))
        return mean.astype(np.float32), np.where(sd > 1e-6, sd, 1.0).astype(np.float32)


def predict(model: nn.Module, store: MapStore, rows: np.ndarray, batch: int = 1024) -> np.ndarray:
    model.eval()
    out = []
    idx_all = torch.from_numpy(rows).to(store.device)
    with torch.inference_mode():
        for s in range(0, len(rows), batch):
            out.append(
                model(store.maps[idx_all[s : s + batch]]).float().cpu().numpy().astype(np.float64)
            )
    return np.concatenate(out)


def train_head(
    cfg: SpatialConfig,
    spec: dict,
    store: MapStore,
    train_rows: np.ndarray,
    val_rows: np.ndarray | None = None,
    epochs: int | None = None,
) -> tuple[SpatialRegressor, list[dict], dict | None]:
    """Early stopping on validation mean angular error when validation rows are given."""
    torch.manual_seed(cfg.seed)
    device = store.device
    mean, sd = store.channel_stats(train_rows)  # training participants only
    y_tr = store.labels[train_rows]
    head = SpatialHead(**{k: spec[k] for k in HEAD_KEYS if k != "weight_decay"})
    model = SpatialRegressor(
        head,
        Standardiser(torch.from_numpy(mean), torch.from_numpy(sd)),
        Standardiser(torch.from_numpy(y_tr.mean(0)), torch.from_numpy(y_tr.std(0))),
    ).to(device)
    optimiser = torch.optim.AdamW(
        model.head.parameters(), lr=cfg.learning_rate, weight_decay=spec["weight_decay"]
    )
    criterion = nn.L1Loss()
    y_dev = torch.from_numpy(store.labels).to(device)
    tr_dev = torch.from_numpy(train_rows).to(device)
    generator = torch.Generator().manual_seed(cfg.seed)
    n_epochs = cfg.epochs if epochs is None else int(epochs)
    curves, best, best_state, stale = [], None, None, 0
    for epoch in range(n_epochs):
        model.train()
        order = tr_dev[torch.randperm(len(train_rows), generator=generator).to(device)]
        total = torch.zeros((), device=device)
        for s in range(0, len(order), cfg.batch_size):
            idx = order[s : s + cfg.batch_size]
            optimiser.zero_grad()
            loss = criterion(model(store.maps[idx]), y_dev[idx])
            loss.backward()
            optimiser.step()
            total += loss.detach() * len(idx)
        train_err = summarise_errors(predict(model, store, train_rows), y_tr)
        entry = {
            "epoch": epoch,
            "train_loss": float(total) / len(train_rows),
            "train_mean_angular_error_deg": train_err["mean_angular_error_deg"],
        }
        if val_rows is not None:
            v = summarise_errors(predict(model, store, val_rows), store.labels[val_rows])
            entry["val_mean_angular_error_deg"] = v["mean_angular_error_deg"]
            if best is None or v["mean_angular_error_deg"] < best["val_mean_angular_error_deg"]:
                best = {
                    "epoch": epoch,
                    "val_mean_angular_error_deg": v["mean_angular_error_deg"],
                    "train_mean_angular_error_deg": train_err["mean_angular_error_deg"],
                }
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
        curves.append(entry)
        if val_rows is not None and stale >= cfg.early_stopping_patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval(), curves, best


def _check_fold(fold: dict) -> None:
    parts = [set(fold[k]) for k in ("train", "validation", "test")]
    if any(a & b for i, a in enumerate(parts) for b in parts[i + 1 :]):
        raise ValueError(f"fold {fold['fold']}: participant overlap")
    if (len(fold["train"]), len(fold["validation"]), len(fold["test"])) != (12, 2, 1):
        raise ValueError(f"fold {fold['fold']}: expected 12 train, 2 validation, 1 test")


def pilot(cfg: SpatialConfig, paths: Paths, log=print) -> dict:
    """Validation-only comparison of the pre-specified heads on the pre-specified folds."""
    _gate(paths)
    split = load_json(paths.split)
    check_splits(split["folds"], split["participants"])
    device = resolve_device(cfg.head_device)
    store = MapStore(paths, split["participants"], device)
    folds = [f for f in split["folds"] if f["fold"] in cfg.pilot_folds]
    results, t0 = {}, time.perf_counter()
    for name, spec in cfg.pilot_heads.items():
        per_fold = []
        for fold in folds:
            _check_fold(fold)
            tr, va = store.rows(fold["train"]), store.rows(fold["validation"])
            t1 = time.perf_counter()
            _, curves, best = train_head(cfg, spec, store, tr, va)
            base = np.repeat(mean_gaze_baseline(store.labels[tr])[None], len(va), axis=0)
            vb = summarise_errors(base, store.labels[va])["mean_angular_error_deg"]
            per_fold.append(
                {
                    "fold": fold["fold"],
                    "validation": fold["validation"],
                    "best_epoch": best["epoch"],
                    "epochs_run": len(curves),
                    "val_error": best["val_mean_angular_error_deg"],
                    "train_error_at_best": best["train_mean_angular_error_deg"],
                    "val_baseline": vb,
                    "seconds": round(time.perf_counter() - t1, 1),
                    "curves": curves,
                }
            )
            log(
                f"{name} fold {fold['fold']}: val {best['val_mean_angular_error_deg']:.2f} "
                f"(baseline {vb:.2f}), best epoch {best['epoch']}, {len(curves)} epochs"
            )
        mv = float(np.mean([f["val_error"] for f in per_fold]))
        mb = float(np.mean([f["val_baseline"] for f in per_fold]))
        results[name] = {
            "spec": spec,
            "mean_val_error": mv,
            "mean_val_baseline": mb,
            "margin_deg": mb - mv,
            "passes_gate": mb - mv >= cfg.pilot_gate_deg,
            "folds": per_fold,
        }
    best_name = min(results, key=lambda k: results[k]["mean_val_error"])
    doc = {
        "written": _now(),
        "config_sha256": cfg.sha256(),
        "pilot_folds": list(cfg.pilot_folds),
        "rule": "lowest mean validation error; gate: mean validation baseline - mean "
        f"validation error >= {cfg.pilot_gate_deg} deg; no test predictions made",
        "heads": results,
        "selected": best_name if results[best_name]["passes_gate"] else None,
        "best_by_validation": best_name,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "code": git_commit(),
    }
    out = paths.runs / "pilot"
    out.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(out / "pilot.json", json.dumps(doc, indent=1) + "\n")
    return doc


def run_lopo(cfg: SpatialConfig, paths: Paths, run_id: str = "run2_lopo_seed13", log=print):
    _gate(paths)
    if not cfg.head:
        raise RuntimeError("config `head:` is not set; run the pilot and freeze the choice first")
    split = load_json(paths.split)
    check_splits(split["folds"], split["participants"])
    out = paths.runs / run_id
    out.mkdir(parents=True, exist_ok=True)
    run_path = out / "run.json"
    fresh = {
        "task": "gaze_estimator Run 2 (frozen layer4 maps + spatial head), LOPO",
        "run_id": run_id,
        "started": _now(),
        "config": cfg.to_dict(),
        "config_sha256": cfg.sha256(),
        "config_path": str(CONFIG_PATH.relative_to(REPO_ROOT)),
        "code": git_commit(),
        "split_sha256": sha256_file(paths.split),
        "exclusions_canonical_sha256": canonical_sha256(load_json(paths.exclusions)),
        "maps_meta_sha256": sha256_file(paths.maps / "maps_meta.json"),
        "pilot_sha256": sha256_file(paths.runs / "pilot" / "pilot.json"),
        "torch": torch.__version__,
        "status": "running",
    }
    if run_path.is_file():
        prev = json.loads(run_path.read_text())
        for k in ("config_sha256", "split_sha256", "maps_meta_sha256"):
            if prev.get(k) != fresh[k]:
                raise RuntimeError(f"{run_path}: {k} changed; use a new run id")
        doc = prev | {"resumed": [*prev.get("resumed", []), _now()]}
    else:
        doc = fresh
    _atomic_write_text(run_path, json.dumps(doc, indent=1) + "\n")
    device = resolve_device(cfg.head_device)
    store = MapStore(paths, split["participants"], device)
    results, t0 = [], time.perf_counter()
    for fold in split["folds"]:
        _check_fold(fold)
        fdir = out / "folds" / f"fold{fold['fold']:02d}"
        done = fdir / "metrics.json"
        if done.is_file():
            results.append(json.loads(done.read_text()))
            log(f"fold {fold['fold']:2d}: already complete, skipped")
            continue
        tr, va, te = (store.rows(fold[k]) for k in ("train", "validation", "test"))
        if set(store.participant[tr]) & (set(store.participant[va]) | set(store.participant[te])):
            raise ValueError("row-level participant overlap")
        t1 = time.perf_counter()
        model, curves, best = train_head(cfg, cfg.head, store, tr, va)
        y_te = store.labels[te]
        prediction = predict(model, store, te)  # the only use of the test participant
        baseline = np.repeat(mean_gaze_baseline(store.labels[tr])[None], len(te), axis=0)
        fl = store.flagged[te]
        result = {
            "fold": int(fold["fold"]),
            "seed": cfg.seed,
            "test_participant": fold["test"][0],
            "validation_participants": fold["validation"],
            "train_participants": fold["train"],
            "rows": {"train": len(tr), "validation": len(va), "test": len(te)},
            "best_epoch": best["epoch"],
            "best_val_mean_angular_error_deg": best["val_mean_angular_error_deg"],
            "train_mean_angular_error_deg_at_best": best["train_mean_angular_error_deg"],
            "epochs_run": len(curves),
            "stopped_early": len(curves) < cfg.epochs,
            "curves": curves,
            "test": summarise_errors(prediction, y_te),
            "baseline_test": summarise_errors(baseline, y_te),
            "baseline_prediction_pitch_yaw_deg": baseline[0].tolist(),
            "seconds": round(time.perf_counter() - t1, 2),
        }
        if fl.any():
            result["test_flagged"] = summarise_errors(prediction[fl], y_te[fl])
            result["test_unflagged"] = summarise_errors(prediction[~fl], y_te[~fl])
        fdir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "arch": ARCH,
                "head": cfg.head,
                "config": cfg.to_dict(),
                "fold": result["fold"],
                "seed": cfg.seed,
                "best_epoch": result["best_epoch"],
                "note": "evaluation-only fold head (input: cached layer4 maps)",
            },
            fdir / "checkpoint.pt",
        )
        np.savez(
            fdir / "predictions.npz",
            image_path=np.array([store.ids[i][1] for i in te]),
            participant=store.participant[te],
            true_pitch_yaw_deg=y_te,
            pred_pitch_yaw_deg=prediction.astype(np.float32),
            baseline_pitch_yaw_deg=baseline.astype(np.float32),
            flagged=fl,
        )
        lines = ["epoch,train_loss,train_mean_angular_error_deg,val_mean_angular_error_deg"]
        lines += [
            f"{c['epoch']},{c['train_loss']:.6f},{c['train_mean_angular_error_deg']:.6f},"
            f"{c['val_mean_angular_error_deg']:.6f}"
            for c in curves
        ]
        (fdir / "epochs.csv").write_text("\n".join(lines) + "\n")
        result["checkpoint_sha256"] = sha256_file(fdir / "checkpoint.pt")
        _atomic_write_text(done, json.dumps(result, indent=1) + "\n")
        results.append(result)
        log(
            f"fold {fold['fold']:2d} test {result['test_participant']}: "
            f"{result['test']['mean_angular_error_deg']:.2f} (baseline "
            f"{result['baseline_test']['mean_angular_error_deg']:.2f}), best epoch "
            f"{result['best_epoch']}, {result['epochs_run']} epochs, {result['seconds']} s"
        )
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
    doc = json.loads(run_path.read_text()) | {
        "status": "complete" if len(results) == len(split["folds"]) else "incomplete",
        "finished": _now(),
        "folds_completed": len(results),
        "lopo_elapsed_this_session_s": round(time.perf_counter() - t0, 2),
        "peak_rss_gb": round(peak_rss_gb(), 2),
    }
    _atomic_write_text(run_path, json.dumps(doc, indent=1) + "\n")
    return {"run_dir": str(out), "aggregate": aggregate, "folds": len(results)}


T_975 = {14: 2.1447866879}  # Student t, two-sided 95%, df = 14


def success_rule(results: list[dict], run1_mean: float) -> dict:
    """The Run 2 success rule, fixed before the full LOPO (see the method document)."""
    m = np.array([r["test"]["mean_angular_error_deg"] for r in results])
    b = np.array([r["baseline_test"]["mean_angular_error_deg"] for r in results])
    imp = b - m
    n = len(imp)
    half = T_975[n - 1] * imp.std(ddof=1) / math.sqrt(n)
    ci = [float(imp.mean() - half), float(imp.mean() + half)]
    wins = int((m < b).sum())
    checks = {
        "mean_at_least_1deg_below_baseline": bool(b.mean() - m.mean() >= 1.0),
        "ci95_of_paired_improvement_excludes_zero": bool(ci[0] > 0 or ci[1] < 0),
        "beats_baseline_for_at_least_12_of_15": bool(wins >= 12),
        "mean_lower_than_run1": bool(m.mean() < run1_mean),
    }
    return {
        "model_mean": float(m.mean()),
        "baseline_mean": float(b.mean()),
        "paired_improvement_mean": float(imp.mean()),
        "ci95": ci,
        "wins": wins,
        "n": n,
        "run1_mean": run1_mean,
        "checks": checks,
        "success": all(checks.values()),
    }


def median_best_epochs(results: list[dict]) -> int:
    return int(math.floor(float(np.median([r["best_epoch"] + 1 for r in results])) + 0.5))


def train_final(cfg: SpatialConfig, paths: Paths, run_id: str = "run2_lopo_seed13") -> dict:
    _gate(paths)
    out = paths.runs / run_id
    verdict = json.loads((out / "success_rule.json").read_text())
    if not verdict["success"]:
        raise RuntimeError("Run 2 did not meet the success rule; no final model is built")
    results = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    split = load_json(paths.split)
    store = MapStore(paths, split["participants"], resolve_device(cfg.head_device))
    rows = store.rows(split["participants"])
    epochs = median_best_epochs(results)
    regressor, curves, _ = train_head(cfg, cfg.head, store, rows, epochs=epochs)
    model = FrozenSpatialGazeModel(build_trunk(True), regressor.cpu()).eval()
    agg = json.loads((out / "aggregate.json").read_text())
    crop_meta = load_json(paths.crops / "preprocess_meta.json")
    fdir = out / "final"
    fdir.mkdir(parents=True, exist_ok=True)
    doc = {
        "arch": ARCH,
        "state_dict": model.state_dict(),
        "head": {k: cfg.head[k] for k in HEAD_KEYS if k != "weight_decay"},
        "input": "(N, 3, 224, 224) float32 RGB, [0,1] then ImageNet mean/std",
        "output": "(N, 2) pitch, yaw in degrees, normalised camera frame",
        "normalisation": crop_meta.get("normalisation"),
        "v1_canonical_sha256": (crop_meta.get("decisions") or {}).get("v1_canonical_sha256"),
        "config": cfg.to_dict(),
        "config_sha256": cfg.sha256(),
        "epochs": epochs,
        "epochs_rule": "median over the 15 LOPO folds of (validation-selected best epoch + 1)",
        "trained_on": split["participants"],
        "rows": len(rows),
        "seed": cfg.seed,
        "expected_performance": {
            "source": "Run 2 LOPO (15 folds, seed 13); the final head's own training error is "
            "not an accuracy estimate",
            "mean_angular_error_deg": agg["model"]["across_participants"],
            "median_angular_error_deg": agg["model_median"]["across_participants"],
            "baseline_mean_angular_error_deg": agg["baseline"]["across_participants"],
        },
        "final_training_curve": curves,
        "code": git_commit(),
        "lopo_run_id": run_id,
        "written": _now(),
    }
    torch.save(doc, fdir / "model.pt")
    summary = {k: v for k, v in doc.items() if k != "state_dict"}
    summary["model_sha256"] = sha256_file(fdir / "model.pt")
    _atomic_write_text(fdir / "final.json", json.dumps(summary, indent=1, default=str) + "\n")
    return summary


def load_final_model(path: Path) -> tuple[FrozenSpatialGazeModel, dict]:
    from mba_ml.models.gaze_spatial import build_frozen_spatial_model

    doc = torch.load(Path(path), map_location="cpu", weights_only=False)
    if doc.get("arch") != ARCH:
        raise ValueError(f"{path}: not a {ARCH} model")
    model = build_frozen_spatial_model(doc["head"], pretrained=False)
    model.load_state_dict(doc["state_dict"])
    return model.eval(), {k: v for k, v in doc.items() if k != "state_dict"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 2 gaze LOPO (frozen layer4 maps)")
    parser.add_argument(
        "command", choices=["bench", "extract", "verify", "pilot", "lopo", "rule", "final"]
    )
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--run-id", default="run2_lopo_seed13")
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--run1-mean", type=float, help="rule: Run 1 mean test error")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    paths = Paths.from_config(cfg)
    t0 = time.perf_counter()
    if args.command == "bench":
        result = bench(cfg, paths, args.n)
    elif args.command == "extract":
        result = extract(cfg, paths)
    elif args.command == "verify":
        result = verify(cfg, paths)
        _atomic_write_text(paths.maps / "verification.json", json.dumps(result, indent=1) + "\n")
    elif args.command == "pilot":
        result = pilot(cfg, paths)
    elif args.command == "lopo":
        result = run_lopo(cfg, paths, args.run_id)
    elif args.command == "rule":
        out = paths.runs / args.run_id
        results = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
        result = success_rule(results, args.run1_mean)
        _atomic_write_text(out / "success_rule.json", json.dumps(result, indent=1) + "\n")
    else:
        result = train_final(cfg, paths, args.run_id)
    result = {"command": args.command, "wall_s": round(time.perf_counter() - t0, 2), **result}
    print(json.dumps(result, indent=1, default=str))
    return 0 if result.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
