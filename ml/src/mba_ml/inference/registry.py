"""Model registry (SYSTEM_ARCHITECTURE.md §5.6, REQUIREMENTS.md ML-4).

    model_registry/
      gaze_estimator/v1/  model.pt  config.yaml  metrics.json  MODEL_CARD.md
      active.json         {"<model name>": "<version>"}

- `metrics.json` and `MODEL_CARD.md` are committed; checkpoints are git-ignored.
- A version starts as a skeleton with `"status": "not_evaluated"` and `"metrics": null`. Its
  metrics are filled only by `register_gaze_estimator`, from the `aggregate.json` and `run.json`
  of a real LOPO run (`mba_ml.training.train_gaze`). Nothing here invents or edits a number.
- Loading refuses a version that is not evaluated, has no checkpoint or no config, so an
  untrained model can never reach the inference pipeline.
- Registration (`register_gaze_estimator`) first runs `registration_evidence`, which writes nothing
  and refuses on any failed check: a complete 45-run LOPO run whose aggregate matches its per-run
  results, crops identical to the ones the run used, the approved V1 normalisation, the current
  split and exclusions, a clean code state, a checkpoint that loads, and a recorded decision about
  which weights are deployed (GAZE_MODEL_REGISTRATION.md).
- Activation (`set_active`) additionally needs a completed model card. Registering never
  activates.

Command line (read-only; registration and activation are Python calls made by a person):
    python -m mba_ml.inference.registry status
    python -m mba_ml.inference.registry check --run-dir <run> --checkpoint <pt> \
        --weights-selection final_all_participants|lopo_fold_checkpoint
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml
from torch import nn

from mba_ml.data.verify import REPO_ROOT, data_dir
from mba_ml.evaluation.gaze_metrics import aggregate_lopo
from mba_ml.features.eye.mpiifacegaze_crops import (
    DECISIONS_PATH,
    approved_params,
    canonical_sha256,
    crop_generation_allowed,
    load_json,
)
from mba_ml.models.gaze_net import ARCHITECTURES, build_gaze_model
from mba_ml.models.gaze_spatial import ARCH as SPATIAL_ARCH
from mba_ml.models.gaze_spatial import build_frozen_spatial_model

REGISTRY_DIR = REPO_ROOT / "model_registry"
GAZE = "gaze_estimator"
NOT_EVALUATED, EVALUATED = "not_evaluated", "evaluated"
FILES = {
    "checkpoint": "model.pt",
    "config": "config.yaml",
    "metrics": "metrics.json",
    "card": "MODEL_CARD.md",
}


WEIGHT_SELECTIONS = {
    "final_all_participants": "one model trained on all participants with the LOPO "
    "configuration; the LOPO metrics estimate this training procedure, not this exact network",
    "lopo_fold_checkpoint": "one LOPO fold checkpoint, trained without its test participant and "
    "its two validation participants",
}
CARD_PLACEHOLDERS = ("NOT EVALUATED", "not yet evaluated")
CROPS_SUBDIR = Path("processed/eye/mpiifacegaze")


class RegistryError(RuntimeError):
    """A registry entry is missing, incomplete or not allowed to be used."""


@dataclass(frozen=True)
class ModelVersion:
    name: str
    version: str
    path: Path
    status: str
    metrics: dict | None
    has_checkpoint: bool
    has_config: bool
    has_model_card: bool

    @property
    def loadable(self) -> bool:
        return (
            self.status == EVALUATED
            and bool(self.metrics)
            and self.has_checkpoint
            and self.has_config
        )


class ModelRegistry:
    def __init__(self, registry_dir: Path = REGISTRY_DIR) -> None:
        self.root = Path(registry_dir)

    # ------------------------------------------------------------ reading

    def versions(self, name: str) -> list[str]:
        d = self.root / name
        return (
            sorted(p.name for p in d.iterdir() if (p / FILES["metrics"]).is_file())
            if d.is_dir()
            else []
        )

    def info(self, name: str, version: str) -> ModelVersion:
        path = self.root / name / version
        metrics_file = path / FILES["metrics"]
        if not metrics_file.is_file():
            raise RegistryError(f"{name}/{version}: no {FILES['metrics']}")
        doc = json.loads(metrics_file.read_text(encoding="utf-8"))
        if doc.get("name") != name or doc.get("version") != version:
            raise RegistryError(
                f"{name}/{version}: metrics.json names {doc.get('name')}/{doc.get('version')}"
            )
        status = doc.get("status")
        if status not in (NOT_EVALUATED, EVALUATED):
            raise RegistryError(f"{name}/{version}: unknown status {status!r}")
        if status == NOT_EVALUATED and doc.get("metrics") is not None:
            raise RegistryError(f"{name}/{version}: metrics present on a not-evaluated version")
        return ModelVersion(
            name,
            version,
            path,
            status,
            doc.get("metrics"),
            (path / FILES["checkpoint"]).is_file(),
            (path / FILES["config"]).is_file(),
            (path / FILES["card"]).is_file(),
        )

    def active(self) -> dict:
        f = self.root / "active.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}

    def active_version(self, name: str) -> str | None:
        return self.active().get(name)

    def load_gaze_estimator(
        self, version: str | None = None, device: str | torch.device = "cpu"
    ) -> tuple[nn.Module, ModelVersion]:
        """The gaze CNN in eval mode with its weights; refuses unless the version is loadable."""
        version = version or self.active_version(GAZE)
        if version is None:
            raise RegistryError(f"no active {GAZE} version in active.json")
        info = self.info(GAZE, version)
        if not info.loadable:
            missing = [
                k
                for k, ok in (
                    ("status evaluated", info.status == EVALUATED),
                    ("metrics", bool(info.metrics)),
                    ("model.pt", info.has_checkpoint),
                    ("config.yaml", info.has_config),
                )
                if not ok
            ]
            raise RegistryError(f"{GAZE}/{version} is not loadable: missing {missing}")
        config = yaml.safe_load((info.path / FILES["config"]).read_text(encoding="utf-8"))
        model = build_registered_model(config, config.get("arch", "resnet18"))
        state = torch.load(info.path / FILES["checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("state_dict", state))
        return model.to(device).eval(), info

    # ------------------------------------------------------------ writing

    def set_active(self, name: str, version: str) -> None:
        info = self.info(name, version)
        if not info.loadable:
            raise RegistryError(f"{name}/{version} is not loadable and cannot be made active")
        problems = model_card_problems(info)
        if problems:
            raise RegistryError(f"{name}/{version} cannot be made active: {problems}")
        active = self.active() | {name: version}
        (self.root / "active.json").write_text(json.dumps(active, indent=1, sort_keys=True) + "\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


SPATIAL_HEAD_KEYS = ("conv_channels", "spatial_dropout", "dropout", "hidden")


def build_registered_model(config: dict, arch: str) -> nn.Module:
    """Empty model of a supported architecture: the fine-tuned CNN (`gaze_net`) or the revised
    frozen-backbone spatial-head model (`gaze_spatial`, Run 2; head spec from the config)."""
    if arch in ARCHITECTURES:
        return build_gaze_model(arch, pretrained=False)
    if arch == SPATIAL_ARCH:
        head = config.get("head") or {}
        return build_frozen_spatial_model({k: head[k] for k in SPATIAL_HEAD_KEYS})
    raise RegistryError(f"unsupported architecture {arch!r}")


def run_provenance(run: dict, crops_dir: Path) -> dict:
    """Seeds, plan and the recorded hashes of a run, from either trainer's run.json.

    `train_gaze` records them directly. The revised Run 2 trainer (`gaze_spatial_head`) records
    one `seed`, the split and exclusion hashes under its own names, and the crop metadata hash
    inside its maps metadata, which is accepted only if that file still has the sha256 the run
    recorded. A missing value stays None, so the check that needs it fails."""
    config = run.get("config") or {}
    plan = run.get("plan") or {}
    seeds = list(config.get("seeds") or ([config["seed"]] if "seed" in config else []))
    preprocessing = (run.get("preprocessing_meta") or {}).get("sha256")
    detail = "run.json preprocessing_meta"
    if preprocessing is None and run.get("maps_meta_sha256") and config.get("features_dir"):
        crops_rel = str(config.get("crops_dir", ""))
        root = (Path(str(crops_dir)[: -len(crops_rel)]) if crops_rel
                and str(crops_dir).endswith(crops_rel) else data_dir())  # fmt: skip
        maps_meta = root / config["features_dir"] / "maps_meta.json"
        if maps_meta.is_file() and _sha256(maps_meta) == run["maps_meta_sha256"]:
            preprocessing = (load_json(maps_meta).get("preprocessing") or {}).get("meta_sha256")
            detail = f"via {maps_meta.name} (sha256 matches the run)"
        else:
            detail = f"{maps_meta.name} missing or changed since the run"
    return {
        "seeds": seeds,
        "planned_runs": plan.get("runs"),
        "plan_source": "run.json plan" if plan else None,
        "preprocessing_meta_sha256": preprocessing,
        "preprocessing_source": detail,
        "split_sha256": (run.get("split_file") or {}).get("sha256") or run.get("split_sha256"),
        "exclusions_sha256": (run.get("exclusions") or {}).get("canonical_sha256")
        or run.get("exclusions_canonical_sha256"),
        "arch": config.get("arch") or None,
    }


def model_card_problems(info: ModelVersion) -> list[str]:
    """A card is complete when it has no placeholder left and names the deployed weights' hash."""
    card = info.path / FILES["card"]
    if not card.is_file():
        return ["no MODEL_CARD.md"]
    text = card.read_text(encoding="utf-8")
    problems = [f"placeholder {p!r} still in the card" for p in CARD_PLACEHOLDERS if p in text]
    weights = (json.loads((info.path / FILES["metrics"]).read_text()) or {}).get("weights") or {}
    if weights.get("sha256") and weights["sha256"] not in text:
        problems.append("the card does not state the weights' SHA-256")
    return problems


def _check(checks: list, name: str, ok: bool, detail: str = "") -> bool:
    checks.append({"check": name, "ok": bool(ok), "detail": detail})
    return bool(ok)


def _finite(x) -> bool:
    return isinstance(x, int | float) and math.isfinite(x)


SECONDARY_KEYS = ("median_angular_error_deg", "pitch_mae_deg", "yaw_mae_deg")


def secondary_metrics(results: list[dict]) -> dict:
    """MODEL_EVALUATION_PLAN.md §2 secondary metrics, aggregated exactly like the headline
    (`aggregate_lopo`: per held-out participant over seeds, then mean ± SD) from the per-run
    results the evidence checks verified. Flagged images (V4, V6b) are aggregated over the runs
    whose test participant has any; None when no run has them."""
    out: dict = {
        "source": "results.jsonl (sha256 in evaluation.files_sha256), via aggregate_lopo",
        "model": {k: aggregate_lopo(results, k) for k in SECONDARY_KEYS},
        "baseline": {
            k: aggregate_lopo([{**r, "test": r["baseline_test"]} for r in results], k)
            for k in SECONDARY_KEYS
        },
    }
    flagged = [{**r, "test": r["test_flagged"]} for r in results if r.get("test_flagged")]
    out["flagged_images"] = aggregate_lopo(flagged) if flagged else None
    return out


def registration_evidence(
    run_dir: Path,
    checkpoint: Path,
    weights_selection: str,
    crops_dir: Path | None = None,
    decisions_path: Path = DECISIONS_PATH,
    allow_dirty_code: bool = False,
) -> dict:
    """Every check needed before registering a gaze model; reads files only, writes nothing.

    Returns {"ok": bool, "checks": [...], "evidence": {...}}; `evidence` is what registration
    records. A check that cannot be run (missing file) fails."""
    run_dir, checkpoint = Path(run_dir), Path(checkpoint)
    crops_dir = Path(crops_dir) if crops_dir else data_dir() / CROPS_SUBDIR
    checks: list[dict] = []
    ev: dict = {}

    def read(path: Path):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            _check(checks, f"read {Path(path).name}", False, str(e))
            return None

    run, aggregate = read(run_dir / "run.json"), read(run_dir / "aggregate.json")
    results = []
    try:
        lines = (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
        results = [json.loads(line) for line in lines if line.strip()]
    except (OSError, ValueError) as e:
        _check(checks, "read results.jsonl", False, str(e))
    meta = read(crops_dir / "preprocess_meta.json")
    decisions = read(decisions_path)
    if run is None or aggregate is None or meta is None or decisions is None:
        return {"ok": False, "checks": checks, "evidence": ev}

    config = run.get("config") or {}
    prov = run_provenance(run, crops_dir)
    _check(checks, "run complete", run.get("status") == "complete", str(run.get("status")))
    seeds = prov["seeds"]
    split_path = REPO_ROOT / str(config.get("split_path", ""))
    split = load_json(split_path) if split_path.is_file() else {"folds": []}
    folds = [int(f["fold"]) for f in split.get("folds", [])]
    expected = {(f, s) for f in folds for s in seeds}
    got = [(int(r.get("fold", -1)), int(r.get("seed", -1))) for r in results]
    # a run without a separate plan (Run 2) is held to its config's seeds x the split's folds
    planned = prov["planned_runs"] if prov["plan_source"] else len(expected)
    _check(checks, "every fold x seed run present exactly once",
           bool(expected) and sorted(got) == sorted(expected) and planned == len(expected),
           f"{len(got)} results, {len(expected)} expected ({len(folds)} folds x {len(seeds)} "
           f"seeds; plan from {prov['plan_source'] or 'config x split'})")  # fmt: skip
    _check(checks, "every run has finite test metrics",
           bool(results) and all(_finite((r.get("test") or {}).get("mean_angular_error_deg"))
                                 for r in results))  # fmt: skip
    _check(checks, "every run has the secondary metrics (median, pitch and yaw MAE; baseline)",
           bool(results) and all(_finite((r.get(part) or {}).get(k))
                                 for r in results for part in ("test", "baseline_test")
                                 for k in SECONDARY_KEYS))  # fmt: skip
    # model (headline), model_median and baseline, each recomputed exactly as train_gaze does
    sources = {
        "model": (results, "mean_angular_error_deg"),
        "model_median": (results, "median_angular_error_deg"),
        "baseline": ([{**r, "test": r.get("baseline_test")} for r in results],
                     "mean_angular_error_deg"),
    }  # fmt: skip
    mismatched, recomputed = [], {}
    for name, (runs, key) in sources.items():
        try:
            fresh = aggregate_lopo(runs, key)["across_participants"]
            stored = (aggregate.get(name) or {}).get("across_participants") or {}
            recomputed[name] = fresh
            if not all(math.isclose(fresh[k], stored.get(k, math.nan), rel_tol=1e-9,
                                    abs_tol=1e-12) for k in ("mean", "sd")):  # fmt: skip
                mismatched.append(name)
        except (ValueError, KeyError, TypeError) as e:
            mismatched.append(f"{name} ({type(e).__name__})")
    _check(checks, "aggregate.json matches results.jsonl", not mismatched,
           f"mismatched: {mismatched}" if mismatched else str(recomputed["model"]))  # fmt: skip
    _check(checks, "baseline reported", "baseline" in aggregate)

    meta_sha = _sha256(crops_dir / "preprocess_meta.json")
    _check(
        checks,
        "crops are the ones the run used",
        prov["preprocessing_meta_sha256"] == meta_sha,
        f"{meta_sha} ({prov['preprocessing_source']})",
    )
    params, undistort = approved_params(decisions)
    norm = meta.get("normalisation") or {}
    _check(checks, "crops use the approved V1 normalisation",
           (norm.get("focal_px"), norm.get("distance_mm"), norm.get("size_px"),
            norm.get("undistort")) == (params.focal_px, params.distance_mm, params.size_px,
                                        undistort)
           and (meta.get("decisions") or {}).get("v1_canonical_sha256")
           == canonical_sha256(decisions["decisions"]["V1"]))  # fmt: skip
    allowed, reasons = crop_generation_allowed(decisions)
    _check(checks, "V1 approved and V2 confirmed", allowed, "; ".join(reasons))
    _check(
        checks, "config image size equals the crop size", config.get("image_size") == params.size_px
    )
    split_sha = _sha256(split_path) if split_path.is_file() else None
    _check(
        checks,
        "split unchanged since the run",
        prov["split_sha256"] == split_sha,
        str(split_sha),
    )
    exc_path = REPO_ROOT / str(config.get("exclusions_path", ""))
    exc_sha = canonical_sha256(load_json(exc_path)) if exc_path.is_file() else None
    _check(
        checks,
        "exclusions unchanged since the run",
        prov["exclusions_sha256"] == exc_sha,
        str(exc_sha),
    )
    dirty = (run.get("code") or {}).get("dirty")
    _check(
        checks,
        "run made from committed code",
        dirty is False or (allow_dirty_code and dirty is not None),
        f"dirty={dirty}" + (" (accepted explicitly)" if allow_dirty_code and dirty else ""),
    )

    state, n_params = None, None
    try:
        raw = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = raw.get("state_dict", raw)
        arch = prov["arch"] or raw.get("arch") or "resnet18"
        model = build_registered_model(config, arch)
        model.load_state_dict(state)
        n_params = sum(p.numel() for p in model.parameters())
        _check(checks, "checkpoint loads into the configured architecture", True)
        if isinstance(raw, dict) and "config" in raw:
            _check(checks, "checkpoint config equals the run config", raw["config"] == config)
    except Exception as e:  # noqa: BLE001 - any load failure is a failed check
        raw = {}
        _check(checks, "checkpoint loads into the configured architecture", False,
               f"{type(e).__name__}: {e}")  # fmt: skip
    weights = {"selection": weights_selection}
    if _check(checks, "deployed-weights decision recorded", weights_selection in WEIGHT_SELECTIONS,
              f"one of {sorted(WEIGHT_SELECTIONS)}"):  # fmt: skip
        weights["meaning"] = WEIGHT_SELECTIONS[weights_selection]
    if weights_selection == "lopo_fold_checkpoint":
        inside = checkpoint.resolve().parent == (run_dir / "checkpoints").resolve()
        fold, seed = (raw or {}).get("fold"), (raw or {}).get("seed")
        _check(checks, "fold checkpoint belongs to this run", inside and fold is not None,
               f"fold={fold} seed={seed}")  # fmt: skip
        weights |= {"fold": fold, "seed": seed}

    ev = {
        "evaluation": {
            "run_id": run.get("run_id"),
            "config_sha256": run.get("config_sha256"),
            "code": run.get("code"),
            "torch": run.get("torch"),
            "device": run.get("device"),
            "split_file": run.get("split_file"),
            "exclusions": run.get("exclusions"),
            "dataset_md5": run.get("dataset_md5"),
            "preprocessing_meta_sha256": meta_sha,
            "decisions_v1_canonical_sha256": canonical_sha256(decisions["decisions"]["V1"]),
            "files_sha256": {
                name: _sha256(run_dir / name)
                for name in ("run.json", "results.jsonl", "aggregate.json")
            },
            "runs": len(results),
        },  # fmt: skip
        "weights": weights | {"parameters": n_params},
        "arch": prov["arch"] or (raw or {}).get("arch") or "resnet18",
        "normalisation": {
            "focal_px": params.focal_px,
            "distance_mm": params.distance_mm,
            "size_px": params.size_px,
            "undistort": undistort,
        },  # fmt: skip
    }
    return {"ok": all(c["ok"] for c in checks), "checks": checks, "evidence": ev}


def register_gaze_estimator(
    registry: ModelRegistry,
    version: str,
    checkpoint: Path,
    run_dir: Path,
    weights_description: str,
    *,
    weights_selection: str,
    crops_dir: Path | None = None,
    decisions_path: Path = DECISIONS_PATH,
    allow_dirty_code: bool = False,
) -> ModelVersion:
    """Fill a not-evaluated skeleton from a finished LOPO run; never activates.

    Refuses unless every check in `registration_evidence` passes. An evaluated version is never
    overwritten. The model card is generated from metrics.json by `mba_ml.inference.model_card`
    (written to a new file, then reviewed and put in place by a person); activation refuses
    until it is complete."""
    info = registry.info(GAZE, version)
    if info.status != NOT_EVALUATED:
        raise RegistryError(f"{GAZE}/{version} is already {info.status}; register a new version")
    if not str(weights_description).strip():
        raise RegistryError("weights_description must say what the deployed weights are")
    report = registration_evidence(run_dir, checkpoint, weights_selection, crops_dir,
                                   decisions_path, allow_dirty_code)  # fmt: skip
    failed = [c["check"] + (f" ({c['detail']})" if c["detail"] else "")
              for c in report["checks"] if not c["ok"]]  # fmt: skip
    if failed:
        raise RegistryError(f"registration refused: {failed}")
    run_dir = Path(run_dir)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    aggregate = json.loads((run_dir / "aggregate.json").read_text(encoding="utf-8"))
    lines = (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    results = [json.loads(line) for line in lines if line.strip()]
    ev = report["evidence"]

    shutil.copyfile(checkpoint, info.path / FILES["checkpoint"])
    config = run["config"] | {"arch": ev["arch"], "normalisation": ev["normalisation"]}
    (info.path / FILES["config"]).write_text(yaml.safe_dump(config, sort_keys=False))
    doc = json.loads((info.path / FILES["metrics"]).read_text(encoding="utf-8"))
    doc |= {
        "status": EVALUATED,
        "registered": datetime.now(UTC).isoformat(timespec="seconds"),
        "metrics": {
            "headline": "mean angular error (deg), per held-out participant then mean ± SD",
            "model": aggregate["model"],
            "model_median": aggregate.get("model_median"),
            "baseline_training_mean_gaze": aggregate["baseline"],
            "secondary": secondary_metrics(results),
        },
        "evaluation": ev["evaluation"],
        "weights": ev["weights"]
        | {
            "file": FILES["checkpoint"],
            "sha256": _sha256(checkpoint),
            "source": str(checkpoint),
            "description": weights_description,
        },
        "registration_checks": report["checks"],
    }
    (info.path / FILES["metrics"]).write_text(json.dumps(doc, indent=1) + "\n")
    return registry.info(GAZE, version)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Model registry (status and registration checks)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="versions, statuses and active.json (read-only)")
    ck = sub.add_parser("check", help="registration evidence for a run (read-only)")
    ck.add_argument("--run-dir", type=Path, required=True)
    ck.add_argument("--checkpoint", type=Path, required=True)
    ck.add_argument("--weights-selection", required=True, choices=sorted(WEIGHT_SELECTIONS))
    ck.add_argument("--crops-dir", type=Path)
    ck.add_argument("--allow-dirty-code", action="store_true")
    args = parser.parse_args(argv)
    reg = ModelRegistry()
    if args.command == "status":
        out = {"active": reg.active(), GAZE: {}}
        for v in reg.versions(GAZE):
            i = reg.info(GAZE, v)
            out[GAZE][v] = {"status": i.status, "loadable": i.loadable,
                            "has_checkpoint": i.has_checkpoint,
                            "model_card_problems": model_card_problems(i)}  # fmt: skip
        print(json.dumps(out, indent=1))
        return 0
    report = registration_evidence(
        args.run_dir,
        args.checkpoint,
        args.weights_selection,
        args.crops_dir,
        allow_dirty_code=args.allow_dirty_code,
    )
    print(json.dumps(report, indent=1))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
