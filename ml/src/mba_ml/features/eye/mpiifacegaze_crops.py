"""MPIIFaceGaze decisions V1-V9 in code: exclusions, flags, coverage, and the gated crop writer.

Decisions: documentation/MPIIFACEGAZE_REVIEW_DECISIONS.md, machine-readable copy in
data/metadata/mpiifacegaze_decisions.json; exclusions in data/metadata/mpiifacegaze_exclusions.json.

- Exclusions (V3, V5, V6, V9) are applied when data is loaded. labels.csv and the LOPO split are
  never modified.
- Flagged rows (V4, V6b) stay in the data with their flags.
- Coverage (V7) is computed and reported for every crop; coverage >= 0.8 passes. It is not
  enforced: no row is dropped for coverage.
- Crops (§1.3-1.4) are written only when V1 is signed off ("approved"; a provisional approval is
  not enough) AND V2 is confirmed. Training uses the same gate. Both were recorded on
  2026-12-24 (V2 confirmed, V1 approved), so the gate passes on the recorded decisions; writing
  the full set is still a separate, explicit `--all` run.

Full crop set (writes <data>/processed/eye/mpiifacegaze/pXX.npz and preprocess_meta.json):

    uv run python -m mba_ml.features.eye.mpiifacegaze_crops --all --dry-run   # plan only
    uv run python -m mba_ml.features.eye.mpiifacegaze_crops --all
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mba_ml.data.verify import REPO_ROOT, data_dir
from mba_ml.features.eye.mpiifacegaze_prep import (
    PARTICIPANTS,
    RAW_SUBDIR,
    SPLIT_PATH,
    NormalizationParams,
    columns,
    normalization_rotation,
    participant_labels,
    read_annotations,
    read_calibration,
    validate_participant,
    warp_face,
    warp_matrix,
)

DECISIONS_PATH = REPO_ROOT / "data" / "metadata" / "mpiifacegaze_decisions.json"
EXCLUSIONS_PATH = REPO_ROOT / "data" / "metadata" / "mpiifacegaze_exclusions.json"
EXCLUSION_DECISIONS = ("V3", "V5", "V6", "V9")
# Production crops need V1 signed off. "provisionally_approved" is NOT enough (resolved 2026-12-24:
# the decision document always required the sign-off; the code used to accept the provisional one).
V1_ALLOWED = ("approved",)
V2_REQUIRED = "confirmed"

COVERAGE_THRESHOLD = 0.8  # V7: coverage >= 0.8 passes; only values below 0.8 fail
COVERAGE_ENFORCED = False  # V7: report-only
BLACKOUT_LINE_SHARE = 0.01  # a row/column is image content if > 1% of its pixels are non-zero


class CropGenerationRefused(RuntimeError):
    """The recorded decisions do not allow writing crops."""


def canonical_sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


# ----------------------------------------------------------------------------------------------
# Decisions and exclusions


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_exclusions(doc: dict, annotation_ids: Iterable[tuple[str, str]] | None = None):
    """Raise if the exclusion list is malformed; with annotation_ids, every ID must exist."""
    entries = doc.get("excluded")
    if not isinstance(entries, list) or not entries:
        raise ValueError("exclusions: 'excluded' must be a non-empty list")
    keys = set()
    for e in entries:
        missing = {"participant", "image_path", "decision", "reason"} - set(e)
        if missing:
            raise ValueError(f"exclusions: entry {e} lacks {sorted(missing)}")
        if e["decision"] not in EXCLUSION_DECISIONS:
            raise ValueError(f"exclusions: decision {e['decision']} cannot exclude")
        if not e["reason"].strip():
            raise ValueError("exclusions: empty reason")
        key = (e["participant"], e["image_path"])
        if key in keys:
            raise ValueError(f"exclusions: duplicate {key}")
        keys.add(key)
    if annotation_ids is not None:
        unknown = keys - set(annotation_ids)
        if unknown:
            raise ValueError(f"exclusions: IDs not in the annotations: {sorted(unknown)}")
    return keys


def excluded_ids(doc: dict) -> set[tuple[str, str]]:
    return validate_exclusions(doc)


def apply_exclusions(labels: pd.DataFrame, exclusions: set[tuple[str, str]]) -> pd.DataFrame:
    """Rows to use: every row except the excluded IDs. Flagged rows are kept. Returns a copy."""
    key = list(zip(labels["participant"], labels["image_path"], strict=True))
    keep = np.array([k not in exclusions for k in key], bool)
    return labels.loc[keep].reset_index(drop=True)


def load_labels(path: Path, exclusions: set[tuple[str, str]]) -> pd.DataFrame:
    """Read labels.csv (never written here) and apply exclusions in memory."""
    table = pd.read_csv(path, keep_default_na=False)
    return apply_exclusions(table, exclusions)


def fold_rows(labels: pd.DataFrame, fold: dict) -> dict[str, pd.DataFrame]:
    """Train / validation / test rows of one LOPO fold (labels already excluded)."""
    return {
        part: labels[labels["participant"].isin(fold[part])].reset_index(drop=True)
        for part in ("train", "validation", "test")
    }


def flagged_mask(labels: pd.DataFrame) -> np.ndarray:
    """True for rows that carry any integrity flag (reported separately in evaluation)."""
    if "integrity_flags" not in labels:
        return np.zeros(len(labels), bool)
    return labels["integrity_flags"].fillna("").astype(str).ne("").to_numpy()


def crop_generation_allowed(decisions: dict) -> tuple[bool, list[str]]:
    """Production gate for crops and training: V1 signed off AND V2 confirmed."""
    d = decisions["decisions"]
    reasons = []
    v1 = d.get("V1", {}).get("status")
    if v1 not in V1_ALLOWED:
        reasons.append(f"V1 (normalisation settings) is not signed off (status {v1!r})")
    if d.get("V2", {}).get("status") != V2_REQUIRED:
        reasons.append("V2 (visual confirmation of gaze direction) is not confirmed")
    return (not reasons, reasons)


def approved_params(decisions: dict) -> tuple[NormalizationParams, bool]:
    v1 = decisions["decisions"]["V1"]
    p = v1["params"]
    return (
        NormalizationParams(float(p["focal_px"]), float(p["distance_mm"]), int(p["size_px"])),
        bool(v1["undistort"]),
    )


# ----------------------------------------------------------------------------------------------
# V7 coverage


def content_mask(image: np.ndarray) -> np.ndarray:
    """uint8 mask of the non-blacked-out rectangle: rows and columns with > 1% non-zero pixels.

    The dataset blacks out the background with pixel value 0; a dark face is still content.
    """
    gray = image if image.ndim == 2 else image.max(axis=2)
    nz = gray > 0
    rows = np.where(nz.mean(axis=1) > BLACKOUT_LINE_SHARE)[0]
    cols = np.where(nz.mean(axis=0) > BLACKOUT_LINE_SHARE)[0]
    mask = np.zeros(gray.shape, np.uint8)
    if len(rows) and len(cols):
        mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1] = 255
    return mask


def crop_coverage(image: np.ndarray, warp: np.ndarray, params: NormalizationParams) -> float:
    """Share of the crop that maps onto image content (V7)."""
    out = cv2.warpPerspective(
        content_mask(image), warp, (params.size_px, params.size_px), flags=cv2.INTER_NEAREST
    )
    return float((out > 0).mean())


def coverage_passes(coverage: float) -> bool:
    """V7 boundary: exactly 0.8 passes; only values below 0.8 fail."""
    return coverage >= COVERAGE_THRESHOLD


# ----------------------------------------------------------------------------------------------
# Undistortion consistency (only if V1 is ever changed to undistort)


def undistort_points(points: np.ndarray, camera_matrix, dist_coeffs) -> np.ndarray:
    """Pixel points in the distorted image -> pixels in the undistorted image (same intrinsics)."""
    pts = np.asarray(points, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, camera_matrix, dist_coeffs, P=camera_matrix).reshape(-1, 2)


# ----------------------------------------------------------------------------------------------
# Crop writer (streams crops to disk; a valid .npz is a zip of .npy files)


def _npy_bytes(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, array, allow_pickle=False)
    return buf.getvalue()


def write_participant_crops(
    folder: Path,
    out_path: Path,
    decisions: dict,
    exclusions: set[tuple[str, str]],
    chunk: int = 64,
) -> dict:
    """Write <pXX>.npz: crops (N, S, S, 3) uint8 RGB, gaze_pitch_yaw_deg (N, 2),
    head_rvec_norm (N, 3), coverage (N,), image_path (N,), integrity_flags (N,).

    Refuses unless the decisions allow crop generation. Excluded rows are left out. Crops are
    streamed through a memory-mapped temporary .npy, so memory does not grow with N.
    """
    allowed, reasons = crop_generation_allowed(decisions)
    if not allowed:
        raise CropGenerationRefused("; ".join(reasons))
    params, undistort = approved_params(decisions)
    folder, out_path = Path(folder), Path(out_path)
    pid = folder.name
    df = read_annotations(folder / f"{pid}.txt")
    labels = participant_labels(folder)
    keep = np.array([(pid, p) not in exclusions for p in df["image_path"]], bool)
    df, labels = df.loc[keep].reset_index(drop=True), labels.loc[keep].reset_index(drop=True)
    cal = read_calibration(folder)
    fc = columns(df, "fc")
    rot = normalization_rotation(columns(df, "head_rot"), fc)
    n, s = len(df), params.size_px
    coverage = np.zeros(n, np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_path.parent) as tmp:
        crops_file = Path(tmp) / "crops.npy"
        crops = np.lib.format.open_memmap(crops_file, mode="w+", dtype=np.uint8, shape=(n, s, s, 3))
        for start in range(0, n, chunk):
            for k in range(start, min(start + chunk, n)):
                image = cv2.imread(str(folder / df["image_path"].iloc[k]), cv2.IMREAD_COLOR)
                if image is None:
                    raise FileNotFoundError(df["image_path"].iloc[k])
                w = warp_matrix(rot[k], fc[k], cal["camera_matrix"], params)
                src = (
                    cv2.undistort(image, cal["camera_matrix"], cal["dist_coeffs"])
                    if undistort
                    else image
                )
                crops[k] = warp_face(src, w, params)
                coverage[k] = crop_coverage(src, w, params)
            crops.flush()
        del crops
        flagged = validate_participant(folder)["flagged_images"]
        flags = np.array([";".join(flagged.get(p, [])) for p in df["image_path"]])
        small = {
            "gaze_pitch_yaw_deg": labels[["gaze_pitch_norm_deg", "gaze_yaw_norm_deg"]].to_numpy(
                np.float32
            ),
            "head_rvec_norm": labels[
                ["head_rvec_norm_x", "head_rvec_norm_y", "head_rvec_norm_z"]
            ].to_numpy(np.float32),
            "coverage": coverage,
            "image_path": df["image_path"].to_numpy(dtype=str),
            "integrity_flags": flags.astype(str),
        }
        partial = out_path.with_name(out_path.name + ".partial")
        try:
            with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_STORED) as z:
                z.write(crops_file, "crops.npy")  # copied in blocks, never loaded whole
                for name, arr in small.items():
                    z.writestr(f"{name}.npy", _npy_bytes(arr))
            os.replace(partial, out_path)
        finally:
            partial.unlink(missing_ok=True)
    return {
        "participant": pid,
        "rows": int(n),
        "excluded": int((~keep).sum()),
        "coverage_below_threshold": int((coverage < COVERAGE_THRESHOLD).sum()),
        "coverage_enforced": COVERAGE_ENFORCED,
    }


# ----------------------------------------------------------------------------------------------
# Full crop set: the --all driver


CROPS_SUBDIR = Path("processed/eye/mpiifacegaze")  # = crops_dir in ml/configs/gaze_resnet18.yaml
META_NAME = "preprocess_meta.json"  # hashed into every training run log
PREPROCESSING_VERSION = "mpiifacegaze-crops/1.0"
EXPECTED_CROPS = 36_642  # 37,667 annotated - 1,025 excluded (V3 7, V5 3, V6 8, V9 1,007)
# Layout written by write_participant_crops: name -> (dtype, shape after the row axis).
NPZ_ARRAYS = {
    "crops": ("uint8", None),  # (size_px, size_px, 3), from V1
    "gaze_pitch_yaw_deg": ("float32", (2,)),
    "head_rvec_norm": ("float32", (3,)),
    "coverage": ("float32", ()),
    "image_path": ("str", ()),
    "integrity_flags": ("str", ()),
}


class CropPlanError(RuntimeError):
    """The inputs or outputs do not match what the recorded decisions say must be written."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git_state() -> dict:
    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return out.stdout.strip()

    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def npz_array_info(path: Path) -> dict[str, dict]:
    """Shape and dtype of every array in an .npz, read from the .npy headers only."""
    info = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            with z.open(name) as f:
                version = np.lib.format.read_magic(f)
                read = (
                    np.lib.format.read_array_header_1_0
                    if version == (1, 0)
                    else np.lib.format.read_array_header_2_0
                )
                shape, _, dtype = read(f)
            info[name.removesuffix(".npy")] = {"shape": list(shape), "dtype": dtype.str}
    return info


def _row_shape(tail: tuple | None, size_px: int) -> tuple:
    return (size_px, size_px, 3) if tail is None else tuple(tail)


def _check_npz_layout(info: dict, rows: int, size_px: int) -> None:
    if set(info) != set(NPZ_ARRAYS):
        raise CropPlanError(f"unexpected arrays {sorted(info)}")
    for name, (dtype, tail) in NPZ_ARRAYS.items():
        tail = _row_shape(tail, size_px)
        shape, kind = tuple(info[name]["shape"]), np.dtype(info[name]["dtype"])
        if shape != (rows, *tail):
            raise CropPlanError(f"{name}: shape {shape}, expected {(rows, *tail)}")
        if (kind.kind != "U") if dtype == "str" else (kind != np.dtype(dtype)):
            raise CropPlanError(f"{name}: dtype {kind}, expected {dtype}")


def plan_crops(
    raw_root: Path,
    exclusions_doc: dict,
    participants: Sequence[str] = PARTICIPANTS,
) -> dict:
    """Rows each participant file will hold. Reads the annotation files only."""
    raw_root = Path(raw_root)
    missing = [p for p in participants if not (raw_root / p / f"{p}.txt").is_file()]
    if missing:
        raise CropPlanError(f"annotation files missing for {missing} under {raw_root}")
    frames = {p: read_annotations(raw_root / p / f"{p}.txt") for p in participants}
    annotated = {(p, x) for p, df in frames.items() for x in df["image_path"]}
    # Every recorded exclusion must name a real image of the participants being written.
    recorded = validate_exclusions(exclusions_doc)
    exclusions = validate_exclusions(
        {"excluded": [e for e in exclusions_doc["excluded"] if e["participant"] in participants]},
        annotated,
    )
    rows = {}
    for p, df in frames.items():
        excluded = sum((p, x) in exclusions for x in df["image_path"])
        rows[p] = {"annotated": len(df), "excluded": excluded, "rows": len(df) - excluded}
    return {
        "participants": rows,
        "exclusions": exclusions,
        "exclusions_recorded": len(recorded),
        "totals": {k: sum(r[k] for r in rows.values()) for k in ("annotated", "excluded", "rows")},
    }


def generate_all(
    raw_root: Path,
    out_dir: Path,
    decisions_path: Path = DECISIONS_PATH,
    exclusions_path: Path = EXCLUSIONS_PATH,
    split_path: Path = SPLIT_PATH,
    *,
    participants: Sequence[str] = PARTICIPANTS,
    expected_rows: int = EXPECTED_CROPS,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict:
    """Write every participant's crops and preprocess_meta.json, or (dry run) only report the plan.

    Order of checks, all before anything is written:
    1. the gate (V1 signed off AND V2 confirmed); a real run refuses at once, a dry run reports it;
    2. the exclusion list is valid and every ID exists in the annotations;
    3. the planned row total equals `expected_rows` (36,642 for the full dataset);
    4. the split file lists every participant;
    5. no output would be overwritten unless `overwrite` is set.
    preprocess_meta.json is written last, after every file has been checked, so it only ever
    describes a complete set. A dry run creates no file and no directory.
    """
    decisions_path, exclusions_path, split_path = map(
        Path, (decisions_path, exclusions_path, split_path)
    )
    raw_root, out_dir = Path(raw_root), Path(out_dir)
    decisions = load_json(decisions_path)
    allowed, reasons = crop_generation_allowed(decisions)
    if not allowed and not dry_run:
        raise CropGenerationRefused("; ".join(reasons))

    exclusions_doc = load_json(exclusions_path)
    plan = plan_crops(raw_root, exclusions_doc, participants)
    exclusions = plan.pop("exclusions")
    if plan["totals"]["rows"] != expected_rows:
        raise CropPlanError(
            f"planned {plan['totals']['rows']} crops, expected {expected_rows}: "
            "the exclusions or the annotations are not the reviewed ones"
        )
    split = load_json(split_path)
    if not set(participants) <= set(split.get("participants", [])):
        raise CropPlanError(f"{split_path} does not list every participant")
    params, undistort = approved_params(decisions)
    targets = [out_dir / f"{p}.npz" for p in participants] + [out_dir / META_NAME]
    existing = [str(t) for t in targets if t.exists()]

    report = {
        "dry_run": dry_run,
        "allowed": allowed,
        "refusal_reasons": reasons,
        "output_dir": str(out_dir),
        "existing_outputs": existing,
        "expected_rows": expected_rows,
        "crop_shape": [params.size_px, params.size_px, 3],
        "estimated_bytes": plan["totals"]["rows"] * params.size_px**2 * 3,
        **plan,
    }
    if dry_run:
        return report
    if existing and not overwrite:
        raise CropPlanError(f"outputs exist (use overwrite to replace them): {existing}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / META_NAME).unlink(missing_ok=True)  # never leave an old meta beside new files
    written = {}
    for p in participants:
        path = out_dir / f"{p}.npz"
        summary = write_participant_crops(raw_root / p, path, decisions, exclusions)
        planned = plan["participants"][p]["rows"]
        if summary["rows"] != planned:
            raise CropPlanError(f"{p}: wrote {summary['rows']} rows, planned {planned}")
        info = npz_array_info(path)
        _check_npz_layout(info, summary["rows"], params.size_px)
        written[p] = {
            **plan["participants"][p],
            "coverage_below_threshold": summary["coverage_below_threshold"],
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
            "arrays": info,
        }
    total = sum(w["rows"] for w in written.values())
    if total != expected_rows:
        raise CropPlanError(f"wrote {total} crops, expected {expected_rows}")

    meta = {
        "dataset": "mpiifacegaze",
        "preprocessing_version": PREPROCESSING_VERSION,
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "generator": "ml/src/mba_ml/features/eye/mpiifacegaze_crops.py --all",
        "code": _git_state(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "pandas": pd.__version__,
        },
        "decisions": {
            "path": _display(decisions_path),
            "file_sha256": _sha256_file(decisions_path),
            "canonical_sha256": canonical_sha256(decisions),
            "v1_canonical_sha256": canonical_sha256(decisions["decisions"]["V1"]),
            "v1_status": decisions["decisions"]["V1"]["status"],
            "v2_status": decisions["decisions"]["V2"]["status"],
        },
        "exclusions": {
            "path": _display(exclusions_path),
            "file_sha256": _sha256_file(exclusions_path),
            "canonical_sha256": canonical_sha256(exclusions_doc),
            "ids": plan["exclusions_recorded"],
            "by_decision": _count_by_decision(exclusions_doc),
            "applied": "rows left out of the files; labels and annotations unchanged",
        },
        "split": {"path": _display(split_path), "sha256": _sha256_file(split_path)},
        "normalisation": {
            "method": "Zhang et al. data normalisation (PREPROCESSING_STRATEGY.md §1.3)",
            "focal_px": params.focal_px,
            "distance_mm": params.distance_mm,
            "size_px": params.size_px,
            "undistort": undistort,
            "colour": "RGB, uint8",
            "pixel_normalisation": "ImageNet mean/std, applied at load time (not stored)",
            "labels": "gaze_pitch_yaw_deg: normalised camera frame, degrees",
        },
        "coverage": {"threshold": COVERAGE_THRESHOLD, "enforced": COVERAGE_ENFORCED},
        "raw": {
            "root": "<data>/" + str(RAW_SUBDIR),
            "annotation_sha256": {p: _sha256_file(raw_root / p / f"{p}.txt") for p in participants},
        },
        "arrays": {
            name: {"dtype": dtype, "shape": ["rows", *_row_shape(tail, params.size_px)]}
            for name, (dtype, tail) in NPZ_ARRAYS.items()
        },
        "participants": written,
        "totals": {**plan["totals"], "expected_rows": expected_rows},
    }
    partial = out_dir / (META_NAME + ".partial")
    partial.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, out_dir / META_NAME)
    return {**report, "written": True, "meta": str(out_dir / META_NAME)}


def _count_by_decision(exclusions_doc: dict) -> dict[str, int]:
    counts: dict[str, int] = {}
    for e in exclusions_doc["excluded"]:
        counts[e["decision"]] = counts.get(e["decision"], 0) + 1
    return dict(sorted(counts.items()))


def _display(path: Path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the MPIIFaceGaze crop set (gated by V1 sign-off and V2)."
    )
    parser.add_argument("--all", action="store_true", help="process every participant")
    parser.add_argument("--dry-run", action="store_true", help="report the plan; write nothing")
    parser.add_argument("--overwrite", action="store_true", help="replace existing outputs")
    parser.add_argument("--raw-dir", type=Path, help="default: <data>/" + str(RAW_SUBDIR))
    parser.add_argument("--output-dir", type=Path, help="default: <data>/" + str(CROPS_SUBDIR))
    parser.add_argument("--decisions", type=Path, default=DECISIONS_PATH)
    parser.add_argument("--exclusions", type=Path, default=EXCLUSIONS_PATH)
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    parser.add_argument("--participants", nargs="+", default=list(PARTICIPANTS))
    parser.add_argument("--expected-rows", type=int, default=EXPECTED_CROPS)
    args = parser.parse_args(argv)
    if not args.all:
        parser.error("--all is required (the full set is the only supported run)")
    root = None if args.raw_dir and args.output_dir else data_dir()
    try:
        result = generate_all(
            args.raw_dir or root / RAW_SUBDIR,
            args.output_dir or root / CROPS_SUBDIR,
            args.decisions,
            args.exclusions,
            args.split,
            participants=args.participants,
            expected_rows=args.expected_rows,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
        )
    except CropGenerationRefused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 3
    except (CropPlanError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    if args.dry_run and not result["allowed"]:
        print("refused (dry run): " + "; ".join(result["refusal_reasons"]), file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
