"""Dataset verification: checks manually downloaded datasets against their official facts.

Read-only with respect to the original files. Archives are never modified; optional
extraction writes into data/raw/<key>/extracted/ with path-traversal protection.
Outputs are aggregate statistics only (no audio, images, transcripts or identities).

Large data (raw/, interim/, processed/) lives under MBA_DATA_DIR, taken from the environment or
from <repo>/.env (recommended: a folder outside iCloud-synced locations), otherwise under
<repo>/data. Small metadata (manifest, verification reports) always stays in <repo>/data/metadata.

Run from the repository root:
    uv run python -m mba_ml.data.verify            # all datasets that are present
    uv run python -m mba_ml.data.verify --extract  # also extract verified, unextracted archives
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from mba_ml.data import multitpc, ravdess
from mba_ml.data.mpiifacegaze import ANNOTATION_COLUMNS
from mba_ml.data.registry import DATASETS, DatasetInfo, write_manifest

REPO_ROOT = Path(__file__).resolve().parents[4]
METADATA_DIR = REPO_ROOT / "data" / "metadata"


def _setting_from_dotenv(name: str, dotenv: Path) -> str | None:
    """Read NAME=value from a simple KEY=VALUE file (comments and blank lines ignored)."""
    if not dotenv.is_file():
        return None
    for line in dotenv.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and not key.startswith("#") and key.strip() == name:
            return value.strip().strip("'\"") or None
    return None


def data_dir() -> Path:
    """Root for large data.

    Order: $MBA_DATA_DIR, then MBA_DATA_DIR in <repo>/.env (git-ignored), then <repo>/data.
    """
    value = os.environ.get("MBA_DATA_DIR") or _setting_from_dotenv(
        "MBA_DATA_DIR", REPO_ROOT / ".env"
    )
    return Path(value).expanduser().resolve() if value else REPO_ROOT / "data"


def rel(path: Path) -> str:
    """Path shown in reports: relative to the data root, never an absolute personal path."""
    try:
        return str(path.relative_to(data_dir()))
    except ValueError:
        return path.name


# ----------------------------------------------------------------------------- generic


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def safe_extract(archive: Path, dest: Path) -> int:
    """Extract a zip without allowing paths outside dest. Returns number of members."""
    dest = dest.resolve()
    with zipfile.ZipFile(archive) as zf:
        members = zf.infolist()
        for m in members:
            target = (dest / m.filename).resolve()
            if not target.is_relative_to(dest):
                raise ValueError(f"Unsafe path in archive: {m.filename!r}")
        zf.extractall(dest)
    return len(members)


def check_archives(info: DatasetInfo, raw_dir: Path, extract: bool) -> dict:
    out = {}
    for arc in info.archives:
        path = raw_dir / arc.name
        if not path.exists():
            out[arc.name] = {"present": False}
            continue
        entry = {"present": True, "size_bytes": path.stat().st_size}
        entry["md5"] = md5sum(path)
        entry["md5_matches_official"] = entry["md5"] == arc.md5
        if arc.size_bytes is not None:
            entry["size_matches_official"] = entry["size_bytes"] == arc.size_bytes
        if extract and path.suffix == ".zip" and entry["md5_matches_official"]:
            dest = raw_dir / "extracted"
            if not dest.exists():
                entry["extracted_members"] = safe_extract(path, dest)
        out[arc.name] = entry
    return out


def find_root(raw_dir: Path, marker: str) -> Path | None:
    """Locate the folder containing `marker` (a relative path) anywhere under raw_dir."""
    for candidate in sorted(raw_dir.rglob(Path(marker).name)):
        root = candidate
        for _ in Path(marker).parts:
            root = root.parent
        if (root / marker).exists():
            return root
    return None


def describe(values) -> dict:
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "min": round(float(a.min()), 4),
        "median": round(float(np.median(a)), 4),
        "mean": round(float(a.mean()), 4),
        "max": round(float(a.max()), 4),
    }


def count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for _ in f)


# ----------------------------------------------------------------------------- RAVDESS


def verify_ravdess(raw_dir: Path) -> dict:
    import soundfile as sf

    root = find_root(raw_dir, "Actor_01")
    if root is None:
        return {"extracted": False}
    wavs = sorted(root.rglob("*.wav"))
    report: dict = {"extracted": True, "root": rel(root)}
    report["wav_files"] = len(wavs)
    labels, bad_names, folder_mismatch = [], [], []
    srs, channels, subtypes, durations = Counter(), Counter(), Counter(), []
    for w in wavs:
        try:
            lab = ravdess.parse_filename(w.name)
        except ValueError as exc:
            bad_names.append(str(exc))
            continue
        if w.parent.name != f"Actor_{lab.actor:02d}":
            folder_mismatch.append(w.name)
        labels.append(lab)
        info = sf.info(str(w))
        srs[info.samplerate] += 1
        channels[info.channels] += 1
        subtypes[info.subtype] += 1
        durations.append(info.duration)
    report["unparseable_names"] = bad_names[:20]
    report["actor_folder_mismatches"] = folder_mismatch[:20]
    report["files_per_actor"] = dict(sorted(Counter(lab.actor for lab in labels).items()))
    report["emotion_counts"] = dict(Counter(lab.emotion for lab in labels))
    report["expected_emotion_counts"] = ravdess.expected_speech_counts()
    expected = report["expected_emotion_counts"]
    report["emotion_counts_match_design"] = report["emotion_counts"] == expected
    report["intensity_counts"] = dict(Counter(lab.intensity for lab in labels))
    report["modality_values"] = dict(Counter(lab.modality for lab in labels))
    report["vocal_channel_values"] = dict(Counter(lab.vocal_channel for lab in labels))
    one_per_actor = {lab.actor: lab for lab in labels}.values()
    report["actors_by_sex"] = dict(Counter(lab.actor_sex for lab in one_per_actor))
    report["sample_rates_hz"] = dict(srs)
    report["channels"] = dict(channels)
    report["subtypes"] = dict(subtypes)
    report["duration_s"] = describe(durations)
    report["total_duration_min"] = round(sum(durations) / 60, 2)
    return report


# ----------------------------------------------------------------------------- MPIIFaceGaze


def verify_mpiifacegaze(raw_dir: Path) -> dict:
    from PIL import Image

    root = find_root(raw_dir, "p00/p00.txt")
    if root is None:
        return {"extracted": False}
    participants = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("p"))
    report: dict = {
        "extracted": True,
        "root": rel(root),
        "participant_folders": [p.name for p in participants],
        "top_level_entries": sorted(p.name for p in root.iterdir())[:50],
    }
    per_p = {}
    img_formats, img_sizes, img_modes = Counter(), Counter(), Counter()
    for p in participants:
        ann = p / f"{p.name}.txt"
        entry: dict = {"annotation_file": ann.exists()}
        if ann.exists():
            df = pd.read_csv(ann, sep=r"\s+", header=None)
            entry["rows"] = int(len(df))
            entry["columns"] = int(df.shape[1])
            entry["columns_match_documented_28"] = df.shape[1] == len(ANNOTATION_COLUMNS)
            numeric = df.iloc[:, 1:27].apply(pd.to_numeric, errors="coerce")
            entry["non_numeric_or_missing_in_dims_2_27"] = int(numeric.isna().sum().sum())
            entry["eval_eye_values"] = dict(Counter(df.iloc[:, -1].astype(str)))
            listed = df.iloc[:, 0].astype(str)
            missing = [s for s in listed if not (p / s).exists()]
            entry["listed_images_missing_on_disk"] = len(missing)
            entry["day_folders"] = len({Path(s).parts[0] for s in listed})
            for s in listed.iloc[:: max(1, len(listed) // 20)]:  # sample ~20 images
                if (p / s).exists():
                    with Image.open(p / s) as im:
                        img_formats[im.format] += 1
                        img_sizes[f"{im.width}x{im.height}"] += 1
                        img_modes[im.mode] += 1
        images_on_disk = [f for f in p.rglob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        entry["images_on_disk"] = len(images_on_disk)
        calib = p / "Calibration"
        calib_files = sorted(f.name for f in calib.iterdir()) if calib.exists() else []
        entry["calibration_files"] = calib_files
        other = sorted(f.name for f in p.iterdir() if f.is_file() and f.name != f"{p.name}.txt")
        entry["other_files"] = other[:20]
        per_p[p.name] = entry
    report["per_participant"] = per_p
    report["total_annotated_rows"] = sum(e.get("rows", 0) for e in per_p.values())
    report["sampled_image_formats"] = dict(img_formats)
    report["sampled_image_sizes"] = dict(img_sizes)
    report["sampled_image_modes"] = dict(img_modes)
    pupil_files = [f for f in root.rglob("*") if f.is_file() and "pupil" in f.name.lower()]
    pupil_paths = sorted(str(f.relative_to(root)) for f in pupil_files)
    report["pupil_annotation_candidates"] = pupil_paths[:50]
    return report


# ----------------------------------------------------------------------------- Multi-TPC


def _gaze_stats(path: Path) -> dict:
    df = pd.read_csv(path, sep=r"[\s,]+", header=None, engine="python", na_values=["NaN", "nan"])
    stats = {"rows": int(len(df)), "columns": int(df.shape[1])}
    num = df.apply(pd.to_numeric, errors="coerce")
    stats["missing_values"] = int(num.isna().sum().sum())
    stats["rows_with_missing"] = int(num.isna().any(axis=1).sum())
    stats["all_zero_rows"] = int((num.fillna(1) == 0).all(axis=1).sum())
    stats["first_row"] = [str(v) for v in df.iloc[0].tolist()] if len(df) else []
    for i in range(min(df.shape[1], 3)):
        stats[f"col{i}_range"] = describe(num.iloc[:, i].dropna())
    return stats


def verify_multitpc(raw_dir: Path) -> dict:
    import soundfile as sf

    root = find_root(raw_dir, "Data/AudioGazeGBack")
    if root is None:
        return {"extracted": False}
    report: dict = {"extracted": True, "root": rel(root)}
    on_disk = {str(f.relative_to(root)) for f in (root / "Data").rglob("*") if f.is_file()}
    expected = multitpc.expected_files()
    report["files_on_disk"] = len(on_disk)
    report["files_expected"] = len(expected)
    report["missing_files"] = sorted(expected - on_disk)
    report["unexpected_files"] = sorted(on_disk - expected)[:50]

    sessions = {}
    cfg = multitpc.TurnOnsetConfig()
    agg_headers = Counter()
    for sid in multitpc.all_sessions():
        d, s = sid.date, sid.session
        entry: dict = {}
        agg_path = root / f"Data/AudioGazeGBack/{d}_Session_{s}_audio_gaze_gback.csv"
        if agg_path.exists():
            agg = pd.read_csv(agg_path, low_memory=False)
            agg_headers[tuple(agg.columns)] += 1
            entry["annotation_rows"] = int(len(agg))
            entry["annotation_duration_s_at_60hz"] = round(len(agg) / multitpc.FRAME_RATE_HZ, 2)
            entry["annotation_columns"] = list(agg.columns)
            entry["annotation_missing_per_column"] = {
                c: int(v) for c, v in agg.isna().sum().items() if v
            }
            entry["annotation_value_counts"] = {
                c: {str(k): int(v) for k, v in agg[c].value_counts(dropna=False).head(8).items()}
                for c in agg.columns
                if agg[c].nunique(dropna=False) <= 8
            }
            speak_cols = [c for c in agg.columns if "audio" in c.lower()]
            turn_info = {}
            for c in speak_cols:
                state = pd.to_numeric(agg[c], errors="coerce").fillna(-1).to_numpy()
                t0, y = multitpc.turn_onset_windows(state, cfg)
                turn_info[c] = {
                    "frac_speaking": round(float(np.mean(state == 1)), 4),
                    "frac_backchannel": round(float(np.mean(state == 2)), 4),
                    "turn_onsets": len(multitpc.turn_onsets(state, cfg)),
                    "eligible_windows": int(len(y)),
                    "positive_windows": int(y.sum()),
                }
            entry["turn_taking_provisional"] = turn_info
            gesture_cols = [c for c in agg.columns if "nod" in c.lower() or "shak" in c.lower()]
            entry["gesture_episodes"] = {}
            for c in gesture_cols:
                active = pd.to_numeric(agg[c], errors="coerce").fillna(0).to_numpy() == 1
                entry["gesture_episodes"][c] = {
                    "episodes": len(multitpc.runs(active)),
                    "frac_frames": round(float(active.mean()), 4),
                }
        pros_path = root / f"Data/Prosody/{d}_Session_{s}_prosody.csv"
        if pros_path.exists():
            pros = pd.read_csv(pros_path, low_memory=False)
            entry["prosody_rows"] = int(len(pros))
            entry["prosody_columns"] = list(pros.columns)
            missing = pros.isna().sum()
            entry["prosody_missing_per_column"] = {c: int(v) for c, v in missing.items() if v}
        parts = {}
        for pc in multitpc.PARTICIPANT_SLOTS:
            p: dict = {}
            stem = f"Session_{s}_PC_{pc}"
            wav = root / f"Data/Audio/{d}/{stem}_audio.wav"
            if wav.exists():
                info = sf.info(str(wav))
                p["audio"] = {
                    "samplerate": info.samplerate,
                    "channels": info.channels,
                    "subtype": info.subtype,
                    "duration_s": round(info.duration, 2),
                }
            for gaze_name in ("EyeTracker_data_gapfilled.txt", "EyeTracker_data.txt"):
                g = root / f"Data/Gaze/{d}/{stem}_{gaze_name}"
                if g.exists():
                    p["gaze_file"] = gaze_name
                    p["gaze"] = _gaze_stats(g)
                    p["gaze"]["duration_s_at_60hz"] = round(p["gaze"]["rows"] / 60, 2)
            mocap = root / f"Data/Mocap/{d}/{stem}_mocap_data.txt"
            if mocap.exists():
                p["mocap_rows"] = count_lines(mocap)
            words = root / f"Data/Word/{d}/{stem}_words.csv"
            if words.exists():
                w = pd.read_csv(words)
                p["words"] = {"rows": int(len(w)), "columns": list(w.columns)}
                if {"start", "end"} <= set(w.columns):
                    ends = pd.to_timedelta(w["end"].dropna().astype(str), errors="coerce")
                    last = round(ends.max().total_seconds(), 2) if len(ends) else None
                    p["words"]["last_end_s"] = last
                    p["words"]["unparseable_times"] = int(ends.isna().sum())
            parts[f"PC_{pc}"] = p
        entry["participants"] = parts
        lengths = {"annotation": entry.get("annotation_rows")}
        for k, p in parts.items():
            lengths[f"gaze_{k}"] = p.get("gaze", {}).get("rows")
            lengths[f"mocap_{k}"] = p.get("mocap_rows")
            if "audio" in p:
                lengths[f"audio_{k}_frames60"] = round(p["audio"]["duration_s"] * 60)
        frame_lengths = [v for v in lengths.values() if v]
        entry["length_frames"] = lengths
        spread = (max(frame_lengths) - min(frame_lengths)) if frame_lengths else None
        entry["length_spread_frames"] = spread
        sessions[sid.key] = entry
    report["sessions"] = sessions
    report["distinct_annotation_headers"] = [list(h) for h in agg_headers]
    totals = Counter()
    for e in sessions.values():
        for v in e.get("turn_taking_provisional", {}).values():
            totals["eligible_windows"] += v["eligible_windows"]
            totals["positive_windows"] += v["positive_windows"]
            totals["turn_onsets"] += v["turn_onsets"]
    report["turn_taking_totals"] = dict(totals)
    return report


# ----------------------------------------------------------------------------- main


VERIFIERS = {
    "mpiifacegaze": verify_mpiifacegaze,
    "ravdess": verify_ravdess,
    "multi_tpc": verify_multitpc,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=sorted(VERIFIERS), action="append")
    parser.add_argument("--extract", action="store_true", help="extract verified archives")
    args = parser.parse_args(argv)

    write_manifest(METADATA_DIR / "dataset_manifest.json")
    out_dir = METADATA_DIR / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)

    for key in args.dataset or sorted(VERIFIERS):
        info = DATASETS[key]
        raw_dir = data_dir() / "raw" / key
        raw_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "dataset": key,
            "checked_at": datetime.now().isoformat(timespec="seconds"),
            "archives": check_archives(info, raw_dir, args.extract),
        }
        report.update(VERIFIERS[key](raw_dir))
        (out_dir / f"{key}.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
        present = [a for a, v in report["archives"].items() if v.get("present")]
        status = "extracted" if report.get("extracted") else "not extracted"
        print(f"{key:13s} archives present: {present or 'none'}; data {status}")
    root = data_dir()
    shown = str(root).replace(str(Path.home()), "~")
    if root == REPO_ROOT / "data":
        shown = "<repo>/data"
    print(f"Data root: {shown}")
    print(f"Reports written to {out_dir.relative_to(REPO_ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
